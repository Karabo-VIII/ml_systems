"""Bars for the paper engine, from two sources that must agree.

``gold``     the pipeline's built bars under a data root: what the census read.
``binance``  Binance spot public klines over REST: any period, any interval,
             no account and no key. It is also the live feed.

Both return the rule library's bar dict (float64 arrays ``open``, ``high``,
``low``, ``close``, ``volume``, ``buy_volume``, ``sell_volume`` and int64
``ts_open_ms``, ``ts_ms``), stamped at the close like every bar in this tree.

``time_15m`` is read from gold where the data root has it. A root built
before the pipeline had that cadence gets it as the exact aggregate of the
5-minute bars (first open, highest high, lowest low, last close, summed
volumes), which equals the pipeline's own 15-minute bars and the venue's
15-minute klines on every coin of 2020.
A venue kline with no trade in it is dropped, because the pipeline has no bar
for a period in which nothing traded. ``check`` compares the two sources bar
for bar:

    python -m strategy.feed check --root data/u10 --assets BTCUSDT ETHUSDT \
        --cadences time_5m time_15m time_1h --start 2020-09-01 --end 2020-09-15
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.constants import TIME_WIDTH_MS
from pipeline.crosscheck import BINANCE_REST, REST_INTERVAL, REST_LIMIT, parse_rest_klines
from pipeline.fetch_crypto import http_get
from pipeline.paths import repo_root

Bars = dict[str, np.ndarray]

WIDTH_MS: dict[str, int] = {**TIME_WIDTH_MS, "time_15m": 15 * 60_000}
INTERVAL: dict[str, str] = {**REST_INTERVAL, "time_15m": "15m"}
# Cadences an older data root may lack, and the built cadence each is then aggregated from.
DERIVED: dict[str, str] = {"time_15m": "time_5m"}
BINANCE_TIME = "https://api.binance.com/api/v3/time"
_FLOAT_COLS = ("open", "high", "low", "close", "volume", "buy_volume", "sell_volume")
_PAUSE_S = 0.05


def ms(day: str) -> int:
    """UTC midnight of ``YYYY-MM-DD`` (or any numpy datetime string) in ms."""
    return int(np.datetime64(day, "ms").astype(np.int64))


def iso(ts_ms: int) -> str:
    return str(np.datetime64(int(ts_ms), "ms")).replace("T", " ")[:16]


def to_bars(df: pl.DataFrame) -> Bars:
    out: Bars = {
        "ts_open_ms": df["ts_open_ms"].to_numpy().astype(np.int64),
        "ts_ms": df["ts_ms"].to_numpy().astype(np.int64),
    }
    for c in _FLOAT_COLS:
        if c in df.columns and df[c].null_count() < df.height:
            out[c] = np.asarray(df[c].to_numpy(), dtype=np.float64)
    return out


def size(bars: Bars) -> int:
    return int(bars["ts_ms"].size)


def cut(bars: Bars, lo: int, hi: int) -> Bars:
    """Rows lo..hi-1 of every column."""
    return {k: v[lo:hi] for k, v in bars.items()}


def aggregate(bars: Bars, width_ms: int) -> Bars:
    """Coarser time bars from finer ones, bucketed on the Unix epoch.

    A bucket holds whatever finer bars exist in it, so the result is what
    aggregating the trades directly would give. An empty bucket has no bar.
    """
    n = size(bars)
    if n == 0:
        return {k: v.copy() for k, v in bars.items()}
    bucket = bars["ts_open_ms"] // width_ms
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    ends = np.r_[starts[1:] - 1, n - 1]
    out: Bars = {
        "ts_open_ms": bucket[starts] * width_ms,
        "ts_ms": bucket[starts] * width_ms + width_ms,
        "open": bars["open"][starts],
        "high": np.maximum.reduceat(bars["high"], starts),
        "low": np.minimum.reduceat(bars["low"], starts),
        "close": bars["close"][ends],
    }
    for c in ("volume", "buy_volume", "sell_volume"):
        if c in bars:
            out[c] = np.add.reduceat(bars[c], starts)
    return out


def gold(root: Path, asset: str, bar_type: str, start_ms: int, end_ms: int) -> Bars | None:
    """Pipeline bars with ``start_ms < ts_ms <= end_ms``. None when gold has none."""
    from strategy.census import _frame   # local import: census imports the rule stack

    width = WIDTH_MS[bar_type]
    src = bar_type
    df = _frame(Path(root), asset, bar_type, (start_ms, end_ms))
    if df is None and bar_type in DERIVED:                 # the root has no such bars: aggregate the finer ones
        src = DERIVED[bar_type]
        df = _frame(Path(root), asset, src, (start_ms - (start_ms % width), end_ms))    # whole buckets only
    if df is None:
        return None
    bars = to_bars(df)
    if src != bar_type:
        bars = aggregate(bars, width)
        keep = (bars["ts_ms"] > start_ms) & (bars["ts_ms"] <= end_ms)
        bars = {k: v[keep] for k, v in bars.items()}
    return bars if size(bars) else None


def _get_json(url: str):
    status, body, err = http_get(url, timeout=60)
    time.sleep(_PAUSE_S)
    if status != 200:
        raise RuntimeError(f"{url} -> HTTP {status or err}")
    return json.loads(body)


def binance_now_ms() -> int:
    """The venue's clock, so a bar is called closed by its time and not ours."""
    return int(_get_json(BINANCE_TIME)["serverTime"])


def binance_frame(asset: str, bar_type: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Every kline that opens in ``[start_ms, end_ms)``, the forming one included.

    The venue prints a flat kline for a period in which nothing traded. The
    pipeline has no bar there, so such klines are dropped and both sources
    hand a rule the same rows.
    """
    interval, width = INTERVAL[bar_type], WIDTH_MS[bar_type]
    rows: list = []
    cursor, stop = start_ms - (start_ms % width), end_ms - 1
    while cursor <= stop:
        page = _get_json(f"{BINANCE_REST}?symbol={asset}&interval={interval}"
                         f"&startTime={cursor}&endTime={stop}&limit={REST_LIMIT}")
        rows += page
        if len(page) < REST_LIMIT:
            break
        cursor = int(page[-1][0]) + width
    df = parse_rest_klines(rows, width).filter(pl.col("n_trades") > 0)
    return df.with_columns((pl.col("volume") - pl.col("buy_volume")).alias("sell_volume"))


def binance(asset: str, bar_type: str, start_ms: int, end_ms: int, now_ms: int | None = None) -> tuple[Bars, dict | None]:
    """Closed klines with ``start_ms < ts_ms <= end_ms``, and the forming bar.

    A kline is closed once the venue clock has passed its close stamp. The
    forming bar is returned as ``{"ts_open_ms", "open"}`` (None if the last
    kline is closed): its open is the price a decision made at the previous
    close is filled at.
    """
    now = binance_now_ms() if now_ms is None else int(now_ms)
    width = WIDTH_MS[bar_type]
    df = binance_frame(asset, bar_type, start_ms - width, min(end_ms, now) + 1)
    forming = None
    if df.height and int(df["ts_ms"][-1]) > now:
        forming = {"ts_open_ms": int(df["ts_open_ms"][-1]), "open": float(df["open"][-1])}
    df = df.filter((pl.col("ts_ms") > start_ms) & (pl.col("ts_ms") <= min(end_ms, now)))
    return to_bars(df), forming


KLINE_CACHE = "runs/klines"
_KEEP = ["ts_open_ms", "ts_ms", "open", "high", "low", "close", "volume", "buy_volume", "sell_volume"]


def _months(start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    a = np.datetime64(int(start_ms), "ms").astype("datetime64[M]")
    b = np.datetime64(int(end_ms) - 1, "ms").astype("datetime64[M]")
    out = []
    while a <= b:
        y, m = str(a).split("-")
        out.append((int(y), int(m)))
        a += 1
    return out


def klines_month(cache: Path, asset: str, bar_type: str, year: int, month: int) -> pl.DataFrame:
    """One calendar month of venue klines (those that open in the month),
    read from the cache or fetched. A month is cached once it ended more
    than a day ago; the file is written to a temp name and renamed."""
    path = Path(cache) / INTERVAL[bar_type] / f"{asset}_{year:04d}-{month:02d}.parquet"
    if path.is_file():
        return pl.read_parquet(path)
    a = ms(f"{year:04d}-{month:02d}-01")
    b = ms(f"{year + (month == 12):04d}-{month % 12 + 1:02d}-01")
    df = binance_frame(asset, bar_type, a, b).select(_KEEP)
    if b + 86_400_000 < int(time.time() * 1000):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        df.write_parquet(tmp)
        try:
            tmp.replace(path)
        except OSError:                       # another process wrote the same month first
            if not path.is_file():
                raise
            tmp.unlink(missing_ok=True)
    return df


def klines(asset: str, bar_type: str, start_ms: int, end_ms: int, cache: Path | None = None) -> Bars | None:
    """Closed venue klines with ``start_ms < ts_ms <= end_ms`` for a past
    period, through the monthly cache. None when the venue has none."""
    cache = Path(cache) if cache else repo_root() / KLINE_CACHE
    width = WIDTH_MS[bar_type]
    first_open = -(-(start_ms - width + 1) // width) * width          # the first bar that closes after start_ms
    parts = [klines_month(cache, asset, bar_type, y, m) for y, m in _months(first_open, end_ms)]
    parts = [p for p in parts if p.height]
    if not parts:
        return None
    df = pl.concat(parts, how="vertical").filter((pl.col("ts_ms") > start_ms) & (pl.col("ts_ms") <= end_ms)).sort("ts_ms")
    return to_bars(df) if df.height else None


def prefetch(assets: list[str], cadences: list[str], start_ms: int, end_ms: int, cache: Path | None = None, workers: int = 6) -> int:
    """Fill the monthly cache for a period. Returns the number of month files touched."""
    from concurrent.futures import ThreadPoolExecutor

    cache = Path(cache) if cache else repo_root() / KLINE_CACHE
    tasks = [(a, c, y, m) for c in cadences for a in assets for y, m in _months(start_ms, end_ms)]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(lambda t: klines_month(cache, *t), tasks):
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[klines] {done}/{len(tasks)} month files", flush=True)
    return done


def compare(ours: Bars, venue: Bars) -> dict:
    """Bar-for-bar agreement of two sources on their common stamps."""
    a = pl.DataFrame({k: v for k, v in ours.items()})
    b = pl.DataFrame({k: v for k, v in venue.items()})
    j = a.join(b, on="ts_ms", how="inner", suffix="_v")
    out = {"ours": a.height, "venue": b.height, "common": j.height,
           "only_ours": a.height - j.height, "only_venue": b.height - j.height}
    for c in ("open", "high", "low", "close"):
        out[f"{c}_differ"] = int((j[c] != j[f"{c}_v"]).sum()) if j.height else 0
    for c in ("volume", "buy_volume"):
        if c in j.columns and f"{c}_v" in j.columns and j.height:
            rel = ((j[c] - j[f"{c}_v"]).abs() / j[f"{c}_v"].abs().clip(lower_bound=1e-12))
            out[f"{c}_differ"] = int((rel > 1e-8).sum())
    out["identical"] = (out["only_ours"] == 0 and out["only_venue"] == 0
                        and all(v == 0 for k, v in out.items() if k.endswith("_differ")))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare pipeline bars with Binance public klines, bar for bar.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check")
    ck.add_argument("--root", default="data/u10")
    ck.add_argument("--assets", nargs="+", required=True)
    ck.add_argument("--cadences", nargs="+", required=True)
    ck.add_argument("--start", required=True)
    ck.add_argument("--end", required=True)
    ft = sub.add_parser("fetch", help="fill the monthly kline cache for a period")
    ft.add_argument("--assets", nargs="+", required=True)
    ft.add_argument("--cadences", nargs="+", required=True)
    ft.add_argument("--start", required=True)
    ft.add_argument("--end", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        prefetch(args.assets, args.cadences, ms(args.start), ms(args.end))
        return 0
    root = repo_root() / args.root
    a, b = ms(args.start), ms(args.end)
    now = binance_now_ms()
    bad = 0
    for bt in args.cadences:
        for asset in args.assets:
            ours = gold(root, asset, bt, a, b)
            if ours is None:
                print(f"{bt:9s} {asset:9s} no pipeline bars")
                continue
            venue, _ = binance(asset, bt, a, b, now)
            r = compare(ours, venue)
            bad += 0 if r["identical"] else 1
            print(f"{bt:9s} {asset:9s} bars {r['ours']:5d}/{r['venue']:5d}  "
                  + ("identical" if r["identical"] else json.dumps({k: v for k, v in r.items() if v and k != 'identical'})))
    print("all identical" if not bad else f"{bad} series differ")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
