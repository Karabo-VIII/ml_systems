"""Every round trip and every coin-day of the specs of a surface declaration.

    python -m strategy.trips --declaration config/static_exits_v1.yaml

The surface runner (strategy/surface.py) scores a spec per coin and period.
This runner reads the same declaration, evaluates the same specs through
``spec.evaluate`` with the same accounting, and keeps the detail: one row per
round trip and one row per spec, coin and UTC day. It reads no sealed period:
the history ends at the end of the last period that is not sealed.

``trips_<timeframe>.parquet``, one row per closed round trip that starts in a
declared period:

    spec, cadence, instrument, period
    decision_ts     close stamp of the bar that decided the entry
    entry_ts        open stamp of the bar whose open filled the entry
    exit_ts         open stamp of the bar whose open filled the exit
    bars            bars held (the entry bar up to the bar before the exit fill)
    decision_close, entry_price, last_close, exit_price
                    the deciding close, the entry fill (an open), the close
                    that decided the exit, and the exit fill (an open)
    net, gross      the result after and before costs, as the surface runner counts a trip
    best, worst     the highest high and the lowest low of the bars held, against the entry fill
    bars_to_best, bars_to_worst
                    bars from the entry bar to the first bar that made each (0 is the entry bar)
    atr_frac        ATR(22) at the deciding close, as a share of that close
    touch_bars      where the spec has a target (target_atr or take_profit): bars
                    from the entry bar to the first bar whose HIGH reached the
                    target level, -1 if none did while the trade was held; null
                    for a spec without a target. The trade itself is still
                    decided on closes and filled at the next open.

``specs.parquet`` names each spec: rule, setting, family, cadence, and for a
``layers`` declaration its ``base`` (the bare spec it is built on) and its
``item`` (the variant's name, ``own`` for the base itself).

``days_<timeframe>.parquet``: spec, cadence, instrument, day (days since
1970-01-01, the day a bar closes in, a bar stamped at midnight belonging to
the day before), ``ret`` (the day's compounded net result), ``held`` (the
share of the day's bars with a position) and ``bars``.

Long or cash only: an excursion is read from the long side.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from pipeline.paths import repo_root
from strategy import feed, indicators as ind
from strategy import spec as sp
from strategy import surface
from strategy.census import account, load_declaration, make_asset, side_target
from strategy.engine import load_cost_model
from strategy.ledger import round_trips

DAY_MS = 86_400_000
ATR_N = 22
_FAR = np.iinfo(np.int64).max

TRIP_SCHEMA = {
    "spec": pl.String, "cadence": pl.String, "instrument": pl.String, "period": pl.String,
    "decision_ts": pl.Int64, "entry_ts": pl.Int64, "exit_ts": pl.Int64, "bars": pl.Int32,
    "decision_close": pl.Float64, "entry_price": pl.Float64, "last_close": pl.Float64, "exit_price": pl.Float64,
    "net": pl.Float64, "gross": pl.Float64, "best": pl.Float64, "worst": pl.Float64,
    "bars_to_best": pl.Int32, "bars_to_worst": pl.Int32, "atr_frac": pl.Float64, "touch_bars": pl.Int32,
}
DAY_SCHEMA = {"spec": pl.String, "cadence": pl.String, "instrument": pl.String, "day": pl.Int32,
              "ret": pl.Float64, "held": pl.Float64, "bars": pl.Int32}


def excursions(entries: np.ndarray, exits: np.ndarray, high: np.ndarray, low: np.ndarray,
               level: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Over the bars each trip was held (entry bar up to the bar before the
    exit fill): the highest high and lowest low, how many bars in each first
    came, and with ``level`` (one price per trip) the first bar whose high
    reached it, -1 if none."""
    length = exits - entries
    offs = np.r_[0, np.cumsum(length)[:-1]]
    within = np.arange(int(length.sum())) - np.repeat(offs, length)
    at = within + np.repeat(entries, length)
    h, lo = high[at], low[at]
    best = np.maximum.reduceat(h, offs)
    worst = np.minimum.reduceat(lo, offs)
    out = {"best": best, "worst": worst,
           "bars_to_best": np.minimum.reduceat(np.where(h == np.repeat(best, length), within, _FAR), offs),
           "bars_to_worst": np.minimum.reduceat(np.where(lo == np.repeat(worst, length), within, _FAR), offs)}
    if level is not None:
        first = np.minimum.reduceat(np.where(h >= np.repeat(level, length), within, _FAR), offs)
        out["touch"] = np.where(first == _FAR, -1, first)
    return out


def target_level(spec: sp.Spec, bars: dict, decided: np.ndarray) -> np.ndarray | None:
    """The price of the spec's target for trades decided at bars ``decided``."""
    close = bars["close"]
    for e in spec.exits:
        if e["kind"] == "target_atr":
            a = ind.atr(bars["high"], bars["low"], close, int(e["n"]))
            return close[decided] + float(e["k"]) * a[decided]
        if e["kind"] == "take_profit":
            return close[decided] * (1.0 + float(e["pct"]))
    return None


def spec_rows(uni, decl: dict, periods: dict[str, tuple[int, int]], spec: sp.Spec, rate: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(trips, days) of one spec on every instrument."""
    if spec.side != "long_flat":
        raise ValueError("the trip table is long or cash only")
    trips, days = [], []
    for inst in decl["instruments"]:
        if not sp.usable(spec, inst, uni.get):
            continue
        bars = uni.get(inst, spec.cadence)
        ts, ts_open, open_, close = bars["ts_ms"], bars["ts_open_ms"], bars["open"], bars["close"]
        state, _ = sp.evaluate(spec, inst, uni.get)
        a = make_asset(inst, bars, np.full(close.size, rate))
        net, held, _ = account(side_target(state, spec.side), a.gap, a.intra, a.rate)
        masks = surface.period_masks(ts, periods, 0)
        scored = np.zeros(ts.size, dtype=bool)
        label = np.full(ts.size, "", dtype=object)
        for p, m in masks.items():
            scored |= m
            label[m] = p
        base = {"spec": spec.id, "cadence": spec.cadence, "instrument": inst}
        entries, exits, r = round_trips(net, held)
        keep = scored[entries] if entries.size else np.zeros(0, dtype=bool)
        if keep.any():
            entries, exits, r = entries[keep], exits[keep], r[keep]
            d = entries - 1                                          # the close that decided the entry
            ex = excursions(entries, exits, bars["high"], bars["low"], target_level(spec, bars, d))
            atr = ind.atr(bars["high"], bars["low"], close, ATR_N)
            fill = open_[entries]
            trips.append(pl.DataFrame({
                **{k: [v] * entries.size for k, v in base.items()}, "period": label[entries].tolist(),
                "decision_ts": ts[d], "entry_ts": ts_open[entries], "exit_ts": ts_open[exits], "bars": exits - entries,
                "decision_close": close[d], "entry_price": fill, "last_close": close[exits - 1], "exit_price": open_[exits],
                "net": r, "gross": open_[exits] / fill - 1.0, "best": ex["best"] / fill - 1.0, "worst": ex["worst"] / fill - 1.0,
                "bars_to_best": ex["bars_to_best"], "bars_to_worst": ex["bars_to_worst"], "atr_frac": atr[d] / close[d],
                "touch_bars": ex["touch"] if "touch" in ex else [None] * entries.size,
            }, schema=TRIP_SCHEMA))
        if scored.any():
            day = ((ts - 1) // DAY_MS)[scored]
            first = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
            lr = np.log1p(np.maximum(net[scored], -0.999999))
            n_bars = np.diff(np.r_[first, day.size])
            days.append(pl.DataFrame({
                **{k: [v] * first.size for k, v in base.items()}, "day": day[first],
                "ret": np.expm1(np.add.reduceat(lr, first)),
                "held": np.add.reduceat((held[scored] != 0).astype(np.float64), first) / n_bars, "bars": n_bars,
            }, schema=DAY_SCHEMA))
    return (pl.concat(trips) if trips else pl.DataFrame(schema=TRIP_SCHEMA),
            pl.concat(days) if days else pl.DataFrame(schema=DAY_SCHEMA))


def spec_table(decl: dict, specs: list[sp.Spec]) -> pl.DataFrame:
    """One row per spec: what it is and, in a ``layers`` declaration, which
    base it is built on and which variant it is."""
    place: dict[str, tuple[str, str]] = {}
    lay = decl["specs"].get("layers")
    if lay:
        for r in surface.layer_rows(decl, lay):
            if r["role"] in ("base", "variant"):
                place.setdefault(r["spec"].id, (r["base"], r["variant"] or "own"))
    return pl.DataFrame([{"spec": s.id, "rule": s.rule, "setting": s.label, "family": s.family, "cadence": s.cadence,
                          "base": place.get(s.id, (s.id, "own"))[0], "item": place.get(s.id, (s.id, "own"))[1]} for s in specs])


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

_W: dict = {}


def _init(decl: dict, periods: dict, rate: float, a: int, b: int) -> None:
    _W.update(decl=decl, periods=periods, rate=rate, uni=surface.Universe("klines", None, a, b))


def _work(spec_dict: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    return spec_rows(_W["uni"], _W["decl"], _W["periods"], sp.from_dict(spec_dict), _W["rate"])


class _Sink:
    """One parquet file written a row group at a time, then moved into place."""

    def __init__(self, path: Path, schema: dict):
        self.path, self.tmp = path, path.with_suffix(".parquet.tmp")
        self.empty = pl.DataFrame(schema=schema)
        self.writer = pq.ParquetWriter(self.tmp, self.empty.to_arrow().schema, compression="zstd")
        self.buf: list[pl.DataFrame] = []
        self.held = 0
        self.rows = 0

    def add(self, df: pl.DataFrame) -> None:
        if df.height:
            self.buf.append(df)
            self.held += df.height
        if self.held >= 2_000_000:
            self.flush()

    def flush(self) -> None:
        if self.buf:
            self.writer.write_table(pl.concat(self.buf).to_arrow().cast(self.writer.schema))
            self.rows += self.held
            self.buf, self.held = [], 0

    def close(self) -> int:
        self.flush()
        self.writer.close()
        os.replace(self.tmp, self.path)
        return self.rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--declaration", required=True)
    ap.add_argument("--out", default="runs/trips")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cadences", nargs="*", help="only these timeframes")
    ap.add_argument("--dry-run", action="store_true", help="allow an uncommitted declaration; outputs are stamped DRY")
    args = ap.parse_args(argv)
    decl_path = Path(args.declaration)
    decl, decl_sha = load_declaration(decl_path)
    if surface._git("status", "--porcelain", "--", str(decl_path)) and not args.dry_run:
        print(f"refusing to run: {decl_path} is not committed. Commit it first, or pass --dry-run.", file=sys.stderr)
        return 2
    if decl.get("source", "klines") != "klines":
        print("this runner reads the venue kline cache only", file=sys.stderr)
        return 2
    sealed = set(decl.get("sealed_periods") or [])
    periods = {k: (feed.ms(v[0]), feed.ms(v[1])) for k, v in decl["periods"].items() if k not in sealed}
    start_ms, end_ms = feed.ms(decl["history_start"]), max(b for _, b in periods.values())
    costs = load_cost_model("crypto")
    rate = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / 1e4
    specs = surface.specs_of(decl)
    if args.cadences:
        specs = [s for s in specs if s.cadence in set(args.cadences)]
    out_dir = repo_root() / args.out / (decl["id"] + ("_DRY" if args.dry_run else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_table(decl, specs).write_parquet(out_dir / "specs.parquet")
    print(f"[trips] {decl['id']}: {len(specs)} specs, periods {sorted(periods)}, sealed and not read: {sorted(sealed)}", flush=True)
    t0 = time.time()
    by_cad: dict[str, list[sp.Spec]] = {}
    for s in specs:
        by_cad.setdefault(s.cadence, []).append(s)
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    counts = {}
    for cad in sorted(by_cad, key=lambda c: -feed.WIDTH_MS[c]):
        group = by_cad[cad]
        t1 = time.time()
        trips = _Sink(out_dir / f"trips_{cad}.parquet", TRIP_SCHEMA)
        days = _Sink(out_dir / f"days_{cad}.parquet", DAY_SCHEMA)
        with Pool(min(args.workers, max(1, len(group))), initializer=_init, initargs=(decl, periods, rate, start_ms, end_ms)) as pool:
            for tr, dy in pool.imap_unordered(_work, [s.to_dict() for s in group], chunksize=2):
                trips.add(tr)
                days.add(dy)
        counts[cad] = {"specs": len(group), "trips": trips.close(), "days": days.close()}
        print(f"[{cad}] {len(group)} specs, {counts[cad]['trips']} trips, {time.time() - t1:.0f}s", flush=True)
    meta = {"declaration": str(decl_path).replace("\\", "/"), "declaration_sha256": decl_sha, "id": decl["id"],
            "periods": {k: decl["periods"][k] for k in periods}, "n_specs": len(specs), "cost_per_side": rate, "atr_n": ATR_N,
            "counts": counts, "git_commit": surface._git("rev-parse", "HEAD"),
            "git_dirty": bool(surface._git("status", "--porcelain", "--", "strategy", "config")),
            "dry_run": bool(args.dry_run), "seconds": round(time.time() - t0, 1),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(specs)} specs -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
