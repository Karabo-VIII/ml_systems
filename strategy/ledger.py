"""Expectancy ledger: what one round trip earned, by year and by the state of
the market when the trade was decided.

    python -m strategy.ledger --declaration config/static_expectancy_v1.yaml

Each strategy is read through ``spec.evaluate`` and accounted like every other
run, on the same history, so a round trip here is the round trip the surface
runner counted. Each trade is then tagged with the market state as of its
decision bar (the close before the fill), from daily bars only.

Outputs under ``runs/ledger/<id>/``: ``trips.parquet`` holds one row per
(spec, instrument, period, state, value) with the count, the winners and the
sums an expectancy needs; ``lists.parquet`` says which spec is in which list.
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

from pipeline.paths import repo_root
from strategy import feed, rules
from strategy import spec as sp
from strategy import surface
from strategy.census import account, declared_settings, load_declaration, make_asset, side_target
from strategy.engine import load_cost_model

DAY_MS = 86_400_000
STATES = ("coin_trend", "btc_trend", "breadth", "vol")
UNKNOWN = "unknown"
TREND_N = 200
VOL_N = 30
VOL_MIN_PRIOR = 180
BREADTH_MIN = 5


# --------------------------------------------------------------------------
# round trips
# --------------------------------------------------------------------------

def round_trips(net: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(entry bar, exit bar, net result) of every closed round trip. The entry
    bar is the bar whose open fills the entry; the exit bar pays the exit
    cost. The same trips ``surface.trade_stats`` counts."""
    prev = np.r_[0.0, held[:-1]]
    entries = np.flatnonzero((held != 0) & (prev == 0))
    exits = np.flatnonzero((held == 0) & (prev != 0))
    if entries.size == 0 or exits.size == 0:
        z = np.array([], dtype=np.int64)
        return z, z, np.array([])
    exits = exits[exits > entries[0]]
    k = min(entries.size, exits.size)
    entries, exits = entries[:k], exits[:k]
    cs = np.concatenate([[0.0], np.cumsum(np.log1p(np.maximum(net, -0.999999)))])
    return entries, exits, np.expm1(cs[exits + 1] - cs[entries])


# --------------------------------------------------------------------------
# the market state, from daily bars
# --------------------------------------------------------------------------

def _year_of(ts_ms: np.ndarray) -> np.ndarray:
    """Calendar year of the day a close-stamped daily bar covers."""
    return ((ts_ms - 1) // DAY_MS).astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970


def trend_state(daily: dict) -> np.ndarray:
    """1 up, 0 down, -1 unknown: daily close against its own 200-day average."""
    state, valid = rules.compute("price_sma", {"n": TREND_N}, daily)
    return np.where(valid, (state > 0).astype(np.int8), -1).astype(np.int8)


def vol_state(daily: dict) -> np.ndarray:
    """0 low, 1 mid, 2 high, -1 unknown: 30-day realised volatility against
    the terciles of the same coin's values over the previous calendar year."""
    close = daily["close"]
    lr = np.full(close.size, np.nan)
    lr[1:] = np.log(close[1:] / close[:-1])
    rv = np.full(close.size, np.nan)
    if close.size > VOL_N:
        w = np.lib.stride_tricks.sliding_window_view(lr[1:], VOL_N)
        rv[VOL_N:] = w.std(axis=1, ddof=1)
    year = _year_of(daily["ts_ms"])
    out = np.full(close.size, -1, dtype=np.int8)
    for y in np.unique(year):
        prior = rv[(year == y - 1) & np.isfinite(rv)]
        if prior.size < VOL_MIN_PRIOR:
            continue
        lo, hi = np.quantile(prior, [1.0 / 3.0, 2.0 / 3.0])
        cur = (year == y) & np.isfinite(rv)
        out[cur] = np.where(rv[cur] <= lo, 0, np.where(rv[cur] <= hi, 1, 2))
    return out


def breadth_state(trends: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(daily close stamps, state) with 1 broad, 0 narrow, -1 unknown: the
    share of coins whose trend is up, over the coins whose trend is defined on
    that day. A coin with no bar for a day is not counted that day."""
    grid = np.unique(np.concatenate([ts for ts, _ in trends.values()]))
    up = np.zeros(grid.size)
    known = np.zeros(grid.size)
    for ts, st in trends.values():
        at = np.searchsorted(grid, ts)
        up[at] += st == 1
        known[at] += st >= 0
    out = np.full(grid.size, -1, dtype=np.int8)
    ok = known >= BREADTH_MIN
    out[ok] = (up[ok] / known[ok] >= 0.5).astype(np.int8)
    return grid, out


def market_states(get_daily, instruments: list[str]) -> dict:
    """Every state series, each as (daily close stamps, integer codes)."""
    per: dict = {}
    trends = {}
    for inst in dict.fromkeys(list(instruments) + ["BTCUSDT"]):
        d = get_daily(inst)
        if d is None:
            continue
        t = trend_state(d)
        trends[inst] = (d["ts_ms"], t)
        per[inst] = {"coin_trend": (d["ts_ms"], t), "vol": (d["ts_ms"], vol_state(d))}
    grid, b = breadth_state({k: v for k, v in trends.items() if k in instruments})
    return {"per": per, "btc_trend": trends.get("BTCUSDT"), "breadth": (grid, b)}


_NAMES = {"coin_trend": {1: "up", 0: "down"}, "btc_trend": {1: "up", 0: "down"},
          "breadth": {1: "broad", 0: "narrow"}, "vol": {0: "low", 1: "mid", 2: "high"}}


def as_of(series: tuple[np.ndarray, np.ndarray] | None, decision_ts: np.ndarray) -> np.ndarray:
    """The code of the last daily bar closed at or before each decision; -1
    when there is none."""
    if series is None:
        return np.full(decision_ts.size, -1, dtype=np.int8)
    ts, code = series
    at = np.searchsorted(ts, decision_ts, side="right") - 1
    return np.where(at >= 0, code[np.clip(at, 0, None)], -1).astype(np.int8)


def tags(states: dict, instrument: str, decision_ts: np.ndarray) -> dict[str, np.ndarray]:
    own = states["per"].get(instrument, {})
    return {"coin_trend": as_of(own.get("coin_trend"), decision_ts), "btc_trend": as_of(states["btc_trend"], decision_ts),
            "breadth": as_of(states["breadth"], decision_ts), "vol": as_of(own.get("vol"), decision_ts)}


# --------------------------------------------------------------------------
# one spec
# --------------------------------------------------------------------------

def _agg(r: np.ndarray, bars_held: np.ndarray) -> dict:
    win = r > 0
    return {"trips": int(r.size), "wins": int(win.sum()), "sum": float(r.sum()), "sq": float((r * r).sum()),
            "win_sum": float(r[win].sum()), "loss_sum": float(r[~win].sum()), "bars": int(bars_held.sum())}


def run_spec(uni: surface.Universe, states: dict, decl: dict, periods: dict[str, tuple[int, int]], spec: sp.Spec, rate: float) -> list[dict]:
    rows = []
    for inst in decl["instruments"]:
        if not sp.usable(spec, inst, uni.get):
            continue
        bars = uni.get(inst, spec.cadence)
        state, _ = sp.evaluate(spec, inst, uni.get)
        a = make_asset(inst, bars, np.full(bars["close"].size, rate))
        net, held, _ = account(side_target(state, spec.side), a.gap, a.intra, a.rate)
        entries, exits, r = round_trips(net, held)
        if entries.size == 0:
            continue
        ts = bars["ts_ms"]
        tg = tags(states, inst, ts[entries - 1])              # the close that decided the entry
        held_bars = exits - entries
        masks = surface.period_masks(ts, periods, 0)
        for p, m in masks.items():
            keep = m[entries]
            if not keep.any():
                continue
            base = {"spec": spec.id, "cadence": spec.cadence, "family": spec.family, "instrument": inst, "period": p}
            rows.append({**base, "state": "all", "value": "all", **_agg(r[keep], held_bars[keep])})
            for name in STATES:
                code = tg[name]
                for c in np.unique(code[keep]):
                    sel = keep & (code == c)
                    rows.append({**base, "state": name, "value": _NAMES[name].get(int(c), UNKNOWN), **_agg(r[sel], held_bars[sel])})
    return rows


# --------------------------------------------------------------------------
# the declared strategies
# --------------------------------------------------------------------------

def declared_specs(decl: dict) -> tuple[list[sp.Spec], pl.DataFrame]:
    """Every spec of every list and of the reference population, and the
    table saying which list each is in."""
    root = repo_root()
    side = decl.get("side", "long_flat")
    by_id: dict[str, sp.Spec] = {}
    member = []
    pools: dict[str, dict[str, sp.Spec]] = {}
    for name, d in decl["lists"].items():
        src = d["specs_from"]
        if src not in pools:
            pools[src] = {s.id: s for s in surface.specs_of(load_declaration(root / src)[0])}
        ids = load_declaration(root / d["file"])[0][d["key"]]
        missing = [i for i in ids if i not in pools[src]]
        if missing:
            raise KeyError(f"list {name}: {len(missing)} ids are not specs of {src}, first {missing[0]}")
        for i in ids:
            by_id[i] = pools[src][i]
            member.append({"list": name, "spec": i})
    cdecl, _ = load_declaration(root / "config" / "strategy_static_2020.yaml")
    for rule_name, params, _ in declared_settings(cdecl):
        for c in decl["reference"]["cadences"]:
            s = sp.bare(rule_name, params, c, side)
            by_id.setdefault(s.id, s)
            member.append({"list": "all_bare", "spec": s.id})
    return list(by_id.values()), pl.DataFrame(member)


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

_W: dict = {}


def _init(decl: dict, periods: dict, rate: float, a: int, b: int, a_state: int) -> None:
    uni = surface.Universe("klines", None, a, b)
    daily = surface.Universe("klines", None, a_state, b)
    _W.update(decl=decl, periods=periods, rate=rate, uni=uni,
              states=market_states(lambda inst: daily.get(inst, "time_1d"), list(decl["instruments"])))


def _work(spec_dict: dict) -> list[dict]:
    return run_spec(_W["uni"], _W["states"], _W["decl"], _W["periods"], sp.from_dict(spec_dict), _W["rate"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--declaration", required=True)
    ap.add_argument("--out", default="runs/ledger")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="allow an uncommitted declaration; outputs are stamped DRY")
    args = ap.parse_args(argv)
    decl_path = Path(args.declaration)
    decl, decl_sha = load_declaration(decl_path)
    if surface._git("status", "--porcelain", "--", str(decl_path)) and not args.dry_run:
        print(f"refusing to run: {decl_path} is not committed. Commit it first, or pass --dry-run.", file=sys.stderr)
        return 2
    if decl.get("sealed_periods"):
        print("this runner reads no sealed period; the declaration names one", file=sys.stderr)
        return 2
    periods = {k: (feed.ms(v[0]), feed.ms(v[1])) for k, v in decl["periods"].items()}
    start_ms, end_ms = feed.ms(decl["history_start"]), max(b for _, b in periods.values())
    costs = load_cost_model("crypto")
    rate = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / 1e4
    specs, member = declared_specs(decl)
    out_dir = repo_root() / args.out / (decl["id"] + ("_DRY" if args.dry_run else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ledger] {decl['id']}: {len(specs)} specs, periods {sorted(periods)}", flush=True)
    t0 = time.time()
    rows: list[dict] = []
    by_cad: dict[str, list[sp.Spec]] = {}
    for s in specs:
        by_cad.setdefault(s.cadence, []).append(s)
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    for cad in sorted(by_cad, key=lambda c: -feed.WIDTH_MS[c]):
        group = by_cad[cad]
        t1 = time.time()
        with Pool(min(args.workers, max(1, len(group))), initializer=_init,
                  initargs=(decl, periods, rate, start_ms, end_ms, feed.ms(decl["state_history_start"]))) as pool:
            for res in pool.imap_unordered(_work, [s.to_dict() for s in group], chunksize=4):
                rows.extend(res)
        print(f"[{cad}] {len(group)} specs, {time.time() - t1:.0f}s", flush=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(out_dir / "trips.parquet")
    member.write_parquet(out_dir / "lists.parquet")
    meta = {"declaration": str(decl_path).replace("\\", "/"), "declaration_sha256": decl_sha, "id": decl["id"],
            "periods": decl["periods"], "n_specs": len(specs), "cost_per_side": rate,
            "git_commit": surface._git("rev-parse", "HEAD"),
            "git_dirty": bool(surface._git("status", "--porcelain", "--", "strategy", "config")),
            "dry_run": bool(args.dry_run), "seconds": round(time.time() - t0, 1),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(specs)} specs -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
