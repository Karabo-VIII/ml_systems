"""Run a declared census of static rules: every rule x setting x cadence x
instrument, once, causally, through the engine's accounting.

    python -m strategy.census --declaration config/strategy_static_2020.yaml \
        --market crypto --mode discovery

The declaration file fixes the rules, settings, windows and pass marks. It
must be committed, unmodified, before a run; the run records its hash.

Two modes. ``discovery`` scores only the FIND and CONFIRM months: no return
from a sealed month is aggregated or written. ``reveal`` needs a freeze file
and scores every month. Positions are identical in both modes, because a rule
is a fixed formula that reads only the past.

Outputs go to ``runs/strategy/<id>/<market>/<mode>/`` (not tracked):
``cells.parquet`` (one row per strategy x side x instrument x window),
``strategies.parquet`` (the pooled book per strategy x side x window),
``months.parquet``, ``book_daily.parquet`` and ``meta.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pipeline.dataset import gold_dir, load_gold
from pipeline.paths import repo_root
from pipeline.symbols import canonical_instrument
from strategy import nulls, rules
from strategy.engine import _half_spread_frac, load_cost_model

DAY_MS = 86_400_000
_BPS = 1e4
_LOAD_COLS = [
    "ts_ms", "ts_open_ms", "open", "high", "low", "close", "volume",
    "buy_volume", "sell_volume", "spread_mean", "bid_close", "ask_close", "carry_pct",
]
_RULE_COLS = ["open", "high", "low", "close", "volume", "buy_volume", "sell_volume"]
SIDES = ("long_flat", "long_short")
# Stress runs only: every cost is multiplied by this. 1.0 is the declared accounting.
COST_MULT = 1.0
CONTIGUOUS = {"c1": [1, 2, 3, 4], "c2": [5, 6, 7, 8], "c3": [9, 10, 11, 12]}


# --------------------------------------------------------------------------
# declaration
# --------------------------------------------------------------------------

def load_declaration(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


def setting_label(rule_name: str, params: dict) -> str:
    return f"{rule_name}({','.join(_fmt(v) for v in params.values())})"


def _fmt(v) -> str:
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def declared_settings(decl: dict) -> list[tuple[str, dict, str]]:
    out = []
    for name, settings in decl["rules"].items():
        if name not in rules.RULES:
            raise KeyError(f"declared rule {name} is not in strategy/rules.py")
        for params in settings:
            out.append((name, dict(params or {}), setting_label(name, dict(params or {}))))
    labels = [x[2] for x in out]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate setting labels in the declaration")
    return out


def window_groups(decl: dict, mode: str) -> dict[str, list[int]]:
    w = decl["windows"]
    groups = {"find": list(w["find"]), "confirm": list(w["confirm"])}
    if mode == "reveal":
        groups["sealed"] = list(w["sealed"])
        groups.update(CONTIGUOUS)
    return groups


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

@dataclass
class Asset:
    name: str
    bars: dict
    n: int
    gap: np.ndarray
    intra: np.ndarray
    rate: np.ndarray
    bh: np.ndarray
    month: np.ndarray
    dom: np.ndarray
    day: np.ndarray
    grid_idx: np.ndarray = field(default=None)
    up: np.ndarray = field(default=None)
    down: np.ndarray = field(default=None)


def calendar_parts(ts_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UTC month (1-12), day of month (1-31) and day number for bars stamped
    at their close. A bar that closes at midnight belongs to the day it
    covered, so the stamp is moved back one millisecond first."""
    day = (np.asarray(ts_ms, dtype=np.int64) - 1) // DAY_MS
    d = day.astype("datetime64[D]")
    m = d.astype("datetime64[M]")
    month = m.astype(np.int64) % 12 + 1
    dom = (d - m.astype("datetime64[D]")).astype(np.int64) + 1
    return month, dom, day


def accounting_arrays(open_: np.ndarray, close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar gap (prior close to this open) and intrabar (open to close)
    returns, with the engine's conventions: both are 0 on bar 0."""
    n = close.size
    gap = np.zeros(n)
    intra = np.zeros(n)
    ok_gap = (close[:-1] > 0) & np.isfinite(close[:-1]) & np.isfinite(open_[1:])
    ok_in = (open_[1:] > 0) & np.isfinite(open_[1:]) & np.isfinite(close[1:])
    gap[1:] = np.where(ok_gap, open_[1:] / np.where(ok_gap, close[:-1], 1.0) - 1.0, 0.0)
    intra[1:] = np.where(ok_in, close[1:] / np.where(ok_in, open_[1:], 1.0) - 1.0, 0.0)
    return gap, intra


def account(target: np.ndarray, gap: np.ndarray, intra: np.ndarray, rate: np.ndarray):
    """The engine's open-fill accounting, vectorised.

    ``target[t]`` is decided at the close of bar t and held from the open of
    bar t+1. Returns (net return, held position, cost) per bar. Checked
    against ``strategy.engine.run_backtest`` in tests/test_census.py.
    """
    n = target.size
    held = np.zeros(n)
    held[1:] = target[:-1]
    prev = np.zeros(n)
    prev[1:] = held[:-1]
    cost = np.abs(held - prev) * rate
    cost[0] = 0.0
    return prev * gap + held * intra - cost, held, cost


def zigzag(close: np.ndarray, pct: float) -> tuple[np.ndarray, np.ndarray]:
    """Swing pivots of at least ``pct``, found looking back over the whole
    series. Returns (pivot index, kind) with kind +1 for a high and -1 for a
    low. This looks ahead by construction and is used only to describe
    results, never inside a rule or a pass mark."""
    idx: list[int] = []
    kind: list[int] = []
    n = close.size
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    hi = lo = 0
    trend = 0
    for i in range(1, n):
        p = close[i]
        if trend == 0:
            if p > close[hi]:
                hi = i
            if p < close[lo]:
                lo = i
            if p >= close[lo] * (1.0 + pct) and lo < i:
                idx.append(lo); kind.append(-1); trend = 1; hi = i
            elif p <= close[hi] * (1.0 - pct) and hi < i:
                idx.append(hi); kind.append(1); trend = -1; lo = i
        elif trend == 1:
            if p > close[hi]:
                hi = i
            elif p <= close[hi] * (1.0 - pct):
                idx.append(hi); kind.append(1); trend = -1; lo = i
        else:
            if p < close[lo]:
                lo = i
            elif p >= close[lo] * (1.0 + pct):
                idx.append(lo); kind.append(-1); trend = 1; hi = i
    if trend == 1 and (not idx or idx[-1] != hi):
        idx.append(hi); kind.append(1)
    elif trend == -1 and (not idx or idx[-1] != lo):
        idx.append(lo); kind.append(-1)
    return np.asarray(idx, dtype=np.int64), np.asarray(kind, dtype=np.int64)


def leg_masks(ts_ms: np.ndarray, pivot_ts: np.ndarray, pivot_kind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For bars stamped ``ts_ms``: is the bar inside a rally leg (low to
    high) or a decline leg (high to low)? Bars outside any leg are neither."""
    up = np.zeros(ts_ms.size, dtype=bool)
    down = np.zeros(ts_ms.size, dtype=bool)
    if pivot_ts.size < 2:
        return up, down
    k = np.searchsorted(pivot_ts, ts_ms, side="left") - 1
    inside = (k >= 0) & (k < pivot_ts.size - 1)
    start_kind = np.zeros(ts_ms.size, dtype=np.int64)
    start_kind[inside] = pivot_kind[k[inside]]
    up[inside & (start_kind == -1)] = True
    down[inside & (start_kind == 1)] = True
    return up, down


def opens_at_weekend(ts_open_ms: np.ndarray) -> np.ndarray:
    """True for a bar that opens on a Saturday or a Sunday, UTC."""
    weekday = (np.asarray(ts_open_ms, dtype=np.int64) // DAY_MS + 3) % 7   # Monday = 0
    return weekday >= 5


def carry_accrual(carry_pct: np.ndarray, ts_ms: np.ndarray, ts_open_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interest earned by one unit long, split the way the engine splits a bar.

    ``carry_pct`` is the yearly rate difference, base minus quote, in percent.
    The first part accrues over the gap from the prior close to this open
    (earned at the position held across the gap, so the days of a weekend go
    to the pre-weekend position). The second accrues over the bar itself. A
    missing rate accrues nothing. Bar 0 has no gap.
    """
    c = np.nan_to_num(np.asarray(carry_pct, dtype=np.float64), nan=0.0) / 100.0 / 365.0
    ts = np.asarray(ts_ms, dtype=np.int64)
    to = np.asarray(ts_open_ms, dtype=np.int64)
    gap_days = np.zeros(ts.size)
    gap_days[1:] = np.maximum(to[1:] - ts[:-1], 0) / DAY_MS
    bar_days = np.maximum(ts - to, 0) / DAY_MS
    bar_days[0] = 0.0
    return c * gap_days, c * bar_days


def market_options(decl: dict, market: str) -> dict:
    scope = decl["scope"][market]
    return {"drop_weekend_opens": bool(scope.get("drop_weekend_opens", False)),
            "carry_column": scope.get("carry_column")}


def _frame(root: Path, asset: str, bar_type: str, window: tuple[int, int], opts: dict | None = None) -> pl.DataFrame | None:
    have: set[str] = set()
    for part in sorted(gold_dir(root, bar_type).glob(f"{canonical_instrument(asset)}_*.parquet")):
        have |= set(pl.read_parquet_schema(part))
    try:
        df = load_gold(asset, bar_type, root=root, columns=[c for c in _LOAD_COLS if c in have])
    except FileNotFoundError:
        return None
    df = df.filter((pl.col("ts_ms") > window[0]) & (pl.col("ts_ms") <= window[1])).sort("ts_ms")
    df = df.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in ("open", "high", "low", "close")))
    if opts and opts.get("drop_weekend_opens") and df.height:
        df = df.filter(pl.Series(~opens_at_weekend(df["ts_open_ms"].to_numpy())))
    return df if df.height else None


def make_asset(name: str, bars: dict, rate: np.ndarray, carry_pct: np.ndarray | None = None) -> Asset:
    """Build the per-instrument arrays from bars and a per-bar cost rate.

    With ``carry_pct`` the interest accrual is folded into the gap and
    intrabar returns, so wealth, buy and hold, and the shift test all carry it.
    """
    gap, intra = accounting_arrays(bars["open"], bars["close"])
    if carry_pct is not None:
        add_gap, add_intra = carry_accrual(carry_pct, bars["ts_ms"], bars["ts_open_ms"])
        gap = gap + add_gap
        intra = intra + add_intra
    month, dom, day = calendar_parts(bars["ts_ms"])
    n = bars["close"].size
    return Asset(name, bars, n, gap, intra, np.broadcast_to(np.asarray(rate, dtype=np.float64), (n,)).copy(),
                 gap + intra, month, dom, day)


def load_asset(root: Path, asset: str, bar_type: str, window: tuple[int, int], market: str,
               opts: dict | None = None) -> Asset | None:
    df = _frame(root, asset, bar_type, window, opts)
    if df is None:
        return None
    bars: dict = {
        "ts_ms": df["ts_ms"].to_numpy().astype(np.int64),
        "ts_open_ms": df["ts_open_ms"].to_numpy().astype(np.int64),
    }
    for c in _RULE_COLS:
        if c in df.columns and df[c].null_count() < df.height:
            bars[c] = np.asarray(df[c].to_numpy(), dtype=np.float64)
    costs = load_cost_model(market)
    half = _half_spread_frac(df, bars["open"], costs.half_spread_bps)
    carry = None
    col = (opts or {}).get("carry_column")
    if col:
        if col not in df.columns:
            raise KeyError(f"{asset} {bar_type}: the declaration asks for carry from {col}, which gold does not have")
        carry = np.asarray(df[col].to_numpy(), dtype=np.float64)
    rate = (costs.fee_bps + costs.slippage_bps) / _BPS + half
    if COST_MULT != 1.0:
        rate = rate * COST_MULT
    return make_asset(asset, bars, rate, carry)


def window_ms(decl: dict) -> tuple[int, int]:
    a, b = decl["scope"]["window_utc"]
    to_ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))
    return to_ms(a), to_ms(b)


def make_context(assets: list[Asset], refs: dict[str, tuple[np.ndarray, np.ndarray]], swing_pct: float) -> dict:
    """The common time grid and the after-the-fact rally and decline legs.

    ``refs`` maps an instrument to (close stamps, closes) of its hourly bars,
    the one series the legs are measured on at every cadence.
    """
    grid = np.unique(np.concatenate([a.bars["ts_ms"] for a in assets]))
    g_month, g_dom, g_day = calendar_parts(grid)
    for a in assets:
        a.grid_idx = np.searchsorted(grid, a.bars["ts_ms"])
        if a.name in refs:
            rts, rc = refs[a.name]
            pi, pk = zigzag(np.asarray(rc, dtype=np.float64), swing_pct)
            a.up, a.down = leg_masks(a.bars["ts_ms"], np.asarray(rts, dtype=np.int64)[pi], pk)
        else:
            a.up = np.zeros(a.n, dtype=bool)
            a.down = np.zeros(a.n, dtype=bool)
    return {"assets": assets, "grid": grid, "g_month": g_month, "g_dom": g_dom, "g_day": g_day}


def load_cadence(decl: dict, market: str, bar_type: str, root: Path) -> dict:
    """Everything one cadence needs, read from gold."""
    scope = decl["scope"][market]
    opts = market_options(decl, market)
    win = window_ms(decl)
    assets: list[Asset] = []
    refs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in scope["instruments"]:
        a = load_asset(root, name, bar_type, win, market, opts)
        if a is None:
            continue
        assets.append(a)
        ref = _frame(root, name, "time_1h", win, opts)
        if ref is not None:
            refs[name] = (ref["ts_ms"].to_numpy().astype(np.int64), np.asarray(ref["close"].to_numpy(), dtype=np.float64))
    if not assets:
        raise FileNotFoundError(f"no gold for {market} {bar_type} under {root}")
    return make_context(assets, refs, float(scope["swing_pct"]))


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def _max_dd(r: np.ndarray) -> float:
    if r.size == 0:
        return 0.0
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))


def _wealth(r: np.ndarray) -> float:
    return float(np.prod(1.0 + r)) if r.size else 1.0


def side_target(state: np.ndarray, side: str) -> np.ndarray:
    if side == "long_flat":
        return (state > 0).astype(np.float64)
    if side == "long_short":
        return state.astype(np.float64)
    raise ValueError(side)


def run_strategy(ctx: dict, decl: dict, mode: str, bar_type: str, rule_name: str, params: dict, label: str, market: str) -> dict:
    """Score one rule x setting x cadence over every instrument, both sides.

    Returns rows for the cells, strategies, months and book_daily tables.
    """
    groups = window_groups(decl, mode)
    base = list(groups)                         # groups scored by FFT
    derived = {"disc": ["find", "confirm"]}
    if mode == "reveal":
        derived["year"] = ["find", "confirm", "sealed"]
    allowed_months = sorted({m for g in groups.values() for m in g})
    emb = int(decl["windows"]["embargo_days"])
    elig = decl["eligibility"]
    spec = rules.RULES[rule_name]
    assets: list[Asset] = ctx["assets"]
    g_month, g_dom, g_day = ctx["g_month"], ctx["g_dom"], ctx["g_day"]
    g_scored = g_dom > emb
    g_masks = {g: np.isin(g_month, ms) & g_scored for g, ms in groups.items()}
    for d, parts in derived.items():
        g_masks[d] = np.logical_or.reduce([g_masks[p] for p in parts])
    g_allowed = np.isin(g_month, allowed_months) & g_scored
    n_grid = {g: int(m.sum()) for g, m in g_masks.items()}
    all_groups = base + list(derived)
    strategy_id = f"{label}|{bar_type}"

    out = {"cells": [], "strategies": [], "months": [], "daily": []}
    applicable = [a for a in assets if all(c in a.bars for c in spec.needs)]
    if not applicable:
        return out

    per_asset = []
    for a in applicable:
        state, valid = rules.compute(rule_name, params, a.bars)
        scored = a.dom > emb
        masks = {g: np.isin(a.month, ms) & scored for g, ms in groups.items()}
        for d, parts in derived.items():
            masks[d] = np.logical_or.reduce([masks[p] for p in parts])
        cover = {g: (float((valid & masks[g]).sum()) / n_grid[g] if n_grid[g] else 0.0) for g in all_groups}
        # the bars the null may use: from the first defined bar, trimmed for the FFT
        first = int(np.argmax(valid)) if valid.any() else a.n
        seg_len = nulls.fast_len(a.n - first) if a.n - first >= 64 else 0
        per_asset.append({"a": a, "state": state, "valid": valid, "masks": masks, "cover": cover,
                          "seg": a.n - seg_len if seg_len else None})

    eligible = [x for x in per_asset if x["cover"]["disc"] >= float(elig["min_scored_bars_frac"]) and x["seg"] is not None]
    n_elig = len(eligible)
    strat_ok = n_elig >= int(elig["min_instruments"])
    G = ctx["grid"].size

    for side in SIDES:
        book = np.zeros(G)
        book_bh = np.zeros(G)
        pooled_S: dict[str, list[np.ndarray]] = {g: [] for g in base}
        agg = {g: {"trades": 0, "turnover": 0.0, "tim": [], "cost": [], "pos": 0,
                   "rn": 0.0, "rd": 0.0, "dn": 0.0, "dd": 0.0} for g in all_groups}
        for x in per_asset:
            a: Asset = x["a"]
            net, held, cost = account(side_target(x["state"], side), a.gap, a.intra, a.rate)
            is_elig = any(x is e for e in eligible)
            S: dict[str, np.ndarray] = {}
            if x["seg"] is not None:
                s0 = x["seg"]
                for g in base:
                    y, k = nulls.window_terms(a.intra[s0:], a.gap[s0:], a.rate[s0:], x["masks"][g][s0:])
                    # the first bar of the segment carries no position from before it
                    S[g] = nulls.shift_sums(held[s0:], y, k)
                for d, parts in derived.items():
                    S[d] = np.sum([S[p] for p in parts], axis=0)
            if is_elig:
                book[a.grid_idx] += net
                book_bh[a.grid_idx] += a.bh
                for g in base:
                    pooled_S[g].append(S[g])
            traded = np.abs(np.diff(held, prepend=0.0))
            for g in all_groups:
                w = x["masks"][g]
                r = net[w]
                wealth = _wealth(r)
                p, null_med, n_sh = nulls.p_value(S[g]) if g in S else (float("nan"), float("nan"), 0)
                row = {
                    "strategy": strategy_id, "rule": rule_name, "setting": label, "family": spec.family,
                    "cadence": bar_type, "side": side, "instrument": a.name, "window": g,
                    "eligible": is_elig, "coverage": x["cover"][g], "n_scored": int(w.sum()),
                    "wealth": wealth, "sum_ret": float(r.sum()), "max_dd": _max_dd(r),
                    "bh_wealth": _wealth(a.bh[w]),
                    "trades": int((traded[w] > 0).sum()), "turnover": float(traded[w].sum()),
                    "time_in_market": float((held[w] != 0).mean()) if w.any() else 0.0,
                    "cost_sum": float(cost[w].sum()),
                    "rally_num": float(net[w & a.up].sum()), "rally_den": float(a.bh[w & a.up].sum()),
                    "decline_num": float(net[w & a.down].sum()), "decline_den": float(a.bh[w & a.down].sum()),
                    "p_shift": p, "null_median": null_med, "n_shifts": n_sh,
                }
                out["cells"].append(row)
                if is_elig:
                    ag = agg[g]
                    ag["trades"] += row["trades"]; ag["turnover"] += row["turnover"]
                    ag["tim"].append(row["time_in_market"]); ag["cost"].append(row["cost_sum"])
                    ag["pos"] += int(wealth > 1.0)
                    ag["rn"] += row["rally_num"]; ag["rd"] += row["rally_den"]
                    ag["dn"] += row["decline_num"]; ag["dd"] += row["decline_den"]
        if n_elig:
            book /= n_elig
            book_bh /= n_elig
        T = {g: nulls.pooled(pooled_S[g]) for g in base if pooled_S[g]}
        for d, parts in derived.items():
            if all(p in T for p in parts):
                T[d] = np.sum([T[p] for p in parts], axis=0)
        month_wealth = {}
        for m in allowed_months:
            mm = (g_month == m) & g_scored
            month_wealth[m] = _wealth(book[mm])
            out["months"].append({"strategy": strategy_id, "side": side, "month": int(m),
                                  "book_wealth": month_wealth[m], "bh_wealth": _wealth(book_bh[mm]),
                                  "sum_ret": float(book[mm].sum())})
        for g in all_groups:
            w = g_masks[g]
            ag = agg[g]
            p, null_med, n_sh = nulls.p_value(T[g]) if g in T else (float("nan"), float("nan"), 0)
            months_in = sorted({m for part in ([g] if g in groups else derived[g]) for m in groups[part]})
            out["strategies"].append({
                "strategy": strategy_id, "rule": rule_name, "setting": label, "family": spec.family,
                "cadence": bar_type, "side": side, "window": g, "market": market,
                "eligible": strat_ok, "n_eligible": n_elig, "n_applicable": len(applicable),
                "book_wealth": _wealth(book[w]), "book_max_dd": _max_dd(book[w]),
                "book_sum_ret": float(book[w].sum()), "bh_book_wealth": _wealth(book_bh[w]),
                "p_pooled": p, "null_median": null_med, "n_shifts": n_sh,
                "breadth": (ag["pos"] / n_elig) if n_elig else float("nan"),
                "months_positive": int(sum(month_wealth[m] > 1.0 for m in months_in)),
                "months_total": len(months_in),
                "trades": ag["trades"], "turnover": ag["turnover"],
                "time_in_market": float(np.mean(ag["tim"])) if ag["tim"] else float("nan"),
                "cost_sum": float(np.mean(ag["cost"])) if ag["cost"] else float("nan"),
                "rally_kept": (ag["rn"] / ag["rd"]) if ag["rd"] else float("nan"),
                "decline_taken": (ag["dn"] / ag["dd"]) if ag["dd"] else float("nan"),
            })
        if g_allowed.any():
            days = g_day[g_allowed]
            lr = np.log1p(np.maximum(book[g_allowed], -0.999999))
            starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
            sums = np.add.reduceat(lr, starts)
            for dnum, s in zip(days[starts], sums):
                out["daily"].append({"strategy": strategy_id, "side": side, "day": int(dnum), "ret": float(math.expm1(s))})
    return out


# --------------------------------------------------------------------------
# the causality gate
# --------------------------------------------------------------------------

def truncation_failures(bars: dict, settings: list[tuple[str, dict, str]], n_cuts: int = 12, seed: int = 7) -> list[str]:
    """Settings whose decision at bar t changes when later bars are removed.

    For each setting the rule is run on the full series and on the series cut
    at ``n_cuts`` random bars; the decision and the warm-up flag at the cut
    bar must be identical.
    """
    n = bars["close"].size
    rng = np.random.default_rng(seed)
    cuts = np.unique(np.r_[rng.integers(n // 3, n - 1, size=n_cuts), n - 1])
    bad = []
    for name, params, label in settings:
        if any(c not in bars for c in rules.RULES[name].needs):
            continue
        full_s, full_v = rules.compute(name, params, bars)
        for k in cuts:
            cut = {key: val[: k + 1] for key, val in bars.items()}
            s, v = rules.compute(name, params, cut)
            if s[k] != full_s[k] or v[k] != full_v[k]:
                bad.append(f"{label} at bar {int(k)}")
                break
    return bad


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

_W: dict = {}


def _init(decl: dict, market: str, mode: str, bar_type: str, root: str, cost_mult: float = 1.0) -> None:
    global COST_MULT
    COST_MULT = cost_mult
    _W["decl"], _W["market"], _W["mode"], _W["bar_type"] = decl, market, mode, bar_type
    _W["ctx"] = load_cadence(decl, market, bar_type, Path(root))


def _work(task: tuple[str, dict, str]) -> dict:
    name, params, label = task
    return run_strategy(_W["ctx"], _W["decl"], _W["mode"], _W["bar_type"], name, params, label, _W["market"])


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True).stdout.strip()


def inputs_digest(root: Path, bar_types: list[str], instruments: list[str]) -> str:
    """One hash over the sha256 sidecars of every gold partition read."""
    h = hashlib.sha256()
    for bt in sorted(set(bar_types) | {"time_1h"}):
        d = root / "gold" / bt
        for p in sorted(d.glob("*.sha256")) if d.exists() else []:
            if any(p.name.startswith(i + "_") for i in instruments):
                h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def effective_instruments(decl: dict, market: str, root: Path) -> float:
    """How many independent instruments the universe is worth.

    The participation ratio of the eigenvalues of the daily-return correlation
    matrix, on discovery-scored days only: N when the instruments are
    unrelated, 1 when they move as one.
    """
    scope = decl["scope"][market]
    months = list(decl["windows"]["find"]) + list(decl["windows"]["confirm"])
    emb = int(decl["windows"]["embargo_days"])
    series = {}
    for name in scope["instruments"]:
        a = load_asset(root, name, "time_1d", window_ms(decl), market, market_options(decl, market))
        if a is not None:
            keep = np.isin(a.month, months) & (a.dom > emb)
            series[name] = dict(zip(a.day[keep].tolist(), a.bh[keep].tolist()))
    if len(series) < 2:
        return float(len(series))
    n_max = max(len(v) for v in series.values())
    full = {k: v for k, v in series.items() if len(v) >= 0.95 * n_max}
    days = sorted(set.intersection(*(set(v) for v in full.values())))
    if len(full) < 2 or len(days) < 10:
        return float(len(full))
    x = np.array([[full[k][d] for d in days] for k in full])
    lam = np.linalg.eigvalsh(np.corrcoef(x))
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def data_notes(decl: dict, market: str, root: Path) -> dict:
    """Per instrument, on hourly bars: bars removed by the weekend rule and
    bars whose carry rate was missing (those accrue nothing)."""
    opts = market_options(decl, market)
    out = {}
    for name in decl["scope"][market]["instruments"]:
        raw = _frame(root, name, "time_1h", window_ms(decl), None)
        if raw is None:
            continue
        kept = raw.filter(pl.Series(~opens_at_weekend(raw["ts_open_ms"].to_numpy()))) if opts["drop_weekend_opens"] else raw
        note = {"hourly_bars": raw.height, "dropped_weekend_opens": raw.height - kept.height}
        col = opts["carry_column"]
        if col and col in kept.columns:
            note["carry_missing_bars"] = int(kept[col].is_null().sum()) + int(kept[col].fill_null(0.0).is_nan().sum())
        out[name] = note
    return out


def _workers_for(n_bars: int, n_assets: int, max_workers: int, budget_gb: float) -> int:
    per_proc_gb = max(0.25, n_bars * n_assets * 8 * 25 / 1e9)
    return max(1, min(max_workers, int(budget_gb / per_proc_gb)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--declaration", required=True)
    ap.add_argument("--market", required=True, choices=["crypto", "fx"])
    ap.add_argument("--mode", required=True, choices=["discovery", "reveal"])
    ap.add_argument("--freeze", help="freeze file; required for --mode reveal")
    ap.add_argument("--cadences", nargs="*", help="subset of the declared cadences")
    ap.add_argument("--root", help="data root; default is the declaration's")
    ap.add_argument("--out", default="runs/strategy")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--memory-gb", type=float, default=5.0)
    ap.add_argument("--cost-mult", type=float, default=1.0,
                    help="stress run: multiply every cost; outputs go to <mode>_cost<x>, never to the declared run")
    ap.add_argument("--rules", nargs="*", help="dry runs only: restrict to these rules (for plumbing checks)")
    ap.add_argument("--dry-run", action="store_true", help="allow an uncommitted declaration; outputs are stamped DRY")
    args = ap.parse_args(argv)

    root_dir = repo_root()
    decl_path = Path(args.declaration)
    decl, decl_sha = load_declaration(decl_path)
    dirty = _git("status", "--porcelain", "--", str(decl_path))
    if dirty and not args.dry_run:
        print(f"refusing to run: {decl_path} is not committed ({dirty}). Commit it first, or pass --dry-run.", file=sys.stderr)
        return 2
    freeze_sha = None
    if args.mode == "reveal":
        if not args.freeze or not Path(args.freeze).is_file():
            print("refusing to read the sealed months: --freeze <file> is required and must exist.", file=sys.stderr)
            return 2
        if _git("status", "--porcelain", "--", args.freeze) and not args.dry_run:
            print("refusing to read the sealed months: the freeze file is not committed.", file=sys.stderr)
            return 2
        freeze_sha = hashlib.sha256(Path(args.freeze).read_bytes()).hexdigest()

    scope = decl["scope"][args.market]
    data_root = Path(args.root) if args.root else root_dir / scope["data_root"]
    cadences = args.cadences or decl["scope"]["cadences"]
    settings = declared_settings(decl)
    if args.rules:
        if not args.dry_run:
            print("refusing: --rules is for --dry-run only; a real run scores every declared setting.", file=sys.stderr)
            return 2
        settings = [x for x in settings if x[0] in set(args.rules)]
    global COST_MULT
    COST_MULT = float(args.cost_mult)
    stress = "" if COST_MULT == 1.0 else f"_cost{COST_MULT:g}x"
    out_dir = root_dir / args.out / decl["id"] / args.market / (args.mode + stress + ("_DRY" if args.dry_run else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    # causality gate on real bars, before any return is computed
    opts = market_options(decl, args.market)
    gate_asset = load_asset(data_root, scope["instruments"][0], "time_1h", window_ms(decl), args.market, opts)
    if gate_asset is None:
        print(f"no time_1h gold for {scope['instruments'][0]} under {data_root}", file=sys.stderr)
        return 2
    bad = truncation_failures(gate_asset.bars, settings)
    if bad:
        print("causality gate FAILED, nothing was scored:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 3
    print(f"[gate] {len(settings)} settings pass the truncation check on {gate_asset.name} time_1h")

    tables = {"cells": [], "strategies": [], "months": [], "daily": []}
    t_start = time.time()
    for bt in cadences:
        probe = load_asset(data_root, scope["instruments"][0], bt, window_ms(decl), args.market, opts)
        n_bars = probe.n if probe else 0
        workers = _workers_for(n_bars, len(scope["instruments"]), args.workers, args.memory_gb)
        t0 = time.time()
        with Pool(workers, initializer=_init, initargs=(decl, args.market, args.mode, bt, str(data_root), COST_MULT)) as pool:
            for i, res in enumerate(pool.imap_unordered(_work, settings), 1):
                for k in tables:
                    tables[k].extend(res[k])
                if i % 20 == 0 or i == len(settings):
                    print(f"[{bt}] {i}/{len(settings)} settings, {time.time() - t0:.0f}s, {workers} workers", flush=True)
        for k, name in (("cells", "cells"), ("strategies", "strategies"), ("months", "months"), ("daily", "book_daily")):
            pl.DataFrame(tables[k], infer_schema_length=None).write_parquet(out_dir / f"{name}.parquet")

    meta = {
        "declaration": str(decl_path).replace("\\", "/"), "declaration_sha256": decl_sha, "id": decl["id"],
        "market": args.market, "mode": args.mode, "dry_run": bool(args.dry_run),
        "freeze": args.freeze, "freeze_sha256": freeze_sha,
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", "strategy", "pipeline", "config")),
        "data_root": str(data_root.relative_to(root_dir)).replace("\\", "/") if data_root.is_relative_to(root_dir) else str(data_root),
        "inputs_sha256": inputs_digest(data_root, cadences, scope["instruments"]),
        "effective_instruments": effective_instruments(decl, args.market, data_root),
        "market_options": opts,
        "cost_mult": COST_MULT,
        "data_notes": data_notes(decl, args.market, data_root),
        "cadences": cadences, "n_settings": len(settings),
        "n_strategies": len(settings) * len(cadences),
        "windows_scored": sorted(window_groups(decl, args.mode)),
        "gate": f"{len(settings)} settings passed truncation on {gate_asset.name} time_1h",
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - t_start, 1),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "polars": pl.__version__},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {meta['n_strategies']} strategies -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
