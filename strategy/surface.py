"""Evaluate strategy specs over declared periods of a multi-year history.

    python -m strategy.surface --declaration config/<file>.yaml

The census (strategy/census.py) scores one calendar year cut by month. This
runner scores any list of specs (strategy/spec.py) over named periods, each a
date range, on one continuous history, so a slow rule is warm when a period
starts. Accounting is the census accounting. Bars come from the venue kline
cache (strategy/feed.py) or from pipeline gold.

A declaration names: the source, the instruments, the periods, which periods
are sealed, and the specs, given as one of

    census: <census declaration>          every declared setting, bare
    grid:   {census: <file>, multipliers: [...]}   every length scaled
    list:   [<spec>, ...]                 explicit specs
    layers: {base: <file of spec ids or 'census'>, variants: {name: {...}}}
    vote:   {census: <file>, sets: {name: [families]}, thresholds: [[enter, exit], ...]}
    clock:  {census: <file>, pairs: {fast: [slow, ...]}, slow: [...], twin_hold: true}

The file must be committed before a run. A sealed period is scored only with
``--unseal <period>`` and a committed freeze file.

Two conventions to know. The shift test of a period slides the strategy's
position path inside that period only (from its first defined bar), never
across a period boundary. And a book compounds the equal-weight mean of its
coins' bar returns, which amounts to rebalancing to equal weight every bar;
that rebalancing is not charged.

Outputs under ``runs/surface/<id>/``: ``cells.parquet`` (spec x instrument x
period), ``strategies.parquet`` (the equal-weight book per spec x period),
``daily.parquet`` (book return per spec and day) and ``meta.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pipeline.paths import repo_root
from strategy import feed, nulls, rules
from strategy import spec as sp
from strategy.census import account, declared_settings, load_declaration, make_asset, side_target
from strategy.engine import load_cost_model

DAY_MS = 86_400_000
_BPS = 1e4
_LENGTH_SKIP = {"seed"}          # integer parameters that are not lengths


# --------------------------------------------------------------------------
# specs from a declaration
# --------------------------------------------------------------------------

def scale_params(params: dict, m: float) -> dict:
    """Every integer length multiplied by ``m`` (rounded, at least 2, and kept
    in the declared order so fast < slow stays true)."""
    out = {}
    for k, v in params.items():
        if isinstance(v, bool) or not isinstance(v, int) or k in _LENGTH_SKIP:
            out[k] = v
        else:
            out[k] = max(2, int(round(v * m)))
    return out


def vote_specs(v: dict, cadence: str) -> list[dict]:
    """The consensus specs of a ``vote`` block at one timeframe, each with the
    name of its set: every textbook setting of the set's families is a member."""
    cdecl, _ = load_declaration(repo_root() / v["census"])
    settings = [(name, params) for name, params, _ in declared_settings(cdecl)]
    out = []
    for set_name, fams in v["sets"].items():
        if isinstance(fams, dict):                           # a control set: one rule under several seeds
            members = [{"rule": fams["rule"], "params": {**fams["params"], "seed": int(seed)}} for seed in fams["seeds"]]
        else:
            members = [{"rule": n, "params": dict(p)} for n, p in settings if rules.RULES[n].family in fams]
        for enter, exit_ in v["thresholds"]:
            out.append({"set": set_name, "enter": float(enter), "exit": float(exit_), "members": len(members),
                        "spec": {"rule": sp.VOTE, "params": {"enter": float(enter), "exit": float(exit_)},
                                 "cadence": cadence, "members": members}})
    return out


def clock_specs(k: dict) -> list[dict]:
    """The specs of a ``clock`` block: the slow textbook cells, and for each
    (fast, slow) pair every setting with its lengths multiplied by the ratio
    of the bar widths, bare and (with ``twin_hold``) held at least one slow
    bar with a wait of one slow bar after an exit."""
    cdecl, _ = load_declaration(repo_root() / k["census"])
    skip = set(k.get("skip_rules") or [])
    settings = [(name, params) for name, params, _ in declared_settings(cdecl) if name not in skip]
    out = []
    for c in k.get("slow") or []:
        for n, p in settings:
            out.append({"form": "slow", "fast": c, "slow": c, "ratio": 1, "rule": n, "base_params": dict(p),
                        "spec": {"rule": n, "params": dict(p), "cadence": c}})
    for fast, slows in k["pairs"].items():
        for slow in slows:
            ratio = feed.WIDTH_MS[slow] // feed.WIDTH_MS[fast]
            for n, p in settings:
                sc = scale_params(p, float(ratio))
                row = {"fast": fast, "slow": slow, "ratio": int(ratio), "rule": n, "base_params": dict(p)}
                out.append({**row, "form": "bare", "spec": {"rule": n, "params": sc, "cadence": fast}})
                if k.get("twin_hold"):
                    out.append({**row, "form": "twin", "spec": {"rule": n, "params": sc, "cadence": fast,
                                                                "hold": {"min_hold": int(ratio), "cooldown": int(ratio)}}})
    return out


def layer_rows(decl: dict, lay: dict) -> list[dict]:
    """Every spec of a ``layers`` block with its place in the comparison: the
    bases, and per base and variant the variant itself, its placebo and its
    warm base. A variant gate marked ``keep: true`` stays real in the placebo
    and in the warm base, so the comparison isolates the other gates."""
    side = decl.get("side", "long_flat")
    cadences = decl["cadences"]
    if isinstance(lay["base"], dict):                        # every spec of another declaration
        bases = specs_of(load_declaration(repo_root() / lay["base"]["declaration"])[0])
    elif isinstance(lay["base"], str):                       # a census declaration: every setting at every cadence
        cdecl, _ = load_declaration(repo_root() / lay["base"])
        bases = [sp.bare(name, params, c, side) for name, params, _ in declared_settings(cdecl) for c in cadences]
    else:
        bases = [sp.from_dict(d, side) for d in lay["base"]]
    skip = set(lay.get("skip_rules") or [])
    bases = [b for b in bases if b.rule not in skip]
    bases += [sp.from_dict({**d, "cadence": c}, side) for d in lay.get("extra_bases") or [] for c in cadences]
    rows = [{"role": "base", "base": b.id, "rule": b.rule, "cadence": b.cadence, "variant": None, "gated": False, "spec": b} for b in bases]
    roll = float(lay.get("placebo_roll") or 0.0)
    within = [[feed.ms(a), feed.ms(b)] for a, b in decl["periods"].values()] if lay.get("placebo_within_periods") else None
    for b in bases:
        own = list(b.to_dict().get("gates") or [])           # a base may bring gates of its own
        for vname, v in lay["variants"].items():
            d = b.to_dict()
            for key in ("confirm", "hold", "exits", "entry"):
                if key in v:
                    d[key] = v[key]
            gates, keep = [], []
            for g in v.get("gates") or []:
                g = dict(g)
                keep.append(bool(g.pop("keep", False)))
                if g.get("cadence") == "htf":                # the declared higher timeframe of the base
                    g["cadence"] = lay["htf_map"][b.cadence]
                gates.append(g)
            if gates:
                d["gates"] = gates + own
            row = {"base": b.id, "rule": b.rule, "cadence": b.cadence, "variant": vname, "gated": bool(gates)}
            rows.append({**row, "role": "variant", "spec": sp.from_dict(d, side)})
            if gates and roll:                               # the same variant with its gate at the wrong times
                rolled = [g if k else {**g, "roll": roll, **({"roll_within": within} if within else {})} for g, k in zip(gates, keep)]
                rows.append({**row, "role": "placebo", "spec": sp.from_dict({**d, "gates": rolled + own}, side)})
            if gates and lay.get("warm_base"):               # the same variant with its gates held open: its fair base
                opened = [g if k else {**g, "open": True} for g, k in zip(gates, keep)]
                rows.append({**row, "role": "warm", "spec": sp.from_dict({**d, "gates": opened + own}, side)})
    return rows


def specs_of(decl: dict, blocks: set[str] | None = None) -> list[sp.Spec]:
    """The declared specs, in a fixed order, without duplicates. ``blocks``
    restricts a run to some of the declared spec blocks."""
    block = decl["specs"]
    if blocks:
        block = {k: v for k, v in block.items() if k in blocks}
    if "same_as" in block:                                   # exactly the specs of another declaration
        other, _ = load_declaration(repo_root() / block["same_as"])
        return specs_of(other)
    side = decl.get("side", "long_flat")
    cadences = decl["cadences"]
    out: list[sp.Spec] = []
    if "census" in block:
        cdecl, _ = load_declaration(repo_root() / block["census"])
        for name, params, _ in declared_settings(cdecl):
            out += [sp.bare(name, params, c, side) for c in cadences]
    if "grid" in block:
        cdecl, _ = load_declaration(repo_root() / block["grid"]["census"])
        for name, params, _ in declared_settings(cdecl):
            for m in block["grid"]["multipliers"]:
                out += [sp.bare(name, scale_params(params, float(m)), c, side) for c in cadences]
    for d in block.get("list") or []:
        out.append(sp.from_dict(d, side))
    if "xs_rank" in block:                                   # one lookback per clock horizon at every timeframe
        x = block["xs_rank"]
        for c in cadences:
            for h in x["horizons_hours"]:
                n = int(round(h * 3_600_000 / feed.WIDTH_MS[c]))
                for k in x["k"]:
                    for pos in x["positive"]:
                        out.append(sp.from_dict({"rule": sp.XS_RANK, "params": {"n": n, "k": int(k), "positive": bool(pos)},
                                                 "cadence": c, "universe": list(decl["instruments"])}, side))
    if "vote" in block:                                      # the consensus of whole rule families, per timeframe
        for c in cadences:
            for d in vote_specs(block["vote"], c):
                out.append(sp.from_dict(d["spec"], side))
    if "clock" in block:                                     # a slow clock's lookback read on a faster clock
        for d in clock_specs(block["clock"]):
            out.append(sp.from_dict(d["spec"], side))
    if "layers" in block:
        rows = layer_rows(decl, block["layers"])
        out += [r["spec"] for r in rows if r["role"] == "base" and r["spec"].rule == sp.HOLD]    # buy and hold, the base of its gated forms
        if block["layers"].get("include_bases"):
            out += [r["spec"] for r in rows if r["role"] == "base" and r["spec"].rule != sp.HOLD]
        out += [r["spec"] for r in rows if r["role"] != "base"]
    seen, uniq = set(), []
    for s in out:
        if s.id not in seen:
            seen.add(s.id)
            uniq.append(s)
    return uniq


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

class Universe:
    """Bars of every (instrument, timeframe) a run reads, loaded on demand."""

    def __init__(self, source: str, root: Path | None, start_ms: int, end_ms: int):
        self.source, self.root, self.start_ms, self.end_ms = source, root, start_ms, end_ms
        self._bars: dict[tuple[str, str], feed.Bars | None] = {}

    def get(self, instrument: str, cadence: str) -> feed.Bars | None:
        key = (instrument, cadence)
        if key not in self._bars:
            if self.source == "klines":
                self._bars[key] = feed.klines(instrument, cadence, self.start_ms, self.end_ms)
            else:
                self._bars[key] = feed.gold(self.root, instrument, cadence, self.start_ms, self.end_ms)
        return self._bars[key]


def period_masks(ts_ms: np.ndarray, periods: dict[str, tuple[int, int]], embargo_days: int) -> dict[str, np.ndarray]:
    """Scored bars of each period: stamped inside it, and not in the first
    ``embargo_days`` days of a calendar month when an embargo is declared."""
    out = {}
    day = (ts_ms - 1) // DAY_MS
    d = day.astype("datetime64[D]")
    dom = (d - d.astype("datetime64[M]").astype("datetime64[D]")).astype(np.int64) + 1
    for name, (a, b) in periods.items():
        out[name] = (ts_ms > a) & (ts_ms <= b) & (dom > embargo_days)
    return out


def trade_stats(net: np.ndarray, held: np.ndarray, mask: np.ndarray) -> tuple[int, int, float, float]:
    """Round trips that START in the scored bars: count, winners, and the sum
    and the sum of squares of their net returns. A trip runs from its entry
    bar to the bar that pays its exit cost; one still open at the end is left
    out."""
    prev = np.r_[0.0, held[:-1]]
    entries = np.flatnonzero((held != 0) & (prev == 0))
    exits = np.flatnonzero((held == 0) & (prev != 0))
    if entries.size == 0 or exits.size == 0:
        return 0, 0, 0.0, 0.0
    exits = exits[exits > entries[0]]
    k = min(entries.size, exits.size)
    entries, exits = entries[:k], exits[:k]
    cs = np.concatenate([[0.0], np.cumsum(np.log1p(np.maximum(net, -0.999999)))])
    r = np.expm1(cs[exits + 1] - cs[entries])
    keep = mask[entries]
    r = r[keep]
    return int(r.size), int((r > 0).sum()), float(r.sum()), float((r * r).sum())


def _max_dd(r: np.ndarray) -> float:
    if r.size == 0:
        return 0.0
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))


# --------------------------------------------------------------------------
# one spec
# --------------------------------------------------------------------------

def run_spec(uni: Universe, decl: dict, periods: dict[str, tuple[int, int]], spec: sp.Spec, rate: float, with_null: bool) -> dict:
    """Score one spec on every instrument and every period."""
    out = {"cells": [], "strategies": [], "daily": []}
    emb = int(decl.get("embargo_days", 0))
    min_cov = float(decl["eligibility"]["min_scored_bars_frac"])
    min_inst = int(decl["eligibility"]["min_instruments"])
    names = list(periods)
    per = []
    for inst in decl["instruments"]:
        if not sp.usable(spec, inst, uni.get):
            continue
        bars = uni.get(inst, spec.cadence)
        state, valid = sp.evaluate(spec, inst, uni.get)
        a = make_asset(inst, bars, np.full(bars["close"].size, rate))
        net, held, cost = account(side_target(state, spec.side), a.gap, a.intra, a.rate)
        per.append({"a": a, "net": net, "held": held, "cost": cost, "valid": valid,
                    "masks": period_masks(bars["ts_ms"], periods, emb)})
    if not per:
        return out
    grid = np.unique(np.concatenate([x["a"].bars["ts_ms"] for x in per]))
    g_masks = period_masks(grid, periods, emb)
    g_day = (grid - 1) // DAY_MS
    for p in names:
        n_grid = int(g_masks[p].sum())
        if n_grid == 0:
            continue
        book = np.zeros(grid.size)
        book_bh = np.zeros(grid.size)
        pooled, agg = [], {"trips": 0, "wins": 0, "sum": 0.0, "sq": 0.0, "pos": 0, "tim": [], "cost": [], "n": 0}
        for x in per:
            a, w = x["a"], x["masks"][p]
            cover = float((x["valid"] & w).sum()) / n_grid
            elig = cover >= min_cov
            r = x["net"][w]
            trips, wins, s_net, s_sq = trade_stats(x["net"], x["held"], w)
            pval = float("nan")
            S = None
            if with_null and elig and x["valid"].any():
                # the position path slides inside this period only, from its first defined bar
                ts = a.bars["ts_ms"]
                lo = max(int(np.argmax(x["valid"])), int(np.searchsorted(ts, periods[p][0], side="right")))
                hi = int(np.searchsorted(ts, periods[p][1], side="right"))
                seg = nulls.fast_len(hi - lo) if hi - lo >= 64 else 0
                if seg:
                    s0 = hi - seg
                    y, k = nulls.window_terms(a.intra[s0:hi], a.gap[s0:hi], a.rate[s0:hi], w[s0:hi])
                    S = nulls.shift_sums(x["held"][s0:hi], y, k)
                    pval = nulls.p_value(S)[0]
            wealth = float(np.prod(1.0 + r)) if r.size else 1.0
            out["cells"].append({
                "spec": spec.id, "rule": spec.rule, "setting": spec.label, "family": spec.family, "cadence": spec.cadence,
                "instrument": a.name, "period": p, "eligible": elig, "coverage": cover, "wealth": wealth,
                "sum_ret": float(r.sum()), "max_dd": _max_dd(r), "bh_wealth": float(np.prod(1.0 + a.bh[w])),
                "trips": trips, "wins": wins, "trip_sum": s_net, "trip_sq": s_sq,
                "time_in_market": float((x["held"][w] != 0).mean()) if w.any() else 0.0,
                "cost_sum": float(x["cost"][w].sum()), "p_shift": pval,
            })
            if elig:
                idx = np.searchsorted(grid, a.bars["ts_ms"])
                book[idx] += x["net"]
                book_bh[idx] += a.bh
                agg["n"] += 1
                agg["trips"] += trips; agg["wins"] += wins; agg["sum"] += s_net; agg["sq"] += s_sq
                agg["pos"] += int(wealth > 1.0)
                agg["tim"].append(out["cells"][-1]["time_in_market"]); agg["cost"].append(out["cells"][-1]["cost_sum"])
                if S is not None:
                    pooled.append(S)
        n = agg["n"]
        if n:
            book /= n
            book_bh /= n
        w = g_masks[p]
        p_pooled = nulls.p_value(nulls.pooled(pooled))[0] if pooled else float("nan")
        months = (g_day[w].astype("datetime64[D]").astype("datetime64[M]").astype(np.int64))
        lr = np.log1p(np.maximum(book[w], -0.999999))
        m_start = np.flatnonzero(np.r_[True, months[1:] != months[:-1]]) if months.size else np.array([], dtype=int)
        m_sums = np.add.reduceat(lr, m_start) if m_start.size else np.array([])
        out["strategies"].append({
            "spec": spec.id, "rule": spec.rule, "setting": spec.label, "family": spec.family, "cadence": spec.cadence,
            "layered": spec.layered, "period": p, "eligible": n >= min_inst, "n_eligible": n,
            "book_wealth": float(np.prod(1.0 + book[w])), "book_max_dd": _max_dd(book[w]),
            "bh_book_wealth": float(np.prod(1.0 + book_bh[w])), "p_pooled": p_pooled,
            "breadth": agg["pos"] / n if n else float("nan"),
            "months_positive": int((m_sums > 0).sum()), "months_total": int(m_sums.size),
            "trips": agg["trips"], "wins": agg["wins"], "trip_sum": agg["sum"], "trip_sq": agg["sq"],
            "time_in_market": float(np.mean(agg["tim"])) if agg["tim"] else float("nan"),
            "cost_sum": float(np.mean(agg["cost"])) if agg["cost"] else float("nan"),
        })
        if w.any():
            days = g_day[w]
            d_start = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
            for dnum, s in zip(days[d_start], np.add.reduceat(lr, d_start)):
                out["daily"].append({"spec": spec.id, "day": int(dnum), "ret": float(np.expm1(s))})
    return out


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

_W: dict = {}


def _init(decl: dict, periods: dict, rate: float, with_null: bool, source: str, root: str | None, a: int, b: int) -> None:
    _W.update(decl=decl, periods=periods, rate=rate, with_null=with_null,
              uni=Universe(source, Path(root) if root else None, a, b))


def _work(spec_dict: dict) -> dict:
    return run_spec(_W["uni"], _W["decl"], _W["periods"], sp.from_dict(spec_dict), _W["rate"], _W["with_null"])


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--declaration", required=True)
    ap.add_argument("--unseal", nargs="*", default=[], help="sealed periods to score; needs --freeze")
    ap.add_argument("--freeze", help="committed freeze file; required with --unseal")
    ap.add_argument("--out", default="runs/surface")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cost-mult", type=float, default=1.0, help="stress run: multiply every cost; outputs go to <id>_cost<x>")
    ap.add_argument("--blocks", nargs="*", help="run only these declared spec blocks (for example: grid)")
    ap.add_argument("--dry-run", action="store_true", help="allow an uncommitted declaration; outputs are stamped DRY")
    args = ap.parse_args(argv)

    decl_path = Path(args.declaration)
    decl, decl_sha = load_declaration(decl_path)
    if _git("status", "--porcelain", "--", str(decl_path)) and not args.dry_run:
        print(f"refusing to run: {decl_path} is not committed. Commit it first, or pass --dry-run.", file=sys.stderr)
        return 2
    sealed = set(decl.get("sealed_periods") or [])
    unseal = set(args.unseal)
    if unseal - sealed:
        print(f"--unseal names periods that are not sealed: {sorted(unseal - sealed)}", file=sys.stderr)
        return 2
    if unseal:
        if not args.freeze or not Path(args.freeze).is_file() or _git("status", "--porcelain", "--", args.freeze):
            print("refusing to read a sealed period: --freeze <file> is required and must be committed.", file=sys.stderr)
            return 2
    periods = {k: (feed.ms(v[0]), feed.ms(v[1])) for k, v in decl["periods"].items() if k not in sealed or k in unseal}
    if not periods:
        print("nothing to score: every period is sealed", file=sys.stderr)
        return 2
    start_ms = feed.ms(decl["history_start"])
    end_ms = max(b for _, b in periods.values())           # bars after the last scored period are never loaded
    costs = load_cost_model("crypto")
    rate = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / _BPS * float(args.cost_mult)
    specs = specs_of(decl, set(args.blocks) if args.blocks else None)
    source = decl.get("source", "klines")
    root = str(repo_root() / decl["data_root"]) if source == "gold" else None
    stress = "" if args.cost_mult == 1.0 else f"_cost{args.cost_mult:g}x"
    label = decl["id"] + stress + ("_unsealed_" + "_".join(sorted(unseal)) if unseal else "") + ("_DRY" if args.dry_run else "")
    out_dir = repo_root() / args.out / label
    out_dir.mkdir(parents=True, exist_ok=True)
    with_null = decl.get("null", "all") == "all"
    print(f"[surface] {decl['id']}: {len(specs)} specs, periods {sorted(periods)}, source {source}, null {'on' if with_null else 'off'}", flush=True)

    tables = {"cells": [], "strategies": [], "daily": []}
    t0 = time.time()
    by_cad: dict[str, list[sp.Spec]] = {}
    for s in specs:
        by_cad.setdefault(s.cadence, []).append(s)
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    for cad in sorted(by_cad, key=lambda c: -feed.WIDTH_MS[c]):
        group = by_cad[cad]
        t1 = time.time()
        with Pool(min(args.workers, max(1, len(group))), initializer=_init,
                  initargs=(decl, periods, rate, with_null, source, root, start_ms, end_ms)) as pool:
            for i, res in enumerate(pool.imap_unordered(_work, [s.to_dict() for s in group], chunksize=4), 1):
                for k in tables:
                    tables[k].extend(res[k])
                if i % 200 == 0 or i == len(group):
                    print(f"[{cad}] {i}/{len(group)} specs, {time.time() - t1:.0f}s", flush=True)
    for k in tables:
        pl.DataFrame(tables[k], infer_schema_length=None).write_parquet(out_dir / f"{k}.parquet")
    meta = {
        "declaration": str(decl_path).replace("\\", "/"), "declaration_sha256": decl_sha, "id": decl["id"],
        "source": source, "periods": {k: decl["periods"][k] for k in periods}, "unsealed": sorted(unseal),
        "freeze": args.freeze, "freeze_sha256": hashlib.sha256(Path(args.freeze).read_bytes()).hexdigest() if args.freeze else None,
        "n_specs": len(specs), "blocks": args.blocks, "cost_per_side": rate, "cost_mult": args.cost_mult, "null": with_null,
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", "strategy", "config")),
        "dry_run": bool(args.dry_run), "seconds": round(time.time() - t0, 1),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(specs)} specs -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
