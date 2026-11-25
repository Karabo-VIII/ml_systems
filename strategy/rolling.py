"""The rolling point-in-time selector: at each day t, rank the strategies on
what they did over the last fortnight, trade the picks for the next week, and
roll forward a day.

    python -m strategy.rolling --declaration config/static_rolling_v1.yaml

This is the trader's question in its plainest form: does what worked lately
keep working? Every pick at t reads only bars closed before t.

Window accounting (lookback and forward alike) is the paper engine's: the
trader starts the window flat, the first decision is taken at the close of
the window's first bar and filled at the next open, and whatever is held at
the end of the window is sold with the exit cost. Indicators are NOT reset:
each rule is computed on the continuous history, so a slow rule is warm at t.
Only the trader's position restarts.

A strategy is scored as the equal-weight book of its eligible coins. The
selections, the benchmarks and the statistics are fixed by the declaration,
which must be committed before a run.

Two things to know when reading a result. The forward week starts one bar
late: the trader is flat on the first bar after t and decides at its close,
although the bar that closed at t was already known (at 4h that is 4 of 168
hours, the same for every selection). And the seven-sleeve curve is booked
once a week per sleeve, so its drawdown does not include moves inside a week.

Outputs under ``runs/rolling/<id>/``: ``matrices.npz`` (lookback and forward
results per strategy and date), ``cohorts.parquet`` (every selection and
benchmark per date and cost), ``summary.parquet`` and ``meta.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.paths import repo_root
from strategy import feed
from strategy import spec as sp
from strategy.census import account, accounting_arrays, declared_settings, load_declaration, side_target
from strategy.engine import load_cost_model
from strategy.surface import Universe

DAY_MS = 86_400_000
_BPS = 1e4


# --------------------------------------------------------------------------
# one strategy on one coin, every decision date at once
# --------------------------------------------------------------------------

def window_logret(ts: np.ndarray, intra: np.ndarray, held: np.ndarray, net: np.ndarray, rate: float,
                  a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
    """Log result of trading windows ``(a, b]`` from flat, sold at the end.

    ``held`` and ``net`` are the continuous run. In a window whose bars are
    i0..i1-1 the trader is flat on bar i0, holds ``held[i0+1]`` from the open
    of bar i0+1 (paying the entry cost if that is a position), follows the
    continuous run after that, and pays the exit cost on what is held on the
    last bar. NaN for a window with fewer than two bars.
    """
    n = ts.size
    i0 = np.searchsorted(ts, a_ms, side="right")
    i1 = np.searchsorted(ts, b_ms, side="right")
    ok = (i1 - i0) >= 2
    j = np.minimum(i0 + 1, n - 1)
    cs = np.concatenate([[0.0], np.cumsum(np.log1p(np.maximum(net, -0.999999)))])
    first = np.log1p(held[j] * (intra[j] - rate))
    mid = cs[np.maximum(i1, j + 1)] - cs[j + 1]
    last = np.log1p(-held[np.clip(i1 - 1, 0, n - 1)] * rate)
    return np.where(ok, first + mid + last, np.nan)


def sleeve_windows(bars: feed.Bars, state: np.ndarray, valid: np.ndarray, rates: list[float], t_ms: np.ndarray,
                   look_ms: int, fwd_ms: int, long_ms: int = 0) -> dict:
    """Lookback and forward results of one strategy on one coin at every
    decision time, for each cost level, with the facts a selection may read
    at t (eligibility, kicked-off) and may only describe (forward trades)."""
    ts = bars["ts_ms"]
    gap, intra = accounting_arrays(bars["open"], bars["close"])
    target = side_target(state, "long_flat")
    out: dict = {"lb": [], "fw": [], "ll": []}
    held = None
    for r in rates:
        net, held, _ = account(target, gap, intra, np.full(ts.size, r))
        out["lb"].append(window_logret(ts, intra, held, net, r, t_ms - look_ms, t_ms))
        out["fw"].append(window_logret(ts, intra, held, net, r, t_ms, t_ms + fwd_ms))
        out["ll"].append(window_logret(ts, intra, held, net, r, t_ms - (long_ms or look_ms), t_ms))
        if r == rates[len(rates) // 2]:
            cs_mid = np.concatenate([[0.0], np.cumsum(np.log1p(np.maximum(net, -0.999999)))])
    n = ts.size
    i_look = np.searchsorted(ts, t_ms - look_ms, side="right")
    i0 = np.searchsorted(ts, t_ms, side="right")                 # first bar that closes after t
    i1 = np.searchsorted(ts, t_ms + fwd_ms, side="right")
    cv = np.concatenate([[0], np.cumsum(valid)])
    seen = np.maximum(i0 - i_look, 1)
    last = np.clip(i0 - 1, 0, n - 1)
    out["elig"] = (i0 > 0) & valid[last] & ((cv[i0] - cv[i_look]) / seen >= 0.5) & ((i0 - i_look) >= 2)
    # kicked off: in a trade at t that was opened inside the lookback and is in profit after its entry cost
    start = sp.run_starts(held > 0)
    nxt = np.clip(i0, 0, n - 1)
    in_trade = (held[last] > 0) & (held[nxt] > 0) & (i0 < n)
    e = start[last]
    out["kicked"] = in_trade & (e >= i_look) & ((cs_mid[i0] - cs_mid[e]) > 0)
    entries = np.concatenate([[0], np.cumsum((held > 0) & (np.r_[0.0, held[:-1]] == 0))])
    j = np.minimum(i0 + 1, n - 1)
    out["trades_fw"] = np.where((i1 - i0) >= 2, (held[j] > 0).astype(float) + entries[np.maximum(i1, j + 1)] - entries[j + 1], np.nan)
    return out


def book_windows(uni: Universe, spec: sp.Spec, instruments: list[str], rates: list[float], t_ms: np.ndarray,
                 look_ms: int, fwd_ms: int, min_instruments: int, long_ms: int = 0) -> dict | None:
    """The strategy as an equal-weight book of its eligible coins, per date."""
    per = []
    for inst in instruments:
        if not sp.usable(spec, inst, uni.get):
            continue
        bars = uni.get(inst, spec.cadence)
        state, valid = sp.evaluate(spec, inst, uni.get)
        per.append(sleeve_windows(bars, state, valid, rates, t_ms, look_ms, fwd_ms, long_ms))
    if not per:
        return None
    elig = np.array([x["elig"] for x in per])                                # coins x dates
    n_elig = elig.sum(axis=0)
    ok = n_elig >= min_instruments
    res = {"elig": ok, "n_elig": n_elig.astype(np.int16)}
    with np.errstate(invalid="ignore", divide="ignore"):
        for key in ("lb", "fw", "ll"):
            mats = []
            for c in range(len(rates)):
                r = np.expm1(np.array([x[key][c] for x in per]))             # simple result per coin
                use = elig & np.isfinite(r)
                m = np.where(use, r, 0.0).sum(axis=0) / np.maximum(use.sum(axis=0), 1)
                mats.append(np.where(ok & (use.sum(axis=0) >= min_instruments), m, np.nan))
            res[key] = np.array(mats)
        res["kicked"] = np.where(ok, (np.array([x["kicked"] for x in per]) & elig).sum(axis=0) / np.maximum(n_elig, 1), np.nan)
        tr = np.array([x["trades_fw"] for x in per])
        res["trades_fw"] = np.where(ok, np.nansum(np.where(elig, tr, np.nan), axis=0) / np.maximum(n_elig, 1), np.nan)
    return res


# --------------------------------------------------------------------------
# selections and benchmarks, from the matrices
# --------------------------------------------------------------------------

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 5:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def top_k(score: np.ndarray, ok: np.ndarray, k: int, rng) -> tuple[np.ndarray, bool]:
    """Indices of the k best eligible scores (fewer if fewer are eligible),
    and whether the k-th place was tied. Ties are broken at random: a
    strategy that sat in cash all fortnight scores exactly zero, and in a
    falling fortnight many do, so an index order would always favour the
    first-listed timeframe and rule."""
    idx = np.flatnonzero(ok & np.isfinite(score))
    if idx.size == 0:
        return idx, False
    order = idx[np.lexsort((rng.random(idx.size), -score[idx]))]
    tied = bool(order.size > k and score[order[k - 1]] == score[order[k]])
    return order[:k], tied


def pick(variant: dict, lb: np.ndarray, ll: np.ndarray, ok: np.ndarray, kicked: np.ndarray, cad_ids: np.ndarray, rng) -> tuple[np.ndarray, bool]:
    """The strategies a selection variant holds at one date, and whether its
    last place was tied. Reads the lookback only."""
    kind = variant["kind"]
    scope = ok if variant.get("cadence") is None else ok & (cad_ids == variant["cadence"])
    if kind == "top":
        return top_k(lb, scope, int(variant["k"]), rng)
    if kind == "top_long":
        return top_k(ll, scope, int(variant["k"]), rng)
    if kind == "top_per_tf":
        got = [top_k(lb, ok & (cad_ids == c), int(variant["k"]), rng) for c in np.unique(cad_ids)]
        return np.concatenate([g[0] for g in got]), any(g[1] for g in got)
    if kind == "positive":
        return np.flatnonzero(scope & (lb > 0)), False
    if kind == "kicked":
        return np.flatnonzero(scope & (kicked >= 0.5)), False
    raise ValueError(kind)


def matched_draws(sel: np.ndarray, ok: np.ndarray, groups: np.ndarray, fw: np.ndarray, n_draws: int, rng) -> np.ndarray:
    """Forward result of ``n_draws`` random sets with the same number of
    picks in every group (a timeframe, or a timeframe and family) as ``sel``."""
    total = np.zeros(n_draws)
    count = 0
    for g in np.unique(groups[sel]):
        need = int((groups[sel] == g).sum())
        pool = np.flatnonzero(ok & (groups == g))
        if pool.size == 0:
            continue
        need = min(need, pool.size)
        order = np.argsort(rng.random((n_draws, pool.size)), axis=1)[:, :need]
        total += fw[pool][order].sum(axis=1)
        count += need
    return total / count if count else np.full(n_draws, np.nan)


def block_bootstrap_mean(x: np.ndarray, block: int, n_boot: int, rng) -> tuple[float, float, float]:
    """Mean of ``x`` with a 90% interval from a moving-block bootstrap, and
    the share of resampled means at or below zero."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2 * block:
        return float(np.mean(x)) if n else float("nan"), float("nan"), float("nan")
    starts = rng.integers(0, n - block + 1, size=(n_boot, math.ceil(n / block)))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, 0.05)), float((means <= 0).mean())


def sign_test(d: np.ndarray) -> tuple[int, int, float]:
    """Wins, trials and the one-sided binomial p of that many wins or more."""
    d = d[np.isfinite(d) & (d != 0)]
    n, w = int(d.size), int((d > 0).sum())
    p = sum(math.comb(n, k) for k in range(w, n + 1)) / 2.0 ** n if n else float("nan")
    return w, n, float(p)


def _nanmean(col: pl.Series) -> float:
    x = col.to_numpy().astype(float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def sleeve_curve(ret: np.ndarray, hold: int) -> tuple[float, float]:
    """Wealth and worst drawdown of ``hold`` overlapping sleeves of equal
    capital, each rolling a non-overlapping chain of windows, not netted."""
    D = ret.size
    wealth = np.ones((hold, D + 1))
    for p in range(hold):
        w = 1.0
        for d in range(D):
            if d % hold == p and np.isfinite(ret[d]):
                w *= 1.0 + ret[d]
            wealth[p, d + 1] = w
    total = wealth.mean(axis=0)
    return float(total[-1]), float(np.min(total / np.maximum.accumulate(total) - 1.0))


def analyse(decl: dict, M: dict, seed: int = 20261126) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Every selection and benchmark per date and cost, their summary, and
    the lookback-forward rank correlations."""
    rng = np.random.default_rng(seed)
    cads, fams, ids = M["cadence"], M["family"], M["ids"]
    cad_list = list(dict.fromkeys(cads.tolist()))
    cad_ids = np.array([cad_list.index(c) for c in cads])
    fam_list = sorted(set(fams.tolist()))
    tf_fam = cad_ids * 100 + np.array([fam_list.index(f) for f in fams])
    variants = []
    for v in decl["selections"]:
        v = dict(v)
        if v.get("cadence") == "each":
            for c in cad_list:
                variants.append({**v, "cadence": cad_list.index(c), "name": f"{v['name']}@{c.replace('time_', '')}"})
        else:
            variants.append({**v, "cadence": None})
    hold = int(decl["forward_days"])
    n_draws = int(decl["benchmarks"]["random_draws"])
    D = M["t_ms"].size
    rows, corr_rows = [], []
    static: dict = {}
    for ci, cm in enumerate(decl["cost_multipliers"]):
        lb, fw, ll, ok, kicked = M["lb"][:, ci, :], M["fw"][:, ci, :], M["ll"][:, ci, :], M["elig"], M["kicked"]
        for d in range(D):
            okd = ok[:, d] & np.isfinite(lb[:, d])                      # what may be picked: nothing here reads the forward week
            if okd.sum() < 20:
                continue
            seen = np.isfinite(fw[:, d])
            fwd = np.where(seen, fw[:, d], 0.0)                         # a pick with no forward week sits in cash
            all_ret = float(fwd[okd].mean())
            bh = float(M["bh_fw"][ci, d])
            if cm == 1:
                both = okd & seen
                corr_rows.append({"date": d, "scope": "all", "rho": spearman(lb[both, d], fw[both, d]), "n": int(both.sum())})
                for c in range(len(cad_list)):
                    m = both & (cad_ids == c)
                    corr_rows.append({"date": d, "scope": cad_list[c], "rho": spearman(lb[m, d], fw[m, d]), "n": int(m.sum())})
                for f in fam_list:
                    m = both & (fams == f)
                    corr_rows.append({"date": d, "scope": "family:" + f, "rho": spearman(lb[m, d], fw[m, d]), "n": int(m.sum())})
            for v in variants:
                sel, tied = pick(v, lb[:, d], ll[:, d], okd, kicked[:, d], cad_ids, rng)
                key = (ci, v["name"])
                if key not in static and sel.size:
                    static[key] = sel                                   # the first date's picks, held as a fixed list
                row = {"cost_mult": float(cm), "variant": v["name"], "date": d, "t_ms": int(M["t_ms"][d]), "n_sel": int(sel.size),
                       "all": all_ret, "buy_hold": bh, "sel": float("nan"), "static": float("nan"), "long": float("nan"),
                       "rand_tf": float("nan"), "rand_tf_fam": float("nan"), "pct_tf": float("nan"), "pct_tf_fam": float("nan"),
                       "trades": float("nan"), "share_fast": float("nan"), "tied": tied, "unseen_picks": 0}
                if sel.size:
                    r = float(fwd[sel].mean())
                    row["sel"] = r
                    row["unseen_picks"] = int((~seen[sel]).sum())
                    row["trades"] = float(np.nanmean(M["trades_fw"][sel, d])) if seen[sel].any() else float("nan")
                    row["share_fast"] = float((cad_ids[sel] <= 1).mean())      # picks at the two fastest timeframes
                    st = static[key]
                    st = st[okd[st]]
                    row["static"] = float(fwd[st].mean()) if st.size else float("nan")
                    if v["kind"] in ("top", "top_per_tf"):                     # the same number of picks, ranked on the long window
                        scope = okd if v.get("cadence") is None else okd & (cad_ids == v["cadence"])
                        lg, _ = top_k(ll[:, d], scope, int(sel.size), rng)
                        row["long"] = float(fwd[lg].mean()) if lg.size else float("nan")
                    if cm == 1:
                        for name, groups in (("tf", cad_ids), ("tf_fam", tf_fam)):
                            draws = matched_draws(sel, okd, groups, fwd, n_draws, rng)
                            row["rand_" + name] = float(np.nanmean(draws))
                            row["pct_" + name] = float((draws < r).mean() + 0.5 * (draws == r).mean())
                rows.append(row)
    cohorts = pl.DataFrame(rows, infer_schema_length=None)
    corr = pl.DataFrame(corr_rows, infer_schema_length=None)
    out = []
    block, n_boot = int(decl["statistics"]["block_weeks"]), int(decl["statistics"]["bootstrap_resamples"])
    for (cm, name), g in cohorts.group_by(["cost_mult", "variant"], maintain_order=True):
        g = g.sort("date")
        sel = g["sel"].to_numpy()
        full = np.full(D, np.nan)
        full[g["date"].to_numpy()] = sel
        wealth, dd = sleeve_curve(full, hold)
        phase0 = g.filter(pl.col("date") % hold == 0)
        s0 = phase0["sel"].to_numpy()
        rec = {"cost_mult": cm, "variant": name, "dates": g.height, "weeks": int(np.isfinite(s0).sum()),
               "mean_picks": float(g["n_sel"].mean()), "mean_week": float(np.nanmean(s0)),
               "weeks_up": float(np.nanmean(s0 > 0)), "sleeve_wealth": wealth, "sleeve_max_dd": dd,
               "mean_trades": _nanmean(g["trades"]), "share_fast": _nanmean(g["share_fast"]),
               "pct_tf": _nanmean(g["pct_tf"]), "pct_tf_fam": _nanmean(g["pct_tf_fam"]),
               "dates_tied": int(g["tied"].sum()), "unseen_picks": int(g["unseen_picks"].sum()),
               "phase_vs_all": [float(np.nanmean((x["sel"] - x["all"]).to_numpy())) for x in
                                (g.filter(pl.col("date") % hold == ph) for ph in range(hold))]}
        for b in ("all", "buy_hold", "static", "long", "rand_tf", "rand_tf_fam"):
            dif = s0 - phase0[b].to_numpy()
            mean, lo, p_le0 = block_bootstrap_mean(dif, block, n_boot, rng)
            w, n, p = sign_test(dif)
            rec.update({f"vs_{b}_mean": mean, f"vs_{b}_lo90": lo, f"vs_{b}_boot_p": p_le0,
                        f"vs_{b}_wins": w, f"vs_{b}_n": n, f"vs_{b}_sign_p": p})
            fullb = np.full(D, np.nan)
            fullb[g["date"].to_numpy()] = g[b].to_numpy()
            rec[f"{b}_sleeve_wealth"] = sleeve_curve(fullb, hold)[0]
        out.append(rec)
    return cohorts, pl.DataFrame(out, infer_schema_length=None), corr


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

_W: dict = {}


def _init(decl: dict, rates: list[float], t_ms: np.ndarray, start_ms: int, end_ms: int) -> None:
    _W.update(decl=decl, rates=rates, t_ms=t_ms, uni=Universe(decl.get("source", "klines"), None, start_ms, end_ms))


def _work(spec_dict: dict):
    decl = _W["decl"]
    spec = sp.from_dict(spec_dict)
    res = book_windows(_W["uni"], spec, decl["instruments"], _W["rates"], _W["t_ms"], int(decl["lookback_days"]) * DAY_MS,
                       int(decl["forward_days"]) * DAY_MS, int(decl["eligibility"]["min_instruments"]),
                       int(decl["long_lookback_days"]) * DAY_MS)
    return spec.id, spec.cadence, spec.family, res


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True).stdout.strip()


def universe_specs(decl: dict) -> list[sp.Spec]:
    cdecl, _ = load_declaration(repo_root() / decl["universe"]["census"])
    return [sp.bare(name, params, c) for c in decl["cadences"] for name, params, _ in declared_settings(cdecl)]


def build_matrices(decl: dict, workers: int) -> dict:
    costs = load_cost_model("crypto")
    base = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / _BPS
    rates = [base * float(m) for m in decl["cost_multipliers"]]
    first, last = feed.ms(decl["first_decision"]), feed.ms(decl["last_decision"])
    t_ms = np.arange(first, last + 1, DAY_MS, dtype=np.int64)
    fwd_ms = int(decl["forward_days"]) * DAY_MS
    start_ms, end_ms = feed.ms(decl["history_start"]), int(t_ms[-1]) + fwd_ms     # no bar after the last forward window
    sealed_from = feed.ms(decl["sealed_from"])
    if end_ms > sealed_from:
        raise ValueError("the last forward window runs into the sealed period")
    specs = universe_specs(decl)
    by_cad: dict[str, list[sp.Spec]] = {}
    for s in specs:
        by_cad.setdefault(s.cadence, []).append(s)
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    got: dict[str, tuple] = {}
    for cad in sorted(by_cad, key=lambda c: -feed.WIDTH_MS[c]):
        t0 = time.time()
        with Pool(min(workers, len(by_cad[cad])), initializer=_init, initargs=(decl, rates, t_ms, start_ms, end_ms)) as pool:
            for sid, c, fam, res in pool.imap_unordered(_work, [s.to_dict() for s in by_cad[cad]], chunksize=2):
                if res is not None:
                    got[sid] = (c, fam, res)
        print(f"[{cad}] {len(by_cad[cad])} strategies, {time.time() - t0:.0f}s", flush=True)
    ids = [s.id for s in specs if s.id in got]
    # buy and hold: the same window accounting on an always-long position, on hourly bars
    uni = Universe(decl.get("source", "klines"), None, start_ms, end_ms)
    bh = book_windows(uni, sp.bare(sp.HOLD, {}, "time_1h"), decl["instruments"], rates, t_ms,
                      int(decl["lookback_days"]) * DAY_MS, fwd_ms, int(decl["eligibility"]["min_instruments"]))
    return {
        "ids": np.array(ids), "cadence": np.array([got[i][0] for i in ids]), "family": np.array([got[i][1] for i in ids]),
        "t_ms": t_ms, "rates": np.array(rates),
        "lb": np.array([got[i][2]["lb"] for i in ids]), "fw": np.array([got[i][2]["fw"] for i in ids]),
        "ll": np.array([got[i][2]["ll"] for i in ids]),
        "elig": np.array([got[i][2]["elig"] for i in ids]), "kicked": np.array([got[i][2]["kicked"] for i in ids]),
        "trades_fw": np.array([got[i][2]["trades_fw"] for i in ids]), "bh_fw": bh["fw"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--declaration", required=True)
    ap.add_argument("--out", default="runs/rolling")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="allow an uncommitted declaration; outputs are stamped DRY")
    ap.add_argument("--analyse-only", action="store_true", help="reuse matrices.npz of an earlier run of this declaration")
    args = ap.parse_args(argv)
    decl_path = Path(args.declaration)
    decl, sha = load_declaration(decl_path)
    if _git("status", "--porcelain", "--", str(decl_path)) and not args.dry_run:
        print(f"refusing to run: {decl_path} is not committed. Commit it first, or pass --dry-run.", file=sys.stderr)
        return 2
    need = decl.get("requires_freeze")
    if need and (not (repo_root() / need).is_file() or _git("status", "--porcelain", "--", need)):
        print(f"refusing to read a sealed year: {need} must exist and be committed first.", file=sys.stderr)
        return 2
    out_dir = repo_root() / args.out / (decl["id"] + ("_DRY" if args.dry_run else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.analyse_only:
        with np.load(out_dir / "matrices.npz") as z:
            M = {k: z[k] for k in z.files}
    else:
        M = build_matrices(decl, args.workers)
        np.savez_compressed(out_dir / "matrices.npz", **M)
    cohorts, summary, corr = analyse(decl, M)
    cohorts.write_parquet(out_dir / "cohorts.parquet")
    summary.write_parquet(out_dir / "summary.parquet")
    corr.write_parquet(out_dir / "rank_corr.parquet")
    meta = {"declaration": str(decl_path).replace("\\", "/"), "declaration_sha256": sha, "id": decl["id"],
            "strategies": int(M["ids"].size), "dates": int(M["t_ms"].size), "first": feed.iso(int(M["t_ms"][0])),
            "last": feed.iso(int(M["t_ms"][-1])), "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--", "strategy", "config")), "dry_run": bool(args.dry_run),
            "seconds": round(time.time() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    show = summary.filter(pl.col("cost_mult") == 1.0).select(
        "variant", "weeks", pl.col("mean_picks").round(1), (pl.col("mean_week") * 100).round(2).alias("week %"),
        (pl.col("vs_all_mean") * 100).round(2).alias("vs all %"), pl.col("vs_all_sign_p").round(3),
        (pl.col("vs_rand_tf_fam_mean") * 100).round(2).alias("vs matched %"), pl.col("pct_tf_fam").round(2),
        (pl.col("vs_long_mean") * 100).round(2).alias("vs long %"),
        (pl.col("vs_buy_hold_mean") * 100).round(2).alias("vs hold %"), pl.col("sleeve_wealth").round(2),
        pl.col("sleeve_max_dd").round(2))
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200, fmt_str_lengths=30):
        print(show)
    print(f"[done] {meta['strategies']} strategies x {meta['dates']} dates -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
