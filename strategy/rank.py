"""Turn a census into a frozen ranking, then into a sealed verdict.

    python -m strategy.rank freeze  --declaration <yaml> --market crypto
    python -m strategy.rank verdict --declaration <yaml> --market crypto
    python -m strategy.rank report  --declaration <yaml>

``freeze`` reads the discovery census, applies the declared pass marks, ranks
the passers and writes the freeze file. That file is committed before the
sealed months are read. ``verdict`` reads the reveal census and scores the
frozen list once. ``report`` writes the results document from both.

Nothing here selects on a sealed month: ``freeze`` only ever opens the
discovery outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pipeline.paths import repo_root
from strategy.census import load_declaration

CADENCE_ORDER = ["time_1m", "time_5m", "time_30m", "time_1h", "time_2h", "time_4h", "time_6h", "time_8h", "time_1d"]
FAMILY_NAMES = {
    "trend_ma": "Trend: moving averages", "trend_osc": "Trend: oscillators", "breakout": "Channels and breakouts",
    "reversion": "Mean reversion", "volume": "Volume and flow", "control": "Controls (no skill by construction)",
}


# --------------------------------------------------------------------------
# small statistics
# --------------------------------------------------------------------------

def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks, 1 = smallest."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(1, x.size + 1)
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(vals.size)
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = _rank(a[ok]), _rank(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _binom_tail(k: int, n: int, p: float) -> float:
    """P(at least k successes in n independent tries with chance p each)."""
    if n <= 0:
        return float("nan")
    return float(sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k, n + 1)))


def bh_fdr(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: which hypotheses are kept at false-discovery rate q."""
    p = np.asarray(p, dtype=np.float64)
    keep = np.zeros(p.size, dtype=bool)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return keep
    order = ok[np.argsort(p[ok])]
    thresh = q * np.arange(1, order.size + 1) / order.size
    below = np.flatnonzero(p[order] <= thresh)
    if below.size:
        keep[order[: below[-1] + 1]] = True
    return keep


def pbo(matrix: np.ndarray) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric
    cross-validation (Bailey, Borwein, Lopez de Prado, Zhu).

    ``matrix`` is periods x strategies of returns. Every way of splitting the
    periods into two halves is tried: the best strategy on one half is ranked
    on the other. PBO is the share of splits where it lands in the bottom
    half out of sample.
    """
    T, N = matrix.shape
    if T < 4 or N < 2:
        return {"pbo": float("nan"), "splits": 0, "median_oos_percentile": float("nan")}
    half = T // 2
    below = 0
    pct = []
    splits = 0
    for combo in itertools.combinations(range(T), half):
        ins = np.zeros(T, dtype=bool)
        ins[list(combo)] = True
        is_perf = matrix[ins].sum(axis=0)
        oos_perf = matrix[~ins].sum(axis=0)
        best = int(np.argmax(is_perf))
        w = (_rank(oos_perf)[best]) / (N + 1.0)
        pct.append(w)
        below += int(w < 0.5)
        splits += 1
    return {"pbo": below / splits, "splits": splits, "median_oos_percentile": float(np.median(pct))}


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def census_dir(decl: dict, market: str, mode: str, out: str = "runs/strategy") -> Path:
    return repo_root() / out / decl["id"] / market / mode


def freeze_path(decl: dict, market: str) -> Path:
    return repo_root() / "config" / f"{decl['id']}_{market}_freeze.yaml"


def wide(strategies: pl.DataFrame, side: str, windows: list[str]) -> pl.DataFrame:
    """One row per strategy, the per-window numbers side by side."""
    base = strategies.filter(pl.col("side") == side)
    keys = ["strategy", "rule", "setting", "family", "cadence", "market", "eligible", "n_eligible", "n_applicable"]
    out = base.select(keys).unique(subset=["strategy"], keep="first")
    cols = ["book_wealth", "book_max_dd", "book_sum_ret", "bh_book_wealth", "p_pooled", "breadth",
            "months_positive", "months_total", "trades", "time_in_market", "cost_sum", "rally_kept", "decline_taken"]
    for w in windows:
        part = base.filter(pl.col("window") == w).select(["strategy"] + [pl.col(c).alias(f"{c}_{w}") for c in cols])
        out = out.join(part, on="strategy", how="left")
    return out


def apply_pass_marks(w: pl.DataFrame, decl: dict) -> pl.DataFrame:
    e = decl["eligibility"]
    return w.with_columns(
        P5=pl.col("eligible") & (pl.col("trades_disc") >= int(e["min_trades_discovery"])),
        P1=(pl.col("book_wealth_find") > 1.0) & (pl.col("book_wealth_confirm") > 1.0),
        P2=pl.col("p_pooled_disc") <= 0.05,
        P3=pl.col("breadth_disc") >= 0.60,
        P4=pl.col("months_positive_disc") >= 5,
    ).with_columns(
        passed=pl.col("P1") & pl.col("P2").fill_null(False) & pl.col("P3").fill_null(False) & pl.col("P4") & pl.col("P5"),
    )


def ranked(w: pl.DataFrame) -> pl.DataFrame:
    return (w.filter(pl.col("passed"))
            .sort(["book_wealth_disc", "book_max_dd_disc"], descending=[True, True])
            .with_row_index("rank", offset=1))


def month_matrix(months: pl.DataFrame, side: str, strategies: list[str]) -> tuple[np.ndarray, list[int]]:
    m = months.filter((pl.col("side") == side) & pl.col("strategy").is_in(strategies))
    piv = m.pivot(on="strategy", index="month", values="sum_ret").sort("month")
    cols = [c for c in strategies if c in piv.columns]
    return piv.select(cols).to_numpy(), piv["month"].to_list()


def pick_ensemble(order: list[str], daily: pl.DataFrame, side: str, k: int = 5, max_corr: float = 0.90) -> list[str]:
    """The first k strategies in rank order whose daily book returns correlate
    below ``max_corr`` with every one already picked."""
    d = daily.filter((pl.col("side") == side) & pl.col("strategy").is_in(order))
    piv = d.pivot(on="strategy", index="day", values="ret").sort("day")
    picked: list[str] = []
    for s in order:
        if s not in piv.columns:
            continue
        x = piv[s].to_numpy()
        ok = True
        for q in picked:
            y = piv[q].to_numpy()
            both = np.isfinite(x) & np.isfinite(y)
            if both.sum() > 5 and x[both].std() > 0 and y[both].std() > 0 and np.corrcoef(x[both], y[both])[0, 1] >= max_corr:
                ok = False
                break
        if ok:
            picked.append(s)
        if len(picked) == k:
            break
    return picked


def ensemble_path(members: list[str], daily: pl.DataFrame, side: str, days: set[int] | None = None) -> dict:
    """Equal-weight book of several strategies' daily book returns."""
    d = daily.filter((pl.col("side") == side) & pl.col("strategy").is_in(members))
    if days is not None:
        d = d.filter(pl.col("day").is_in(sorted(days)))
    if not members or d.height == 0:
        return {"wealth": float("nan"), "max_dd": float("nan"), "days": 0}
    r = d.group_by("day").agg(pl.col("ret").mean()).sort("day")["ret"].to_numpy()
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return {"wealth": float(eq[-1]), "max_dd": float(np.min(eq / np.maximum.accumulate(eq) - 1.0)), "days": int(r.size)}


# --------------------------------------------------------------------------
# freeze
# --------------------------------------------------------------------------

def freeze(decl_path: Path, market: str, out: str) -> int:
    decl, decl_sha = load_declaration(decl_path)
    d = census_dir(decl, market, "discovery", out)
    meta = json.loads((d / "meta.json").read_text())
    if meta["declaration_sha256"] != decl_sha:
        print("the discovery census was run on a different declaration file", file=sys.stderr)
        return 2
    side = decl["scope"][market]["side_primary"]
    strategies = pl.read_parquet(d / "strategies.parquet")
    months = pl.read_parquet(d / "months.parquet")
    daily = pl.read_parquet(d / "book_daily.parquet")
    w = apply_pass_marks(wide(strategies, side, ["find", "confirm", "disc"]), decl)
    r = ranked(w)
    elig = w.filter(pl.col("eligible"))
    real = elig.filter(pl.col("family") != "control")

    p = elig["p_pooled_disc"].to_numpy()
    keep = bh_fdr(p, 0.10)
    mat, month_ids = month_matrix(months, side, elig["strategy"].to_list())
    ens = pick_ensemble(r["strategy"].to_list(), daily, side)
    doc = {
        "id": decl["id"], "market": market, "side": side,
        "declaration_sha256": decl_sha,
        "census": {k: meta[k] for k in ("git_commit", "inputs_sha256", "finished_utc", "n_strategies", "effective_instruments") if k in meta},
        "counts": {
            "strategies": w.height, "eligible": elig.height,
            "profitable_in_find_and_confirm": int(elig.filter(pl.col("P1"))["strategy"].count()),
            "skill_p_at_most_0.05": int(elig.filter(pl.col("P2").fill_null(False))["strategy"].count()),
            "passed_all_marks": r.height,
            "controls_passed": int(r.filter(pl.col("family") == "control")["strategy"].count()),
        },
        "multiplicity": {
            "bh_10pct_kept": int(keep.sum()),
            "expected_by_luck_at_p05": round(0.05 * elig.height, 1),
            "rank_corr_find_vs_confirm": spearman(real["book_sum_ret_find"].to_numpy(), real["book_sum_ret_confirm"].to_numpy()),
            "pbo_discovery_months": pbo(mat),
            "months": month_ids,
        },
        "ensemble_top5": ens,
        # Further equal-weight books, fixed here from discovery numbers alone and
        # scored on the sealed months in the same single read. They are not in the
        # declaration: they were added after discovery was seen and before any
        # sealed month was read, and the report says so.
        "books": {
            "all_passers": r["strategy"].to_list(),
            "slow_passers_2h_and_up": r.filter(pl.col("cadence").is_in(CADENCE_ORDER[4:]))["strategy"].to_list(),
            "best_per_family": r.unique(subset=["family"], keep="first", maintain_order=True)["strategy"].to_list(),
            "best_per_timeframe": r.unique(subset=["cadence"], keep="first", maintain_order=True)["strategy"].to_list(),
        },
        "frozen": [
            {"rank": int(x["rank"]), "strategy": x["strategy"], "family": x["family"],
             "disc_wealth": round(x["book_wealth_disc"], 6), "disc_max_dd": round(x["book_max_dd_disc"], 6),
             "disc_p": round(x["p_pooled_disc"], 6), "find_wealth": round(x["book_wealth_find"], 6),
             "confirm_wealth": round(x["book_wealth_confirm"], 6), "breadth": round(x["breadth_disc"], 4),
             "months_positive": int(x["months_positive_disc"])}
            for x in r.iter_rows(named=True)
        ],
    }
    path = freeze_path(decl, market)
    path.write_text(yaml.safe_dump(doc, sort_keys=False, width=200), encoding="utf-8", newline=chr(10))
    w.write_parquet(d / "pass_marks.parquet")
    print(f"[freeze] {r.height} of {elig.height} eligible strategies passed every mark; {doc['counts']['controls_passed']} controls passed")
    print(f"[freeze] wrote {path.relative_to(repo_root())} - commit it before reading the sealed months")
    return 0


# --------------------------------------------------------------------------
# verdict
# --------------------------------------------------------------------------

def load_freeze(decl: dict, market: str) -> tuple[dict, str, Path]:
    path = freeze_path(decl, market)
    raw = path.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest(), path


def verdict_tables(decl: dict, market: str, out: str) -> dict:
    """Everything the report needs for one market, from the reveal census
    and the freeze file."""
    fz, fz_sha, _ = load_freeze(decl, market)
    side = fz["side"]
    other = decl["scope"][market]["side_secondary"]
    d = census_dir(decl, market, "reveal", out)
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("freeze_sha256") != fz_sha:
        raise SystemExit("the reveal census was run against a different freeze file")
    strategies = pl.read_parquet(d / "strategies.parquet")
    months = pl.read_parquet(d / "months.parquet")
    daily = pl.read_parquet(d / "book_daily.parquet")
    wins = ["find", "confirm", "disc", "sealed", "year", "c1", "c2", "c3"]
    w = apply_pass_marks(wide(strategies, side, wins), decl)
    frozen = [x["strategy"] for x in fz["frozen"]]
    rank_of = {x["strategy"]: x["rank"] for x in fz["frozen"]}
    w = w.with_columns(
        frozen=pl.col("strategy").is_in(frozen),
        rank=pl.col("strategy").replace_strict(rank_of, default=None, return_dtype=pl.Int64),
        V1=pl.col("book_wealth_sealed") > 1.0,
        V2=(pl.col("p_pooled_sealed") <= 0.10).fill_null(False),
    ).with_columns(validated=pl.col("frozen") & pl.col("V1") & pl.col("V2"))
    elig = w.filter(pl.col("eligible"))
    real = elig.filter(pl.col("family") != "control")
    mat12, _ = month_matrix(months, side, elig["strategy"].to_list())
    sealed_months = set(decl["windows"]["sealed"])
    emb = int(decl["windows"]["embargo_days"])
    all_days = daily["day"].unique().to_list()
    def _is_sealed(day: int) -> bool:
        dd = np.datetime64(int(day), "D")
        return int(str(dd)[5:7]) in sealed_months and int(str(dd)[8:10]) > emb
    sealed_days = {x for x in all_days if _is_sealed(x)}
    ens = fz.get("ensemble_top5", [])
    sec = apply_pass_marks(wide(strategies, other, wins), decl)
    return {
        "market": market, "side": side, "secondary_side": other, "freeze": fz, "meta": meta, "w": w, "elig": elig,
        "secondary": sec,
        "base": {
            "eligible": elig.height,
            "sealed_profitable": int(elig.filter(pl.col("V1"))["strategy"].count()),
            "sealed_both_marks": int(elig.filter(pl.col("V1") & pl.col("V2"))["strategy"].count()),
            "frozen": len(frozen),
            "frozen_sealed_profitable": int(w.filter(pl.col("frozen") & pl.col("V1"))["strategy"].count()),
            "frozen_sealed_skill": int(w.filter(pl.col("frozen") & pl.col("V2"))["strategy"].count()),
            "validated": int(w.filter(pl.col("validated"))["strategy"].count()),
            "not_frozen": elig.height - len(frozen),
            "not_frozen_both_marks": int(elig.filter(~pl.col("frozen") & pl.col("V1") & pl.col("V2"))["strategy"].count()),
        },
        "rank_corr_disc_vs_sealed": spearman(real["book_sum_ret_disc"].to_numpy(), real["book_sum_ret_sealed"].to_numpy()),
        "rank_corr_frozen_only": spearman(w.filter(pl.col("frozen"))["book_sum_ret_disc"].to_numpy(),
                                          w.filter(pl.col("frozen"))["book_sum_ret_sealed"].to_numpy()),
        "pbo_12_months": pbo(mat12),
        "ensemble": {"members": ens, "sealed": ensemble_path(ens, daily, side, sealed_days),
                     "year": ensemble_path(ens, daily, side)},
        "books": {name: {"n": len(members),
                         "disc": ensemble_path(members, daily, side, set(all_days) - sealed_days),
                         "sealed": ensemble_path(members, daily, side, sealed_days),
                         "year": ensemble_path(members, daily, side)}
                  for name, members in {"top5": ens, **fz.get("books", {})}.items()},
        "bh": {w_: float(elig[f"bh_book_wealth_{w_}"].median()) for w_ in ("disc", "sealed", "year")},
    }


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _x(v, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def _pct(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{100.0 * v:.0f}%"


def _cad(c: str) -> str:
    return c.replace("time_", "")


def _name(row: dict) -> str:
    return f"`{row['setting']}` {_cad(row['cadence'])}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def market_section(t: dict, decl: dict) -> str:
    w: pl.DataFrame = t["w"]
    elig: pl.DataFrame = t["elig"]
    fz = t["freeze"]
    b = t["base"]
    L: list[str] = []
    fam_names = dict(FAMILY_NAMES)
    if t["market"] == "fx":
        fam_names["volume"] = "Volume and flow (on tick counts)"
    title = "Crypto (10 coins, long or cash)" if t["market"] == "crypto" else "FX (7 majors, long-short)"
    L.append(f"## {title}\n")
    L.append(f"Declaration `{t['meta']['declaration']}` (sha256 `{t['meta']['declaration_sha256'][:12]}`).\n")
    handling = decl.get("fx_handling") if t["market"] == "fx" else None
    if handling:
        notes = t["meta"].get("data_notes", {})
        dropped = sum(v.get("dropped_weekend_opens", 0) for v in notes.values())
        hourly = sum(v.get("hourly_bars", 0) for v in notes.values())
        missing = sum(v.get("carry_missing_bars", 0) for v in notes.values())
        L.append("FX is handled differently from crypto in four declared ways:\n")
        L.append(f"- **Sunday bars are removed.** A bar that opens on a Saturday or Sunday (UTC) is dropped at every "
                 f"timeframe, so the week starts Monday 00:00 UTC. On hourly bars that removed {dropped} of {hourly} bars. "
                 "The Sunday-evening move is still counted, inside the weekend gap.")
        L.append("- **A held position takes the weekend gap** from the Friday close to the Monday open.")
        L.append(f"- **Interest carry is included**, from the policy-rate difference of the two currencies. It is a proxy "
                 f"with no broker markup. Hourly bars with no rate (they accrue nothing): {missing}.")
        L.append("- **Costs are the recorded spread** of the bar the order fills in, plus the fee. "
                 "**Volume rules run on tick counts**, since FX has no traded volume.\n")
    L.append(f"Census commit `{t['meta']['git_commit'][:8]}`, inputs `{t['meta']['inputs_sha256'][:12]}`, "
             f"freeze `{t['meta']['freeze_sha256'][:12]}`. "
             f"Effective number of independent instruments: {_x(t['meta'].get('effective_instruments'), 1)}. "
             f"Sealed months read once, by the reveal census that finished {t['meta']['finished_utc']}.\n")

    L.append("### Headline\n")
    L.append(_table(
        ["", "Count"],
        [["Strategies declared (rule x setting x timeframe)", str(w.height)],
         ["Eligible (enough history and instruments)", str(b["eligible"])],
         ["Profitable in both FIND and CONFIRM", str(fz["counts"]["profitable_in_find_and_confirm"])],
         ["Passed every discovery mark (the frozen list)", str(b["frozen"])],
         ["Frozen and profitable on the sealed months", str(b["frozen_sealed_profitable"])],
         ["**Validated** (frozen, profitable and skilful on the sealed months)", f"**{b['validated']}**"],
         ["Controls that passed (should be 0)", str(fz["counts"]["controls_passed"])]]))
    L.append("")

    L.append("### By timeframe\n")
    rows = []
    for c in CADENCE_ORDER:
        e = elig.filter(pl.col("cadence") == c)
        if e.height == 0 and w.filter(pl.col("cadence") == c).height == 0:
            continue
        rows.append([_cad(c), str(w.filter(pl.col("cadence") == c).height), str(e.height),
                     str(e.filter(pl.col("book_wealth_disc") > 1.0).height),
                     str(e.filter(pl.col("frozen")).height), str(e.filter(pl.col("validated")).height),
                     _x(e["book_wealth_disc"].median()), _x(e["book_wealth_sealed"].median()),
                     _x(e["bh_book_wealth_disc"].median()), _pct(e["cost_sum_disc"].median())])
    L.append(_table(["Timeframe", "Declared", "Eligible", "Profitable (discovery)", "Frozen", "Validated",
                     "Median wealth, discovery", "Median wealth, sealed", "Buy and hold, discovery", "Median cost paid, discovery"], rows))
    L.append("\nWealth is the multiple on 1.00 over the scored days of that window, after costs. "
             "Cost paid is the summed cost per instrument over the discovery days, as a share of capital.\n")

    val = w.filter(pl.col("validated")).sort("rank")
    L.append("### The validated strategies, in frozen rank order\n")
    if val.height == 0:
        L.append("None.\n")
    else:
        rows = [[str(r["rank"]), _name(r), fam_names[r["family"]],
                 _x(r["book_wealth_disc"]), _pct(r["book_max_dd_disc"]), _x(r["p_pooled_disc"], 3),
                 _x(r["book_wealth_sealed"]), _pct(r["book_max_dd_sealed"]), _x(r["p_pooled_sealed"], 3),
                 _x(r["book_wealth_year"]), _x(r["bh_book_wealth_year"]),
                 _pct(r["time_in_market_year"]), str(int(r["trades_year"])),
                 _pct(r["rally_kept_year"]), _pct(r["decline_taken_year"])]
                for r in val.iter_rows(named=True)]
        L.append(_table(["Rank", "Strategy", "Family", "Wealth, discovery", "Drawdown", "p", "Wealth, sealed", "Drawdown", "p",
                         "Wealth, all scored days", "Buy and hold", "Time in market", "Trades", "Rallies kept", "Declines taken"], rows))
        L.append("")

    failed = w.filter(pl.col("frozen") & ~pl.col("validated")).sort("rank")
    L.append("### Frozen strategies that did not validate\n")
    if failed.height == 0:
        L.append("None.\n")
    else:
        rows = [[str(r["rank"]), _name(r), _x(r["book_wealth_disc"]), _x(r["p_pooled_disc"], 3),
                 _x(r["book_wealth_sealed"]), _x(r["p_pooled_sealed"], 3),
                 "lost money" if not r["V1"] else "profit, no skill shown"]
                for r in failed.iter_rows(named=True)]
        L.append(_table(["Rank", "Strategy", "Wealth, discovery", "p", "Wealth, sealed", "p", "Why"], rows))
        L.append("")

    L.append("### By family and timeframe\n")
    L.append("Each cell: validated / frozen / eligible, then the family's median sealed wealth.\n")
    cads = [c for c in CADENCE_ORDER if elig.filter(pl.col("cadence") == c).height]
    rows = []
    for fam, label in fam_names.items():
        row = [label]
        for c in cads:
            e = elig.filter((pl.col("family") == fam) & (pl.col("cadence") == c))
            row.append("-" if e.height == 0 else
                       f"{e.filter(pl.col('validated')).height}/{e.filter(pl.col('frozen')).height}/{e.height} ({_x(e['book_wealth_sealed'].median())})")
        rows.append(row)
    L.append(_table(["Family"] + [_cad(c) for c in cads], rows))
    L.append("")

    L.append("### Best eligible strategy per timeframe, by discovery wealth\n")
    rows = []
    for c in cads:
        e = elig.filter((pl.col("cadence") == c) & (pl.col("family") != "control")).sort("book_wealth_disc", descending=True)
        if e.height == 0:
            continue
        r = e.row(0, named=True)
        rows.append([_cad(c), f"`{r['setting']}`", _x(r["book_wealth_disc"]), _x(r["p_pooled_disc"], 3),
                     "yes" if r["frozen"] else "no", _x(r["book_wealth_sealed"]), _x(r["p_pooled_sealed"], 3),
                     "yes" if r["validated"] else "no"])
    L.append(_table(["Timeframe", "Strategy", "Wealth, discovery", "p", "Frozen", "Wealth, sealed", "p", "Validated"], rows))
    L.append("")

    L.append("### Controls\n")
    ctl = w.filter(pl.col("family") == "control").sort(["rule", "cadence"])
    rows = [[_name(r), _x(r["book_wealth_disc"]), _x(r["p_pooled_disc"], 3), "yes" if r["passed"] else "no",
             _x(r["book_wealth_sealed"]), _x(r["p_pooled_sealed"], 3)] for r in ctl.iter_rows(named=True)]
    L.append(_table(["Control", "Wealth, discovery", "p", "Passed marks", "Wealth, sealed", "p"], rows))
    L.append("")

    L.append("### How much of this could be luck\n")
    m = fz["multiplicity"]
    share_all = b["sealed_both_marks"] / b["eligible"] if b["eligible"] else float("nan")
    share_frozen = b["validated"] / b["frozen"] if b["frozen"] else float("nan")
    share_rest = b["not_frozen_both_marks"] / b["not_frozen"] if b["not_frozen"] else float("nan")
    L.append(_table(["Check", "Value", "Reading"], [
        ["Eligible strategies with discovery p at most 0.05", str(fz["counts"]["skill_p_at_most_0.05"]),
         f"about {m['expected_by_luck_at_p05']} expected from luck alone"],
        ["Kept by Benjamini-Hochberg at 10%", str(m["bh_10pct_kept"]), "skill claims that survive correcting for everything tried"],
        ["Rank correlation, FIND against CONFIRM", _x(m["rank_corr_find_vs_confirm"]), "above 0: doing well in one set of months went with doing well in the other"],
        ["Rank correlation, discovery against sealed", _x(t["rank_corr_disc_vs_sealed"]), "above 0: the ranking carried to months it had not seen"],
        ["Overfitting probability, 8 discovery months", _x(m["pbo_discovery_months"]["pbo"]), "share of month-splits where the in-sample best fell in the bottom half out of sample"],
        ["Overfitting probability, all 12 months", _x(t["pbo_12_months"]["pbo"]), "the same, using every month"],
        ["Frozen strategies with sealed p at most 0.10", f"{b['frozen_sealed_skill']} of {b['frozen']}",
         f"about {_x(0.10 * b['frozen'], 1)} expected if none had skill; chance of this many or more by luck "
         f"{_x(_binom_tail(b['frozen_sealed_skill'], b['frozen'], 0.10), 4)} if they were independent, which they are not"],
        ["Sealed marks cleared, frozen list", f"{b['validated']} of {b['frozen']} ({_pct(share_frozen)})", "what the selection achieved"],
        ["Sealed marks cleared, everything else", f"{b['not_frozen_both_marks']} of {b['not_frozen']} ({_pct(share_rest)})", "the base rate without selection"],
        ["Sealed marks cleared, all eligible", f"{b['sealed_both_marks']} of {b['eligible']} ({_pct(share_all)})", ""],
    ]))
    L.append("")

    L.append("### The same list on a contiguous split\n")
    L.append("Jan-Apr, May-Aug, Sep-Dec, each scored on its own. Read only at reveal time. Wealth, then p.\n")
    fr = w.filter(pl.col("frozen")).sort("rank")
    rows = [[str(r["rank"]), _name(r)] + [f"{_x(r[f'book_wealth_{c}'])} ({_x(r[f'p_pooled_{c}'], 2)})" for c in ("c1", "c2", "c3")]
            for r in fr.iter_rows(named=True)]
    L.append(_table(["Rank", "Strategy", "Jan-Apr", "May-Aug", "Sep-Dec"], rows) if rows else "No frozen strategies.")
    L.append("")

    e = t["ensemble"]
    L.append("### Books of several strategies, fixed at the freeze\n")
    if e["members"]:
        L.append("Each book holds its member strategies in equal weight. Membership was fixed from discovery numbers "
                 "before the sealed months were read. `top5` is the book the declaration named (the five highest-ranked "
                 "passers that are not near-copies of each other): "
                 + ", ".join(f"`{s.replace('|time_', ' ')}`" for s in e["members"])
                 + ". The other books were added at the freeze, after discovery was seen.\n")
        labels = {"top5": "Top 5, distinct (declared)", "all_passers": "Every frozen strategy",
                  "slow_passers_2h_and_up": "Frozen strategies at 2h and slower",
                  "best_per_family": "Best frozen strategy of each family",
                  "best_per_timeframe": "Best frozen strategy of each timeframe"}
        rows = [[labels.get(k, k), str(v["n"]), _x(v["disc"]["wealth"]), _pct(v["disc"]["max_dd"]),
                 _x(v["sealed"]["wealth"]), _pct(v["sealed"]["max_dd"]), _x(v["year"]["wealth"]), _pct(v["year"]["max_dd"])]
                for k, v in t["books"].items()]
        rows.append(["Buy and hold, same instruments", "-", _x(t["bh"]["disc"]), "-", _x(t["bh"]["sealed"]), "-", _x(t["bh"]["year"]), "-"])
        L.append(_table(["Book", "Strategies", "Wealth, discovery", "Drawdown", "Wealth, sealed", "Drawdown",
                         "Wealth, all scored days", "Drawdown"], rows))
        L.append("")
    else:
        L.append("No strategy passed, so there is no book.\n")

    sec: pl.DataFrame = t["secondary"]
    se = sec.filter(pl.col("eligible"))
    L.append(f"### Other side ({t['secondary_side'].replace('_', '-')}): description only, not ranked\n")
    rows = []
    for c in cads:
        x = se.filter(pl.col("cadence") == c)
        if x.height == 0:
            continue
        rows.append([_cad(c), str(x.height), str(x.filter(pl.col("book_wealth_disc") > 1.0).height),
                     str(x.filter(pl.col("passed")).height), _x(x["book_wealth_disc"].median()), _x(x["book_wealth_sealed"].median())])
    L.append(_table(["Timeframe", "Eligible", "Profitable (discovery)", "Would pass the discovery marks", "Median wealth, discovery", "Median wealth, sealed"], rows))
    L.append("")
    return "\n".join(L)


def robustness_section(decl_path: Path, decl: dict, t: dict, out: str) -> str:
    """Two descriptions of the validated list, made after the sealed read:
    the same rules with nearby settings, and the same strategies at double
    costs. Neither selects anything. Empty when the runs do not exist."""
    side = t["side"]
    val = t["w"].filter(pl.col("validated")).sort("rank")
    if val.height == 0:
        return ""
    nb_path = decl_path.with_name(decl_path.stem + "_neighbours.yaml")
    nb_rows, pairs = {}, {}
    if nb_path.is_file():
        nb_decl, _ = load_declaration(nb_path)
        d = census_dir(nb_decl, t["market"], "reveal", out)
        if (d / "strategies.parquet").is_file():
            nb = wide(pl.read_parquet(d / "strategies.parquet"), side, ["disc", "sealed", "year"])
            nb_rows = {r["strategy"]: r for r in nb.iter_rows(named=True)}
            pairs = nb_decl.get("neighbours", {})
    cost_rows = {}
    d2 = census_dir(decl, t["market"], "reveal_cost2x", out)
    if (d2 / "strategies.parquet").is_file():
        c2 = wide(pl.read_parquet(d2 / "strategies.parquet"), side, ["disc", "sealed", "year"])
        cost_rows = {r["strategy"]: r for r in c2.iter_rows(named=True)}
    if not nb_rows and not cost_rows:
        return ""

    def cell(r: dict | None, with_p: bool = True) -> str:
        if r is None:
            return "-"
        txt = f"{_x(r['book_wealth_disc'])} / {_x(r['book_wealth_sealed'])}"
        return txt + (f" ({_x(r['p_pooled_sealed'], 2)})" if with_p else "")

    rows, both_ok, cost_ok, n_nb, n_cost = [], 0, 0, 0, 0
    for r in val.iter_rows(named=True):
        cad = r["cadence"]
        lo_hi = [nb_rows.get(f"{lab}|{cad}") for lab in pairs.get(r["strategy"], [])]
        while len(lo_hi) < 2:
            lo_hi.append(None)
        c2r = cost_rows.get(r["strategy"])
        if all(x is not None for x in lo_hi):
            n_nb += 1
            both_ok += int(all(x["book_wealth_disc"] > 1.0 and x["book_wealth_sealed"] > 1.0 for x in lo_hi))
        if c2r is not None:
            n_cost += 1
            cost_ok += int(c2r["book_wealth_disc"] > 1.0 and c2r["book_wealth_sealed"] > 1.0)
        rows.append([str(r["rank"]), _name(r), cell(r), cell(lo_hi[0]), cell(lo_hi[1]), cell(c2r, with_p=False),
                     _x(c2r["book_wealth_year"]) if c2r else "-"])
    L = ["### How sturdy the validated strategies are\n",
         "Two checks made after the sealed read. They describe the validated list; they did not choose it. "
         "Each cell is wealth on discovery / wealth on sealed, with the sealed p in brackets.\n",
         "- **Nearby settings.** The same rule with every length 25% shorter and 25% longer, at the same timeframe. "
         "A result that belongs to the rule should survive this; a lucky setting should not.",
         "- **Double costs.** The same strategy with every cost doubled (24 bps a side in place of 12).\n",
         _table(["Rank", "Strategy", "As declared", "25% shorter", "25% longer", "At double costs", "Double costs, all scored days"], rows),
         ""]
    if n_nb:
        L.append(f"Both neighbours profitable in discovery and on the sealed months: {both_ok} of {n_nb}.")
    if n_cost:
        L.append(f"Still profitable in discovery and on the sealed months at double costs: {cost_ok} of {n_cost}.")
    L.append("")
    return chr(10).join(L)


def report(decl_paths: list[Path], out: str) -> int:
    """Write the results document from every declaration that has a sealed
    read. A declaration contributes one section per market it scored."""
    parts = [
        "# Static layer, naive rules, calendar 2020: results\n",
        "Generated by `python -m strategy.rank report`. Every number comes from the census outputs; none is typed. "
        "The method is in `docs/STRATEGY_STATIC_METHOD.md`.\n",
        "Calendar 2020 is a year the earlier projects had already looked at, so a pass here is internal validation, "
        "not proof on unseen data.\n",
        "How to read a row: **wealth** is the multiple on 1.00 after costs over the scored days of a window. "
        "**p** is the share of time-shifted copies of the same position path that did at least as well; small means "
        "the timing mattered. **Discovery** is eight months (Jan, Feb, Apr, May, Jul, Aug, Oct, Nov); **sealed** is "
        "four (Mar, Jun, Sep, Dec), read once after the list was frozen. The first 7 days of every month are not scored.\n",
    ]
    done = []
    for decl_path in decl_paths:
        decl, _ = load_declaration(decl_path)
        if "parent" in decl:
            continue            # a robustness declaration: reported under its parent
        for m in ("crypto", "fx"):
            if m not in decl["scope"]:
                continue
            try:
                t = verdict_tables(decl, m, out)
            except FileNotFoundError:
                continue
            parts.append(market_section(t, decl))
            extra = robustness_section(Path(decl_path), decl, t, out)
            if extra:
                parts.append(extra)
            done.append(f"{decl['id']}/{m}")
    if not done:
        print("no reveal census found for any declaration", file=sys.stderr)
        return 2
    path = repo_root() / "docs" / "STRATEGY_STATIC_2020.md"
    path.write_text(chr(10).join(parts), encoding="utf-8", newline=chr(10))
    print(f"[report] wrote {path.relative_to(repo_root())} for {', '.join(done)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["freeze", "verdict", "report"])
    ap.add_argument("--declaration", required=True, nargs="+", help="one file; report accepts several")
    ap.add_argument("--market", choices=["crypto", "fx"])
    ap.add_argument("--out", default="runs/strategy")
    args = ap.parse_args(argv)
    if args.command == "report":
        return report([Path(x) for x in args.declaration], args.out)
    decl_path = Path(args.declaration[0])
    if args.command == "freeze":
        return freeze(decl_path, args.market, args.out)
    if args.command == "verdict":
        decl, _ = load_declaration(decl_path)
        t = verdict_tables(decl, args.market, args.out)
        print(json.dumps({"base": t["base"], "rank_corr_disc_vs_sealed": t["rank_corr_disc_vs_sealed"],
                          "pbo_12_months": t["pbo_12_months"], "ensemble": t["ensemble"]}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
