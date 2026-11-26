"""Round three of the static layer: the expectancy ledger, the consensus of
rules, the clock study, the market-state gates, and the freeze for 2023.

    python -m strategy.round3 report            # writes docs/STRATEGY_STATIC_V3.md
    python -m strategy.round3 freeze            # writes config/static_sealed_2023_freeze.yaml

Everything here reads outputs of declared runs (``runs/surface/<id>/`` and
``runs/ledger/<id>/``); nothing is scored in this module. The three
development years are 2020, 2021 and 2022. 2023 is sealed and this module
never reads it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pipeline.paths import repo_root
from strategy import feed, surface
from strategy import spec as sp
from strategy.census import declared_settings, load_declaration

YEARS = ["y2020", "y2021", "y2022"]
SHORT = {"y2020": "2020", "y2021": "2021", "y2022": "2022"}
ORDER = ["time_5m", "time_15m", "time_30m", "time_1h", "time_2h", "time_4h", "time_6h", "time_8h", "time_1d"]
LEDGER = "config/static_expectancy_v1.yaml"
VOTE = "config/static_vote_v1.yaml"
CLOCK = "config/static_clock_v1.yaml"
STATE = "config/static_state_v1.yaml"
STATE_XS = "config/static_state_xs_v1.yaml"
SLOW = "config/static_state_slow_v1.yaml"
FREEZE_2022 = "config/static_sealed_2022_freeze.yaml"
XSECT_FREEZE = "config/static_xsect_v1_freeze.yaml"
FREEZE_2023 = "config/static_sealed_2023_freeze.yaml"
P_SKILL, P_LAST = 0.01, 0.20


# --------------------------------------------------------------------------
# small things
# --------------------------------------------------------------------------

def tf(c: str) -> str:
    return c.replace("time_", "")


def num(v, nd: int = 2) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def bp(v, nd: int = 0) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{1e4 * v:+.{nd}f}"


def pc(v, nd: int = 0) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def fisher(ps: list[float]) -> float:
    """Fisher's combined p of k independent p-values: chi-square with 2k
    degrees of freedom, in closed form."""
    if any(p is None or not np.isfinite(p) or p <= 0 for p in ps):
        return float("nan")
    half = -sum(math.log(p) for p in ps)                     # x / 2
    return float(math.exp(-half) * sum(half ** i / math.factorial(i) for i in range(len(ps))))


def run_dir(decl_id: str) -> Path:
    return repo_root() / "runs" / "surface" / decl_id


def load(path: str) -> tuple[dict, pl.DataFrame, pl.DataFrame, float] | None:
    """(declaration, cells, strategies, cost per side) of a finished run."""
    decl, _ = load_declaration(repo_root() / path)
    d = run_dir(decl["id"])
    if not (d / "strategies.parquet").is_file():
        return None
    rate = json.loads((d / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    return decl, pl.read_parquet(d / "cells.parquet"), pl.read_parquet(d / "strategies.parquet"), rate


# --------------------------------------------------------------------------
# three-year marks
# --------------------------------------------------------------------------

def afford(cells: pl.DataFrame, rate: float) -> pl.DataFrame:
    """Per spec and year, over its eligible coins: the cost per side its
    positions could afford, and the cost its TIMING could afford (the result
    before costs less what holding made on the same bars for the same time in
    the market, per unit traded). ``gross_excess`` is that numerator, defined
    even for a spec that never traded. Needs buy and hold in the same run."""
    c = cells.filter(pl.col("eligible")).with_columns((pl.col("sum_ret") + pl.col("cost_sum")).alias("gross"))
    hold = c.filter(pl.col("spec") == pl.format("hold()|{}", pl.col("cadence"))) \
        .select("cadence", "instrument", "period", pl.col("gross").alias("hold_gross"))
    j = c.join(hold, on=["cadence", "instrument", "period"], how="left")
    g = j.group_by(["spec", "period"]).agg(
        pl.col("gross").mean(), pl.col("cost_sum").mean().alias("cost"),
        (pl.col("time_in_market") * pl.col("hold_gross")).mean().alias("exposure"))
    turn = pl.when(pl.col("cost") > 0).then(pl.col("cost") / rate)
    return g.with_columns((pl.col("gross") - pl.col("exposure")).alias("gross_excess"),
                          (pl.col("gross") / turn).alias("afford"),
                          ((pl.col("gross") - pl.col("exposure")) / turn).alias("afford_timing"))


def wide(strategies: pl.DataFrame, cells: pl.DataFrame, rate: float) -> pl.DataFrame:
    """One row per spec with each metric as ``<metric>_<year>``, the
    three-year sums, and the marks of the three-year freeze rule."""
    keep = ["spec", "rule", "setting", "family", "cadence", "layered"]
    metrics = ["eligible", "n_eligible", "book_wealth", "book_max_dd", "bh_book_wealth", "p_pooled", "trips", "wins",
               "trip_sum", "time_in_market", "cost_sum"]
    af = afford(cells, rate)
    out = None
    for y in YEARS:
        part = strategies.filter(pl.col("period") == y).select(keep + [pl.col(m).alias(f"{m}_{y}") for m in metrics])
        part = part.join(af.filter(pl.col("period") == y).select(
            "spec", pl.col("afford_timing").alias(f"aft_{y}"), pl.col("gross_excess").alias(f"excess_{y}"),
            pl.col("gross").alias(f"gross_{y}"), pl.col("cost").alias(f"cost_{y}")), on="spec", how="left")
        out = part if out is None else out.join(part.drop(keep[1:]), on="spec", how="inner")
    out = out.with_columns(
        sum(pl.col(f"trips_{y}") for y in YEARS).alias("trips"),
        sum(pl.col(f"book_wealth_{y}").log() for y in YEARS).alias("logw"),
        sum((pl.col(f"book_wealth_{y}") > 1.0).cast(pl.Int64) for y in YEARS).alias("years_up"),
        pl.struct([f"p_pooled_{y}" for y in YEARS]).map_elements(
            lambda r: fisher([r[f"p_pooled_{y}"] for y in YEARS]), return_dtype=pl.Float64).alias("p_fisher"),
        pl.all_horizontal([pl.col(f"eligible_{y}") for y in YEARS]).alias("eligible"))
    for y in YEARS:
        out = out.with_columns((pl.col(f"trip_sum_{y}") / pl.col(f"trips_{y}")).alias(f"net_trip_{y}"))
    return out


def marks(w: pl.DataFrame, min_trips: int) -> pl.DataFrame:
    """The three-year freeze rule. ``robust``: book wealth above 1.0 in at
    least two of the three years and, in 2022, a result before costs above
    what holding made for the same time in the market. ``skill``: Fisher over
    the three yearly p-values at most 0.01 and the 2022 p-value at most 0.20."""
    return w.with_columns(
        ((pl.col("years_up") >= 2) & (pl.col("excess_y2022") > 0)).fill_null(False).alias("robust"),
        ((pl.col("p_fisher") <= P_SKILL) & (pl.col("p_pooled_y2022") <= P_LAST)).fill_null(False).alias("skill"),
        (pl.col("eligible") & (pl.col("trips") >= min_trips)).alias("enough"),
    ).with_columns((pl.col("robust") & pl.col("skill") & pl.col("enough")).alias("passes"))


# --------------------------------------------------------------------------
# the expectancy ledger
# --------------------------------------------------------------------------

LIST_NAMES = {"all_bare": "Every textbook rule (the population)", "frozen_2020": "The 71 frozen on 2020",
              "validated_2020": "The 17 validated on 2020", "settings": "The 56 frozen settings",
              "layers": "The 180 frozen layered strategies", "xsect": "The 52 frozen ranking rules"}
STATE_NAMES = {"coin_trend": "The coin against its own 200-day average", "btc_trend": "BTC against its 200-day average",
               "breadth": "Share of the ten coins above their 200-day average", "vol": "The coin's 30-day volatility, against last year's terciles"}
VALUE_ORDER = {"up": 0, "down": 1, "broad": 0, "narrow": 1, "low": 0, "mid": 1, "high": 2, "unknown": 9, "all": -1}


def ledger_load() -> tuple[dict, pl.DataFrame] | None:
    decl, _ = load_declaration(repo_root() / LEDGER)
    d = repo_root() / "runs" / "ledger" / decl["id"]
    if not (d / "trips.parquet").is_file():
        return None
    return decl, pl.read_parquet(d / "trips.parquet").join(pl.read_parquet(d / "lists.parquet"), on="spec")


def expectancy(df: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Trips, win rate, mean winner, mean loser, payoff and expectancy of the
    pooled round trips of each group."""
    g = df.group_by(by).agg(pl.col("trips").sum(), pl.col("wins").sum(), pl.col("sum").sum(), pl.col("sq").sum(),
                            pl.col("win_sum").sum(), pl.col("loss_sum").sum(), pl.col("bars").sum())
    losers = pl.col("trips") - pl.col("wins")
    return g.with_columns(
        (pl.col("wins") / pl.col("trips")).alias("win_rate"), (pl.col("sum") / pl.col("trips")).alias("expectancy"),
        (pl.col("win_sum") / pl.col("wins")).alias("mean_win"), (pl.col("loss_sum") / losers).alias("mean_loss"),
        (pl.col("bars") / pl.col("trips")).alias("mean_bars"),
    ).with_columns((pl.col("mean_win") / -pl.col("mean_loss")).alias("payoff"))


def ledger_section() -> str:
    got = ledger_load()
    if got is None:
        return ""
    decl, j = got
    six = ORDER[:6]
    L = ["## Expectancy: what one round trip earned\n",
         "A round trip is one buy and the sell that closes it, after both costs (0.12% a side). *Expectancy* is the mean result of a "
         "round trip. *Win rate* is the share that made money, and *payoff* is the mean winner divided by the size of the mean loser. "
         "A rule has positive expectancy when win rate x mean winner is larger than loss rate x mean loser.\n",
         "Round trips are pooled over the ten coins and over every strategy of a list. They are far from independent: the rules of a "
         "list enter the same moves and the coins move together. So the tables describe; they do not test.\n"]
    for name in ("all_bare", "settings", "layers", "xsect"):
        e = expectancy(j.filter((pl.col("list") == name) & (pl.col("state") == "all") & pl.col("cadence").is_in(six)), ["cadence", "period"])
        by = {(r["cadence"], r["period"]): r for r in e.iter_rows(named=True)}
        rows = []
        for c in six:
            if (c, "y2020") not in by:
                continue
            row = [tf(c)]
            for y in YEARS:
                r = by.get((c, y))
                row += ["-", "-", "-"] if r is None else [pc(r["win_rate"]), num(r["payoff"], 1), bp(r["expectancy"])]
            r0 = by[(c, "y2020")]
            rows.append(row + [num(r0["mean_bars"], 0)])
        chosen = decl["lists"].get(name, {}).get("chosen_on")
        note = f" Chosen on {' and '.join(SHORT[y] for y in chosen)}; the other years are out of sample for it." if chosen else ""
        L += [f"### {LIST_NAMES[name]}\n", f"Expectancy in basis points per round trip (100 = 1%).{note}\n",
              table(["Timeframe", "2020 win rate", "2020 payoff", "2020 expectancy", "2021 win rate", "2021 payoff", "2021 expectancy",
                     "2022 win rate", "2022 payoff", "2022 expectancy", "Bars held (2020)"], rows), ""]
    L += ["### By the state of the market when the trade was decided\n",
          "Each trade is tagged with four states, read from daily bars as of the close that decided the entry, and fixed before the "
          "run (`config/static_expectancy_v1.yaml`). Expectancy in basis points per round trip, with the number of round trips in "
          "brackets. The 180 frozen layered strategies, 1h to 4h pooled, then 5m to 30m.\n"]
    for cads, label in ((ORDER[3:6], "1h to 4h"), (ORDER[:3], "5m to 30m")):
        e = expectancy(j.filter((pl.col("list") == "layers") & pl.col("cadence").is_in(cads) & (pl.col("state") != "all")), ["state", "value", "period"])
        by = {(r["state"], r["value"], r["period"]): r for r in e.iter_rows(named=True)}
        rows = []
        for st in STATE_NAMES:
            vals = sorted({k[1] for k in by if k[0] == st}, key=lambda v: VALUE_ORDER.get(v, 5))
            for v in vals:
                row = [STATE_NAMES[st], v]
                for y in YEARS:
                    r = by.get((st, v, y))
                    row.append("-" if r is None else f"{bp(r['expectancy'])} ({r['trips']:,})")
                rows.append(row)
        L += [f"**{label}**\n", table(["State", "Value at entry", "2020", "2021", "2022"], rows), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# gates: a variant against its warm base and its placebo, on three years
# --------------------------------------------------------------------------

def _med(vals) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def _share(vals) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean([x > 0 for x in v])) if v else float("nan")


def _log(v) -> float:
    return math.log(v) if v is not None and np.isfinite(v) and v > 0 else float("nan")


def _f(v) -> float:
    return float(v) if v is not None else float("nan")


def gate_pairs(path: str) -> tuple[dict, pl.DataFrame, pl.DataFrame] | None:
    """Per base and variant: the variant, its warm base, its placebo and the
    bare base on each year. Returns (declaration, pairs, marked wide table)."""
    got = load(path)
    if got is None:
        return None
    decl, cells, strat, rate = got
    floor = int(decl["eligibility"].get("min_round_trips", 0))
    w = marks(wide(strat, cells, rate), floor)
    by = {r["spec"]: r for r in w.iter_rows(named=True)}
    idx: dict = {}
    for r in surface.layer_rows(decl, decl["specs"]["layers"]):
        if r["role"] != "base":
            idx.setdefault((r["base"], r["variant"]), {"rule": r["rule"], "cadence": r["cadence"]})[r["role"]] = r["spec"].id
    rows = []
    for (base, var), d in idx.items():
        v, p, wb, b = by.get(d.get("variant")), by.get(d.get("placebo")), by.get(d.get("warm")), by.get(base)
        if v is None or p is None or wb is None or b is None:
            continue
        rec = {"base": base, "variant": var, "rule": d["rule"], "cadence": d["cadence"], "spec": d["variant"],
               "ok": bool(v["eligible"] and wb["enough"] and p["eligible"]), "passes": bool(v["passes"])}
        for y in YEARS:
            k = y[-2:]
            rec["raw" + k] = _log(v["book_wealth_" + y]) - _log(wb["book_wealth_" + y])
            rec["placebo" + k] = _log(p["book_wealth_" + y]) - _log(wb["book_wealth_" + y])
            rec["timing" + k] = _log(v["book_wealth_" + y]) - _log(p["book_wealth_" + y])
            rec["w_v" + k], rec["w_p" + k] = _f(v["book_wealth_" + y]), _f(p["book_wealth_" + y])
            rec["w_b" + k], rec["w_wb" + k] = _f(b["book_wealth_" + y]), _f(wb["book_wealth_" + y])
            rec["dd_v" + k], rec["dd_b" + k] = _f(v["book_max_dd_" + y]), _f(b["book_max_dd_" + y])
            rec["tim_v" + k], rec["tim_b" + k] = _f(v["time_in_market_" + y]), _f(b["time_in_market_" + y])
            rec["trips_v" + k], rec["trips_b" + k] = _f(v["trips_" + y]), _f(b["trips_" + y])
        rows.append(rec)
    return decl, pl.DataFrame(rows, infer_schema_length=None), w


def gate_effects(pairs: pl.DataFrame) -> pl.DataFrame:
    """Per timeframe and variant, over the rules: medians of the raw effect,
    the placebo effect and the timing value in each year, the share of rules
    whose variant beat its placebo, and the declared ``helps`` mark."""
    rows = []
    for (cad, var), g in pairs.filter(pl.col("rule") != sp.HOLD).group_by(["cadence", "variant"], maintain_order=True):
        ok = g.filter(pl.col("ok"))
        hold = pairs.filter((pl.col("rule") == sp.HOLD) & (pl.col("cadence") == cad) & (pl.col("variant") == var))
        rec = {"cadence": cad, "variant": var, "rules": g.height, "pairs": ok.height}
        for k in ("20", "21", "22"):
            for col in ("raw", "placebo", "timing", "w_v", "w_b", "w_p", "dd_v", "dd_b", "tim_v", "tim_b"):
                rec[col + k] = _med(ok[col + k].to_list())
            rec["beats" + k] = _share(ok["timing" + k].to_list())
            for col in ("raw", "timing", "w_v", "w_p", "w_b", "dd_v", "dd_b", "tim_v"):
                rec["hold_" + col + k] = _f(hold[col + k][0]) if hold.height else float("nan")
        rec["helps"] = bool(ok.height > 0 and all(rec["timing" + k] > 0 and rec["beats" + k] >= 0.6 for k in ("20", "21", "22")))
        rows.append(rec)
    out = pl.DataFrame(rows, infer_schema_length=None)
    o = {c: i for i, c in enumerate(ORDER)}
    return out.with_columns(pl.col("cadence").replace_strict(o, default=99).alias("_o")).sort(["variant", "_o"]).drop("_o")


def _signed(v, nd: int = 2) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:+.{nd}f}"


def _three(r: dict, col: str, fmt=num) -> str:
    return " / ".join(fmt(r[col + k]) for k in ("20", "21", "22"))


def gates_table(eff: pl.DataFrame, verdict: bool = True) -> str:
    rows = []
    for r in eff.iter_rows(named=True):
        row = [r["variant"], tf(r["cadence"]), str(r["pairs"])]
        for k in ("20", "21", "22"):
            row += [_signed(r["timing" + k]), pc(r["beats" + k])]
        row += [_three(r, "w_b"), _three(r, "w_v"), _three(r, "w_p"), _three(r, "hold_timing", _signed)]
        if verdict:
            row.append("**helps**" if r["helps"] else "no")
        rows.append(row)
    head = ["Gate", "Timeframe", "Rules paired", "Timing value 2020", "Beat placebo 2020", "Timing value 2021", "Beat placebo 2021",
            "Timing value 2022", "Beat placebo 2022", "Median wealth, rule alone (20 / 21 / 22)", "Behind the gate", "Behind the placebo",
            "Timing value on buy and hold"]
    return table(head + (["Verdict"] if verdict else []), rows)


# --------------------------------------------------------------------------
# the consensus of rules
# --------------------------------------------------------------------------

def vote_table() -> tuple[dict, pl.DataFrame, pl.DataFrame] | None:
    """One row per consensus spec: its numbers on the three years, its marks,
    and its members' median and upper quartile beside it."""
    got = load(VOTE)
    if got is None:
        return None
    decl, cells, strat, rate = got
    w = marks(wide(strat, cells, rate), int(decl["eligibility"]["min_round_trips"]))
    by = {r["spec"]: r for r in w.iter_rows(named=True)}
    cdecl, _ = load_declaration(repo_root() / decl["specs"]["vote"]["census"])
    settings = [(n, p) for n, p, _ in declared_settings(cdecl)]
    from strategy import rules
    rows = []
    for c in decl["cadences"]:
        for x in surface.vote_specs(decl["specs"]["vote"], c):
            r = by.get(sp.from_dict(x["spec"]).id)
            if r is None:
                continue
            fams = decl["specs"]["vote"]["sets"][x["set"]]
            control = isinstance(fams, dict)
            mem = [] if control else [by.get(sp.bare(n, p, c).id) for n, p in settings if rules.RULES[n].family in fams]
            mem = [m for m in mem if m is not None and m["eligible"]]
            rec = {"spec": r["spec"], "cadence": c, "set": x["set"], "band": "{:g} / {:g}".format(x["enter"], x["exit"]),
                   "enter": x["enter"], "members": x["members"], "control": control, "robust": r["robust"], "skill": r["skill"],
                   "enough": r["enough"], "passes": r["passes"], "p_fisher": _f(r["p_fisher"]), "trips": r["trips"]}
            for y in YEARS:
                k = y[-2:]
                n_el = max(int(r["n_eligible_" + y] or 0), 1)
                rec["w" + k], rec["p" + k], rec["aft" + k] = _f(r["book_wealth_" + y]), _f(r["p_pooled_" + y]), _f(r["aft_" + y])
                rec["excess" + k] = _f(r["excess_" + y])
                rec["dd" + k], rec["tim" + k] = _f(r["book_max_dd_" + y]), _f(r["time_in_market_" + y])
                rec["trips" + k] = r["trips_" + y] / n_el
                rec["bh" + k] = _f(r["bh_book_wealth_" + y])
                rec["m_w" + k] = _med([m["book_wealth_" + y] for m in mem])
                rec["m_q3" + k] = float(np.quantile([m["book_wealth_" + y] for m in mem], 0.75)) if mem else float("nan")
                rec["m_trips" + k] = _med([m["trips_" + y] / max(int(m["n_eligible_" + y] or 0), 1) for m in mem])
                rec["m_aft" + k] = _med([m["aft_" + y] for m in mem])
            rows.append(rec)
    return decl, pl.DataFrame(rows, infer_schema_length=None), w


# --------------------------------------------------------------------------
# the clock study
# --------------------------------------------------------------------------

def clock_pairs() -> tuple[dict, pl.DataFrame, pl.DataFrame] | None:
    """Each fast-clock cell beside the slow-clock textbook cell of the same
    setting, per year."""
    got = load(CLOCK)
    if got is None:
        return None
    decl, cells, strat, rate = got
    w = marks(wide(strat, cells, rate), int(decl["eligibility"]["min_round_trips"]))
    by = {r["spec"]: r for r in w.iter_rows(named=True)}
    apart = decl["equal_lookback"]["not_equivalent"]
    group = {**{r: "bar_range" for r in apart["bar_range"]}, **{r: "fixed_level" for r in apart["fixed_level"]}}
    rows = []
    for x in surface.clock_specs(decl["specs"]["clock"]):
        if x["form"] == "slow":
            continue
        f, s = by.get(sp.from_dict(x["spec"]).id), by.get(sp.bare(x["rule"], x["base_params"], x["slow"]).id)
        if f is None or s is None:
            continue
        rec = {"spec": f["spec"], "slow_spec": s["spec"], "fast": x["fast"], "slow": x["slow"], "ratio": x["ratio"], "form": x["form"],
               "rule": x["rule"], "group": group.get(x["rule"], "equivalent"), "ok": bool(f["eligible"] and s["eligible"]),
               "same_coins": all(f["n_eligible_" + y] == s["n_eligible_" + y] for y in YEARS), "passes": bool(f["passes"])}
        for y in YEARS:
            k = y[-2:]
            rec["d_logw" + k] = _log(f["book_wealth_" + y]) - _log(s["book_wealth_" + y])
            rec["d_gross" + k] = _f(f["gross_" + y]) - _f(s["gross_" + y])
            rec["trips_ratio" + k] = f["trips_" + y] / s["trips_" + y] if s["trips_" + y] else float("nan")
            rec["d_aft" + k] = _f(f["aft_" + y]) - _f(s["aft_" + y])
            rec["w_f" + k], rec["w_s" + k], rec["p_f" + k] = _f(f["book_wealth_" + y]), _f(s["book_wealth_" + y]), _f(f["p_pooled_" + y])
        rows.append(rec)
    return decl, pl.DataFrame(rows, infer_schema_length=None), w


def clock_effects(pairs: pl.DataFrame, group: str = "equivalent") -> pl.DataFrame:
    rows = []
    g0 = pairs.filter((pl.col("group") == group) & pl.col("ok"))
    for (fast, slow, form), g in g0.group_by(["fast", "slow", "form"], maintain_order=True):
        rec = {"fast": fast, "slow": slow, "ratio": int(g["ratio"][0]), "form": form, "rules": g.height}
        for k in ("20", "21", "22"):
            for col in ("d_logw", "d_gross", "trips_ratio", "d_aft", "w_f", "w_s"):
                rec[col + k] = _med(g[col + k].to_list())
            rec["better" + k] = _share(g["d_logw" + k].to_list())
        rec["pays"] = bool(all(rec["d_logw" + k] > 0 and rec["better" + k] >= 0.6 for k in ("20", "21", "22")))
        rows.append(rec)
    out = pl.DataFrame(rows, infer_schema_length=None)
    o = {c: i for i, c in enumerate(ORDER)}
    return out.with_columns(pl.col("slow").replace_strict(o, default=99).alias("_s"), pl.col("fast").replace_strict(o, default=99).alias("_f")) \
        .sort(["_s", "_f", "form"]).drop("_s", "_f")


# --------------------------------------------------------------------------
# report sections
# --------------------------------------------------------------------------

SET_NAMES = {"trend_ma": "Moving-average rules (30)", "trend_osc": "Trend oscillators (13)", "breakout": "Channels and breakouts (14)",
             "volume": "Volume and order flow (10)", "trend_all": "All four trend families (67)", "reversion": "Mean reversion (11)",
             "coin_flips": "Control: twenty coin flips"}


def passers_table(w: pl.DataFrame, ids: list[str]) -> str:
    by = {r["spec"]: r for r in w.iter_rows(named=True)}
    rows = []
    for i in ids:
        r = by[i]
        rows.append([f"`{i}`"] + [num(r["book_wealth_" + y]) for y in YEARS] + [pc(r["book_max_dd_y2022"]), num(r["bh_book_wealth_y2022"]),
                    bp(r["aft_y2022"], 1)] + [num(r["p_pooled_" + y], 3) for y in YEARS] + [str(int(r["trips"]))])
    return table(["Strategy", "Wealth 2020", "2021", "2022", "Worst fall 2022", "Holding 2022", "Timing can afford 2022 (bp a side)",
                  "p 2020", "p 2021", "p 2022", "Round trips, three years"], rows)


def vote_section() -> str:
    got = vote_table()
    if got is None:
        return ""
    decl, v, w = got
    real, ctrl = v.filter(~pl.col("control")), v.filter(pl.col("control"))
    bare = w.filter(~pl.col("spec").str.starts_with("vote(") & (pl.col("rule") != sp.HOLD))
    members, census_ctrl = bare.filter(pl.col("family") != "control"), bare.filter(pl.col("family") == "control")
    L = ["## A consensus of rules: one position from many\n",
         "Many rules on one coin enter and leave the same moves a few bars apart, each paying its own costs. A consensus holds one "
         "position: it turns on when the share of its member rules that are long reaches the *enter* level and off when the share "
         "falls below the *exit* level. With the two levels apart it has a band, so it does not flip when the share hovers. A set is "
         "every textbook setting of whole rule families; no member is picked. Declared in `config/static_vote_v1.yaml` before the "
         "code ran.\n",
         "### Round trips and results against the members\n",
         "Medians over the six sets (five trend sets and mean reversion), per timeframe and band. *Round trips* is the consensus's "
         "count as a share of its median member's. *Beats* counts the sets, out of six, whose consensus ended the year above its "
         "median member.\n"]
    rows = []
    for c in decl["cadences"]:
        for band in dict.fromkeys(real["band"].to_list()):
            g = real.filter((pl.col("cadence") == c) & (pl.col("band") == band))
            row = [tf(c), band, pc(_med((g["trips22"] / g["m_trips22"]).to_list()))]
            for k in ("20", "21", "22"):
                row += [num(_med(g["w" + k].to_list())), num(_med(g["m_w" + k].to_list())), f"{int((g['w' + k] > g['m_w' + k]).sum())} of {g.height}"]
            row.append(f"{int((g['w22'] > g['m_q322']).sum())} of {g.height}")
            rows.append(row)
    L += [table(["Timeframe", "Enter / exit", "Round trips vs median member", "Consensus 2020", "Median member 2020", "Beats 2020",
                 "Consensus 2021", "Median member 2021", "Beats 2021", "Consensus 2022", "Median member 2022", "Beats 2022",
                 "Above the upper-quartile member, 2022"], rows), ""]
    L += ["### The control: a consensus of coin flips\n",
          "Twenty coin-flip rules vote under the same four bands. It has no information, only the band's long holds. Wealth by year, "
          "beside the consensus of all four trend families.\n"]
    rows = []
    for c in decl["cadences"]:
        for band in dict.fromkeys(ctrl["band"].to_list()):
            a = ctrl.filter((pl.col("cadence") == c) & (pl.col("band") == band)).to_dicts()
            b = real.filter((pl.col("cadence") == c) & (pl.col("band") == band) & (pl.col("set") == "trend_all")).to_dicts()
            if a and b:
                rows.append([tf(c), band, _three(a[0], "w"), _three(b[0], "w"), _three(a[0], "p", lambda x: num(x, 2)), _three(b[0], "p", lambda x: num(x, 2))])
    L += [table(["Timeframe", "Enter / exit", "Coin flips: wealth 20 / 21 / 22", "Trend rules: wealth 20 / 21 / 22",
                 "Coin flips: p 20 / 21 / 22", "Trend rules: p 20 / 21 / 22"], rows), ""]
    L += ["### The three-year freeze rule, and who passes it\n",
          "The rule was fixed with the pipeline session before any run. *Robust*: book wealth above 1.0 in at least two of the three "
          "years, and in 2022 a result before costs above what holding made for the same time in the market. *Skill*: the three "
          "yearly shift-test p-values combined (Fisher) at most 0.01, and the 2022 p-value on its own at most 0.20, so two rising "
          "years cannot carry it. The controls go through the same rule.\n"]
    rows = []
    for name, g in (("Consensus specs", real), ("Control: coin-flip consensus", ctrl)):
        rows.append([name, str(g.height), str(int(g["robust"].sum())), str(int(g["skill"].sum())), str(int(g["passes"].sum())), num(P_SKILL * g.height, 1)])
    for name, g in (("Bare member rules, six timeframes", members), ("Control: weekday rule and one coin flip", census_ctrl)):
        rows.append([name, str(g.height), str(int(g["robust"].sum())), str(int(g["skill"].sum())), str(int(g["passes"].sum())), num(P_SKILL * g.height, 1)])
    L += [table(["Group", "Specs", "Robust", "Skill", "Pass both", "Skill passes expected by luck, at most"], rows), ""]
    vp = real.filter(pl.col("passes"))["spec"].to_list()
    mp = members.filter(pl.col("passes")).sort("cadence")["spec"].to_list()
    if vp:
        L += ["Consensus specs that pass:\n", passers_table(w, vp), ""]
    if mp:
        L += ["Bare rules that pass (the same rule applied to the members of the vote run):\n", passers_table(w, mp), ""]
    return "\n".join(L)


def clock_section() -> str:
    got = clock_pairs()
    if got is None:
        return ""
    decl, pairs, w = got
    L = ["## A slow rule on a fast clock\n",
         "In the second pass a rule's lookback shrank with its timeframe: SMA(10, 50) looks back four hours on 5m bars and eight days "
         "on 4h bars. Here the lookback is held equal in clock time and only the decision clock changes: the 4h rule SMA(10, 50) "
         "becomes SMA(160, 800) on 15m bars. The fast-clock rule can act up to one slow bar sooner, and it can also flip back and "
         "forth around its threshold. The *twin* cannot leave within one slow bar of entering nor re-enter within one slow bar of "
         "leaving, so what it keeps is the earlier action without the churn. Declared in `config/static_clock_v1.yaml`.\n",
         "Each fast-clock cell is paired with the slow-clock textbook cell of the same setting. Medians over the rules whose "
         "fast-clock form is the same rule (average crosses, rate of change, channels and the like). *Change in wealth* is the log "
         "of fast over slow, after costs; +0.10 is about 10% more.\n"]
    for group, title in (("equivalent", None), ("bar_range", "Rules measured against one bar's range (reported apart)"),
                         ("fixed_level", "Oscillators with fixed levels (reported apart)")):
        eff = clock_effects(pairs, group)
        if not eff.height:
            continue
        rows = []
        for r in eff.iter_rows(named=True):
            rows.append([tf(r["slow"]), tf(r["fast"]), "x" + str(r["ratio"]), "bare" if r["form"] == "bare" else "twin", str(r["rules"]),
                         _three(r, "trips_ratio", lambda x: num(x, 1)), _three(r, "d_logw", _signed), _three(r, "better", pc),
                         _three(r, "d_aft", lambda x: bp(x, 1)), "**pays**" if r["pays"] else "no"])
        if title:
            L += [f"### {title}\n"]
        L += [table(["Slow clock", "Fast clock", "Lengths", "Form", "Rules", "Round trips, fast over slow (20 / 21 / 22)",
                     "Change in wealth (20 / 21 / 22)", "Rules better on the fast clock (20 / 21 / 22)",
                     "Change in what timing can afford, bp a side (20 / 21 / 22)", "Faster clock pays"], rows), ""]
    ok = pairs.filter(pl.col("ok"))
    same = float(ok["same_coins"].mean()) if ok.height else float("nan")
    L += [f"Pairs scored on the same coins in every year: {pc(same)} of {ok.height}.\n"]
    return "\n".join(L)


def gates_section(path: str, title: str, intro: str, verdict: bool = True) -> str:
    got = gate_pairs(path)
    if got is None:
        return ""
    decl, pairs, w = got
    eff = gate_effects(pairs)
    L = [f"## {title}\n", intro,
         "*Timing value* is the log of the gated rule's book wealth over its placebo's: the same gate path moved round by half inside "
         "each year, so the time in the market is equal and only the timing differs. Positive means the gate was open at better "
         "times than a gate open equally long at other times. Medians over the rules.\n",
         gates_table(eff, verdict), ""]
    return "\n".join(L)


def slow_section() -> str:
    got = gate_pairs(SLOW)
    if got is None:
        return ""
    decl, pairs, w = got
    eff = gate_effects(pairs)
    L = ["## The 200-day average as a market switch\n",
         "The expectancy ledger showed that BTC closed below its 200-day average on every scored day of 2022. So three slow switches "
         "were declared afterwards (`config/static_state_slow_v1.yaml`): trade only while BTC is above its 200-day average "
         "(`btc200d`), only while the coin itself is (`self200d`), and only while at least half of the ten coins are "
         "(`breadth200d`). They were built after seeing that they avoid the one falling year in the data, so nothing below is "
         "a test. It is the price list: what each switch gave up in the rising years and what it saved in 2022.\n"]
    # how often each switch flipped
    from strategy import ledger
    uni = surface.Universe("klines", None, feed.ms("2019-01-01"), feed.ms("2023-01-01"))
    states = ledger.market_states(lambda inst: uni.get(inst, "time_1d"), list(decl["instruments"]))
    rows = []
    bounds = {y: (feed.ms(a), feed.ms(b)) for y, (a, b) in decl["periods"].items() if y in YEARS}

    def flips(ts, code):
        out = []
        for y in YEARS:
            a, b = bounds[y]
            c = code[(ts > a) & (ts <= b)]
            c = c[c >= 0]
            out.append(f"{pc(float((c == 1).mean())) if c.size else '-'} on, {int(np.abs(np.diff(c)).sum()) if c.size else 0} flips")
        return out

    rows.append(["BTC above its 200-day average"] + flips(*states["btc_trend"]))
    rows.append(["At least half the coins above theirs"] + flips(*states["breadth"]))
    per = [flips(*v["coin_trend"]) for k, v in states["per"].items() if k in decl["instruments"]]
    L += [table(["Switch", "2020", "2021", "2022 (from 15 January)"], rows), "",
          f"A coin against its own 200-day average flips more often; over the ten coins that is {len(per)} separate switches.\n",
          "Median over the rules of each timeframe. *Timing value* is reported as for every gate but carries no verdict here: where "
          "a switch is off all year its placebo is off all year too.\n",
          gates_table(eff, verdict=False), ""]
    return "\n".join(L)


def cash_note() -> str:
    got = load(VOTE)
    if got is None:
        return ""
    decl, cells, strat, rate = got
    s = strat.filter((pl.col("period") == "y2022") & ~pl.col("spec").str.starts_with("vote(") & (pl.col("family") != "control")
                     & (pl.col("rule") != sp.HOLD) & pl.col("eligible"))
    rows = []
    for c in decl["cadences"]:
        g = s.filter(pl.col("cadence") == c)
        tim = float(g["time_in_market"].median())
        rows.append([tf(c), pc(tim), pc(1.0 - tim), f"+{100 * 0.04 * (1.0 - tim) * 351 / 365:.1f}%"])
    return "\n".join(["### Cash is part of the result\n",
                      "A long-or-cash rule spends much of a falling year in cash. Every wealth figure in this tree counts cash at 0%. "
                      "As a disclosure only, at an assumed 4% a year on idle stablecoins, the median textbook rule of each timeframe would have "
                      "added this much over the scored part of 2022. No result or mark uses it.\n",
                      table(["Timeframe", "Median time in the market, 2022", "Time in cash", "Added by 4% on cash"], rows), ""])


# --------------------------------------------------------------------------
# the freeze for 2023
# --------------------------------------------------------------------------

def _frozen_gate_cells(path: str, bases: set[str], all_variants: bool = False) -> tuple[list[str], list[str]]:
    """(helping 'variant@timeframe' labels, layered spec ids): each helping
    variant on each given base of the same timeframe, if the pair is eligible."""
    got = gate_pairs(path)
    if got is None:
        return [], []
    _, pairs, _ = got
    eff = gate_effects(pairs)
    helping = {(r["cadence"], r["variant"]) for r in eff.iter_rows(named=True) if all_variants or r["helps"]}
    ids = [r["spec"] for r in pairs.iter_rows(named=True)
           if r["base"] in bases and (r["cadence"], r["variant"]) in helping and r["ok"]]
    return sorted(f"{v}@{tf(c)}" for c, v in helping), ids


def frozen_lists() -> dict:
    """Everything round three sends to the sealed year, by the declared rules,
    from 2020-2022 numbers only."""
    old = load_declaration(repo_root() / FREEZE_2022)[0]
    xs_old = load_declaration(repo_root() / XSECT_FREEZE)[0]
    settings = set(old["permutation_settings"])
    out: dict = {"counts": {}, "controls": {}}
    got = vote_table()
    if got is not None:
        decl, v, w = got
        bare = w.filter(~pl.col("spec").str.starts_with("vote(") & (pl.col("rule") != sp.HOLD))
        ctrl_pass = int(v.filter(pl.col("control"))["passes"].sum()) + int(bare.filter(pl.col("family") == "control")["passes"].sum())
        out["controls"] = {"consensus_of_coin_flips": int(v.filter(pl.col("control")).height),
                           "census_controls": int(bare.filter(pl.col("family") == "control").height), "passing": ctrl_pass}
        out["three_year_rule_consensus"] = v.filter(pl.col("passes") & ~pl.col("control"))["spec"].to_list() if ctrl_pass == 0 else []
        out["three_year_rule_bare"] = bare.filter(pl.col("passes") & (pl.col("family") != "control"))["spec"].to_list() if ctrl_pass == 0 else []
    got = clock_pairs()
    if got is not None:
        _, pairs, _ = got
        eff = clock_effects(pairs)
        paying = {(r["fast"], r["slow"]) for r in eff.iter_rows(named=True) if r["form"] == "twin" and r["pays"]}
        out["clock_paying_ratios"] = sorted(f"{tf(f)} for {tf(s)}" for f, s in paying)
        out["clock_twins"] = [r["spec"] for r in pairs.iter_rows(named=True)
                              if r["form"] == "twin" and r["group"] == "equivalent" and (r["fast"], r["slow"]) in paying and r["passes"]]
    out["state_helping"], out["state_layers"] = _frozen_gate_cells(STATE, settings)
    out["state_xs_helping"], out["state_xs_layers"] = _frozen_gate_cells(STATE_XS, set(xs_old["frozen"]))
    _, out["slow_switch_layers"] = _frozen_gate_cells(SLOW, settings, all_variants=True)
    for k, v in out.items():
        if isinstance(v, list):
            out["counts"][k] = len(v)
    return out


SEALED_2023 = {     # name: (discovery declaration, what it carries)
    "carry": ("config/static_carry_v1.yaml", "the 2020 ranking: every census strategy, so the lists frozen on 2020 have a base rate"),
    "perm": ("config/static_sealed_2022_perm.yaml", "the settings grid: the 56 frozen textbook settings and their surfaces"),
    "layers": ("config/static_layers_v2.yaml", "the improvement layers: the 180 frozen layered strategies with their bases and placebos"),
    "xsect": ("config/static_xsect_v1.yaml", "the cross-sectional ranking rule: 52 frozen of 96"),
    "vote": (VOTE, "the consensus of rules, its members, and the controls"),
    "clock": (CLOCK, "the slow rules on fast clocks"),
    "state": (STATE, "breadth and own-average gates on every rule"),
    "state_xs": (STATE_XS, "the ranking rule behind the gates"),
    "state_slow": (SLOW, "the 200-day switches"),
}


def sealed_declarations() -> list[str]:
    """Write one declaration per discovery run for the sealed sitting on 2023:
    the same specs, scored on 2023 only. Returns the paths written."""
    paths = []
    for name, (src, what) in SEALED_2023.items():
        d, _ = load_declaration(repo_root() / src)
        out = {
            "id": f"static_sealed_2023_{name}", "declared_utc": time.strftime("%Y-%m-%d", time.gmtime()),
            "status": "DECLARED, NOT RUN. 2023 has not been fetched. This run waits for the owner's decision to spend the year.",
            "carries": what, "source": "klines", "source_note": "Venue klines, not pipeline gold.",
            "history_start": d["history_start"], "side": d.get("side", "long_flat"), "instruments": list(d["instruments"]),
            "cadences": list(d["cadences"]),
            "periods": {"y2023": ["2023-01-15", "2024-01-01"]}, "sealed_periods": ["y2023"], "embargo_days": 0,
            "eligibility": {"min_scored_bars_frac": 0.5, "min_instruments": 5}, "null": "all",
            "specs": {"same_as": src}, "freeze": FREEZE_2023,
            "marks": {"V1_profit": "book wealth above 1.0 over the scored part of 2023",
                      "V2_skill": "pooled shift-null p-value at most 0.10",
                      "V3_timing_pays": "the result before costs is above what holding made on the same bars for the same time in the market, by more than the costs paid",
                      "passed": "V2 and V3. V1 is reported and is not the mark: 2023 is expected to be a rising year, where profit is free for anything long."},
        }
        head = "\n".join([
            f"# THE SEALED YEAR 2023, part '{name}' -- {what}.",
            "#",
            "# Generated by `python -m strategy.round3 freeze`. The specs are exactly those of",
            f"# {src}; only the scored period differs. To be read ONCE, in one sitting with the",
            "# other static_sealed_2023_* declarations, after config/static_sealed_2023_freeze.yaml is",
            "# committed and after the owner agrees to spend 2023. Nothing after 2024-01-01 is loaded.",
            "", ""])
        path = repo_root() / "config" / f"static_sealed_2023_{name}.yaml"
        path.write_bytes((head + yaml.safe_dump(out, sort_keys=False, width=200, default_flow_style=None)).encode("utf-8"))
        paths.append(str(path.relative_to(repo_root())).replace("\\", "/"))
    return paths


def freeze() -> int:
    lists = frozen_lists()
    import hashlib
    sha = lambda p: hashlib.sha256((repo_root() / p).read_bytes()).hexdigest()
    out = {
        "id": "static_sealed_2023", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN, NOT READ. 2023 has not been fetched. The read waits for the owner's decision.",
        "rule": "Lists fixed from 2020, 2021 and 2022 numbers only, by the rules written in each declaration before its run. "
                "2023 is to be read once for all of them, in one sitting.",
        "second_clean_read": {
            "note": "Lists frozen BEFORE 2022 was read, unchanged. 2022 was their first clean read; 2023 is their second.",
            "files": {FREEZE_2022: sha(FREEZE_2022), XSECT_FREEZE: sha(XSECT_FREEZE)},
            "lists": ["carried_frozen_2020", "carried_validated_2020", "books_2020", "permutation_settings", "permutation_layers",
                      "timing_pays_fee", "frozen (cross-sectional)"],
        },
        "first_clean_read": {
            "note": "Lists fixed in round three, with all of 2020-2022 seen. 2023 is their first clean read.",
            "three_year_rule": "robust (wealth above 1.0 in two of three years and, in 2022, a result before costs above holding for the "
                               "same time in the market) and skill (Fisher over the three yearly p-values at most 0.01 and the 2022 "
                               "p-value at most 0.20)",
            "controls_through_the_rule": lists["controls"],
        },
        "not_carried": ["the rolling selector (it lost to a six-month ranking in 2020-21 and again in 2022)"],
        "counts": lists["counts"],
        "state_helping_variants": lists.get("state_helping", []), "state_xs_helping_variants": lists.get("state_xs_helping", []),
        "clock_paying_ratios": lists.get("clock_paying_ratios", []),
    }
    for k in ("three_year_rule_consensus", "three_year_rule_bare", "clock_twins", "state_layers", "state_xs_layers", "slow_switch_layers"):
        out[k] = lists.get(k, [])
    out["slow_switch_note"] = ("Built after seeing that BTC was below its 200-day average through scored 2022. A pre-registered "
                               "hypothesis, not a validated list.")
    path = repo_root() / FREEZE_2023
    path.write_bytes(yaml.safe_dump(out, sort_keys=False, width=200).encode("utf-8"))
    print(f"wrote {path}: {out['counts']}")
    for p in sealed_declarations():
        print("wrote", p)
    # the first-read lists as a book the replay and the live paper loop can run now, as a forward test
    by_id: dict[str, sp.Spec] = {}
    for src in (VOTE, CLOCK, STATE, STATE_XS, SLOW):
        d, _ = load_declaration(repo_root() / src)
        by_id.update({s.id: s for s in surface.specs_of(d)})
    keys = ("three_year_rule_consensus", "three_year_rule_bare", "clock_twins", "state_layers", "state_xs_layers", "slow_switch_layers")
    ids = list(dict.fromkeys(i for k in keys for i in out[k]))
    specs = [by_id[i].to_dict() for i in ids]
    longest = max([3000] + [int(v) * 2 for s in specs for v in s.get("params", {}).values() if isinstance(v, int) and not isinstance(v, bool)])
    book = {"id": "frozen_v3", "declared_utc": out["frozen_utc"][:10], "market": "crypto", "side": "long_flat", "capital": 10000,
            "history_bars": longest, "instruments": list(load_declaration(repo_root() / VOTE)[0]["instruments"]), "strategies": specs}
    head = "\n".join([
        "# FROZEN BOOK, round three -- the strategies fixed for a first clean read on 2023, as a book.",
        "#",
        "# Generated by `python -m strategy.round3 freeze` from config/static_sealed_2023_freeze.yaml.",
        "# Listed before 2023 was read and not pruned by it, so paper trading this book is a forward",
        "# test of the whole list.",
        "#",
        "#   python -m strategy.paper live --book config/paper_book_frozen_v3.yaml --loop",
        "", ""])
    bpath = repo_root() / "config" / "paper_book_frozen_v3.yaml"
    bpath.write_bytes((head + yaml.safe_dump(book, sort_keys=False, width=200, default_flow_style=None)).encode("utf-8"))
    print(f"wrote {bpath}: {len(specs)} strategies, history_bars {longest}")
    return 0


# --------------------------------------------------------------------------
# other coins
# --------------------------------------------------------------------------

WIDER = "config/static_wider_v1.yaml"
WIDER_NAMES = {"settings": "Frozen settings (before 2022)", "layers": "Frozen layered strategies (before 2022)",
               "three_year_bare": "Three-year passers, bare rules", "three_year_consensus": "Three-year passers, consensus"}


def wider_section() -> str:
    got = load(WIDER)
    if got is None:
        return ""
    decl, cells, strat, rate = got
    w = marks(wide(strat, cells, rate), int(decl["eligibility"]["min_round_trips"]))
    base = w.filter(~pl.col("layered") & (pl.col("rule") != sp.HOLD) & ~pl.col("spec").str.starts_with("vote(") & pl.col("eligible"))
    real, ctrl = base.filter(pl.col("family") != "control"), base.filter(pl.col("family") == "control")
    groups = [("Every textbook rule", real), ("Controls", ctrl)]
    for name, ids in decl["lists"].items():
        groups.append((WIDER_NAMES.get(name, name), w.filter(pl.col("spec").is_in(ids) & pl.col("eligible"))))
    L = ["## The frozen lists on thirty other coins\n",
         "Every list in this tree was chosen on ten coins that move largely together. Here the frozen strategies run, spec for "
         f"spec, on {len(decl['instruments'])} other coins over the same three years: the largest Binance USDT pairs of late 2019 outside "
         "the ten, as knowable on 1 January 2020, including pairs that have since left the venue. The years are seen years; the "
         "coins are not. Declared in `config/static_wider_v1.yaml`. 15m to 4h.\n"]
    hold = strat.filter(pl.col("spec").str.starts_with("hold()|")).group_by("period").agg(pl.col("bh_book_wealth").median())
    hw = {r["period"]: r["bh_book_wealth"] for r in hold.iter_rows(named=True)}
    L += ["Holding the coins, equal weight: " + ", ".join(f"{SHORT[y]} {num(hw.get(y))}" for y in YEARS) + ".\n"]
    rows = []
    for name, g in groups:
        if not g.height:
            continue
        row = [name, str(g.height)]
        for y in YEARS:
            row += [num(float(g["book_wealth_" + y].median())), pc(float((g["book_wealth_" + y] > 1.0).mean())),
                    pc(float((g["p_pooled_" + y] <= 0.10).mean())), pc(float((g["excess_" + y] > 0).mean()))]
        row.append(f"{int(g['passes'].sum())} ({pc(float(g['passes'].mean()))})")
        rows.append(row)
    head = ["List", "Strategies"]
    for y in YEARS:
        head += [f"{SHORT[y]} median wealth", f"{SHORT[y]} above 1.0", f"{SHORT[y]} timing skill (10% by luck)", f"{SHORT[y]} beat holding for the same time in"]
    L += [table(head + ["Pass the three-year rule"], rows), ""]
    # the three-year passers of the ten coins, one by one
    ids = list(decl["lists"].get("three_year_consensus", [])) + list(decl["lists"].get("three_year_bare", []))
    ids = [i for i in ids if i in set(w["spec"].to_list())]
    if ids:
        L += ["The strategies that passed the three-year rule on the ten coins, on these coins:\n", passers_table(w, ids), ""]
    # top 15 against lower 15, from the per-coin results
    names = list(decl["instruments"])
    half = {c: ("top 15 by 2019 volume" if i < 15 else "lower 15") for i, c in enumerate(names)}
    c2 = cells.filter(pl.col("eligible") & pl.col("spec").is_in(real["spec"].to_list())).with_columns(
        pl.col("instrument").replace_strict(half, default="?").alias("half"))
    rows = []
    for h in ("top 15 by 2019 volume", "lower 15"):
        row = [h]
        for y in YEARS:
            g = c2.filter((pl.col("half") == h) & (pl.col("period") == y))
            row += [num(float(g["wealth"].median())) if g.height else "-", num(float(g["bh_wealth"].median())) if g.height else "-",
                    pc(float((g["p_shift"] <= 0.10).mean())) if g.height else "-"]
        rows.append(row)
    head = ["Coins"]
    for y in YEARS:
        head += [f"{SHORT[y]} median rule-coin wealth", f"{SHORT[y]} median holding", f"{SHORT[y]} timing skill, per coin"]
    L += ["Every textbook rule, coin by coin, by the coin's 2019 liquidity. The lower 15 traded thinly in 2019, so 12 basis points a "
          "side is optimistic for them.\n", table(head, rows), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# the first-read lists as books
# --------------------------------------------------------------------------

BOOK_NAMES = {"three_year_rule_consensus": "4h breakout consensus (2)", "three_year_rule_bare": "Bare rules passing the three-year rule",
              "clock_twins": "Clock twins", "state_layers": "Frozen settings behind a helping gate",
              "state_xs_layers": "Ranking rules behind a helping gate", "slow_switch_layers": "Frozen settings behind the 200-day switches"}
BOOK_RUNS = {"three_year_rule_consensus": VOTE, "three_year_rule_bare": VOTE, "clock_twins": CLOCK, "state_layers": STATE,
             "state_xs_layers": STATE_XS, "slow_switch_layers": SLOW}


def _book_stats(daily: pl.DataFrame, ids: list[str], bounds: dict) -> dict | None:
    """Equal-weight book of the given specs from their daily results: wealth
    and worst fall per year. Rebalanced to equal weight every day, not charged."""
    d = daily.filter(pl.col("spec").is_in(ids))
    if not d.height:
        return None
    b = d.group_by("day").agg(pl.col("ret").mean()).sort("day")
    day_ms = (b["day"].to_numpy().astype(np.int64) + 1) * 86_400_000          # the close stamp of that day
    r = b["ret"].to_numpy()
    out = {}
    for y, (a, e) in bounds.items():
        x = r[(day_ms > a) & (day_ms <= e)]
        eq = np.concatenate([[1.0], np.cumprod(1.0 + x)])
        out[y] = (float(eq[-1]), float(np.min(eq / np.maximum.accumulate(eq) - 1.0)))
    return out


def books_section() -> str:
    path = repo_root() / FREEZE_2023
    if not path.is_file():
        return ""
    f = yaml.safe_load(path.read_bytes())
    rows = []
    hold_row = None
    for key, name in BOOK_NAMES.items():
        ids = f.get(key) or []
        got = load(BOOK_RUNS[key])
        if not ids or got is None:
            continue
        decl, _, strat, _ = got
        daily = pl.read_parquet(run_dir(decl["id"]) / "daily.parquet")
        bounds = {y: (feed.ms(decl["periods"][y][0]), feed.ms(decl["periods"][y][1])) for y in YEARS}
        st = _book_stats(daily, ids, bounds)
        if st is None:
            continue
        rows.append([name, str(len(ids))] + [f"{num(st[y][0])} ({pc(st[y][1])})" for y in YEARS])
        if hold_row is None:
            h = strat.filter(pl.col("spec") == "hold()|time_4h")
            hw = {r["period"]: r for r in h.iter_rows(named=True)}
            if hw:
                hold_row = ["Holding the ten coins", "-"] + [f"{num(hw[y]['book_wealth'])} ({pc(hw[y]['book_max_dd'])})" if y in hw else "-" for y in YEARS]
    if not rows:
        return ""
    if hold_row:
        rows.append(hold_row)
    return "\n".join([
        "### The first-read lists as books, on the years already seen\n",
        "Each list as one equal-weight book of its strategies: wealth at the end of each year from 1.00, with the worst fall inside "
        "the year in brackets. The book is rebalanced to equal weight every day and that rebalancing is not charged. **These lists "
        "were chosen on these three years**, so the figures say what was chosen, not what to expect. 2022 is scored from 15 January.\n",
        table(["Book", "Strategies", "2020", "2021", "2022"], rows), ""])


# --------------------------------------------------------------------------
# the document
# --------------------------------------------------------------------------

def freeze_section() -> str:
    path = repo_root() / FREEZE_2023
    if not path.is_file():
        return ""
    f = yaml.safe_load(path.read_bytes())
    c = f["counts"]
    rows = [["Consensus specs passing the three-year rule", str(c.get("three_year_rule_consensus", 0))],
            ["Bare rules passing the three-year rule", str(c.get("three_year_rule_bare", 0))],
            ["Clock twins (fast clock for a slow rule), where a ratio paid", str(c.get("clock_twins", 0))],
            ["Frozen settings behind a market-state gate that helped", str(c.get("state_layers", 0))],
            ["Frozen ranking rules behind a gate that helped", str(c.get("state_xs_layers", 0))],
            ["Frozen settings behind each 200-day switch (hypothesis)", str(c.get("slow_switch_layers", 0))]]
    L = ["## What is frozen for 2023, and what has not been done\n",
         f"**2023 has not been fetched or read.** The lists are fixed in `{FREEZE_2023}` and the runs are declared in "
         "`config/static_sealed_2023_*.yaml`. Reading the year spends it, cannot be undone, and is the owner's decision.\n",
         "Lists frozen before 2022 was read go again, unchanged: 2022 was their first clean read and 2023 would be their second. "
         "The lists below were fixed in this round, with 2020 to 2022 all seen, and 2023 would be their first clean read.\n",
         table(["Fixed in round three", "Strategies"], rows), "",
         "Gates that passed the three-year timing-value rule: rules "
         + (", ".join(f["state_helping_variants"]) or "none") + "; ranking rules " + (", ".join(f["state_xs_helping_variants"]) or "none") + ".\n",
         "Marks for 2023, written now: timing skill (shift-test p at most 0.10) and timing that pays its own costs against holding for "
         "the same time in the market. Profit is reported and is not a mark, because 2023 is expected to be a rising year and profit "
         "is free for anything long.\n",
         "The same first-read lists are a book that can be paper traded now as a forward test: `config/paper_book_frozen_v3.yaml`.\n"]
    return "\n".join(L)


def report(out_path: str) -> int:
    head_path = repo_root() / "docs" / "STRATEGY_STATIC_V3_HEAD.md"
    head = head_path.read_bytes().decode("utf-8").rstrip("\n") + "\n" if head_path.is_file() else "# Static layer, round three\n"
    state_intro = ("Breadth is the share of the ten coins above their own average: the cross-coin form of the one gate that kept timing "
                   "value in 2022 (the coin's own 200-bar average, `self200`). Each gate is put on every textbook rule and judged as "
                   "the second pass judged gates. `breadth200` reads 200 bars of the rule's own timeframe, `breadth_d50` reads 50 daily "
                   "bars, and `self200_breadth` keeps `self200` real in its placebo, so its timing value is what breadth adds to "
                   "`self200`. Declared in `config/static_state_v1.yaml`.\n")
    xs_intro = ("The ranking rule (hold the coins that rose most) was the only family whose timing skill stayed above the luck rate in "
                "2022, and it still lost money. Here its 96 specs stand behind the same gates. Declared in "
                "`config/static_state_xs_v1.yaml`.\n")
    parts = [head, ledger_section(), cash_note(), vote_section(), clock_section(),
             gates_section(STATE, "Market-state gates on every rule", state_intro),
             gates_section(STATE_XS, "The ranking rule behind the gates", xs_intro),
             slow_section(), wider_section(), freeze_section(), books_section()]
    text = "\n".join(p for p in parts if p).rstrip("\n") + "\n"
    path = repo_root() / out_path
    path.write_bytes(text.encode("utf-8"))
    print(f"wrote {path}: {len(text.splitlines())} lines")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="write the results document from the finished runs")
    rp.add_argument("--out", default="docs/STRATEGY_STATIC_V3.md")
    sub.add_parser("freeze", help="write the freeze file, the sealed declarations and the frozen book for 2023 (reads no 2023 data)")
    args = ap.parse_args(argv)
    return report(args.out) if args.cmd == "report" else freeze()


if __name__ == "__main__":
    raise SystemExit(main())
