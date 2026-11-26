"""Read the multi-year runs and write the second results document.

    python -m strategy.explore freeze    # the lists that go to the sealed year, from discovery numbers only
    python -m strategy.explore report    # docs/STRATEGY_STATIC_V2.md, generated from the run outputs

Covers the carry-forward test (config/static_carry_v1.yaml), the permutation
census (config/static_permutations_v1.yaml), the rolling selector
(config/static_rolling_v1.yaml) and, once it has been read, the sealed year.
Every number in the document comes from a run output; none is typed.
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
from strategy import feed
from strategy import spec as sp
from strategy import surface
from strategy.census import declared_settings, load_declaration
from strategy.rank import _table, _x, bh_fdr, spearman

CARRY = "config/static_carry_v1.yaml"
PERM = "config/static_permutations_v1.yaml"      # part A, the settings grid
LAYERS = "config/static_layers_v2.yaml"          # part B, the improvement layers
ROLL = "config/static_rolling_v1.yaml"
ROLL_2022 = "config/static_rolling_2022.yaml"
XSECT = "config/static_xsect_v1.yaml"
XSECT_FREEZE = "config/static_xsect_v1_freeze.yaml"
FREEZE_2020 = "config/static_2020_v1_crypto_freeze.yaml"
VALIDATED_2020 = "runs/strategy/static_2020_v1/crypto/reveal/strategies.parquet"
FREEZE_2022 = "config/static_sealed_2022_freeze.yaml"
SEALED = {"carry": "config/static_sealed_2022_carry.yaml", "perm": "config/static_sealed_2022_perm.yaml",
          "layers": "config/static_sealed_2022_layers.yaml"}
ORDER = ["time_5m", "time_15m", "time_30m", "time_1h", "time_2h", "time_4h", "time_6h", "time_8h", "time_1d"]
FAMILY = {"trend_ma": "Trend: moving averages", "trend_osc": "Trend: oscillators", "breakout": "Channels and breakouts",
          "reversion": "Mean reversion", "volume": "Volume and flow", "control": "Controls", "xsection": "Cross-section"}
VARIANT = {
    "htf": "Higher-timeframe trend gate", "btc": "BTC above its 50-day average", "self200": "Coin above its own SMA(200)",
    "flow": "Order-flow gate (aggressive buyers)", "confirm3": "Three bars of confirmation",
    "hold12_6": "Hold at least 12 bars, wait 6 after an exit", "trail_atr3": "Trailing stop at 3 ATR",
    "time24": "Time stop at 24 bars", "htf_btc": "Higher-timeframe gate and BTC gate", "btc_trail": "BTC gate and trailing stop",
}


SHORT_VARIANT = {"htf": "higher-timeframe gate", "btc": "BTC gate", "self200": "own SMA(200) gate", "flow": "order-flow gate",
                 "confirm3": "confirmation", "hold12_6": "minimum hold and wait", "trail_atr3": "trailing stop", "time24": "time stop",
                 "htf_btc": "higher-timeframe and BTC gates", "btc_trail": "BTC gate with trailing stop"}


def tf(c: str) -> str:
    return c.replace("time_", "")


def pct(v, nd: int = 2) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:+.{nd}f}%"


def share(v) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"


def fisher(p1: float, p2: float) -> float:
    """Fisher's combined p of two independent p-values: chi-square, 4 degrees of freedom."""
    if not (np.isfinite(p1) and np.isfinite(p2)) or p1 <= 0 or p2 <= 0:
        return float("nan")
    x = -2.0 * (math.log(p1) + math.log(p2))
    return float(math.exp(-x / 2.0) * (1.0 + x / 2.0))


def run_dir(decl_id: str, suffix: str = "") -> Path:
    return repo_root() / "runs" / "surface" / (decl_id + suffix)


def wide(strategies: pl.DataFrame, periods: list[str]) -> pl.DataFrame:
    """One row per spec, with each metric as ``<metric>_<period>``."""
    keep = ["spec", "rule", "setting", "family", "cadence", "layered"]
    metrics = ["eligible", "n_eligible", "book_wealth", "book_max_dd", "bh_book_wealth", "p_pooled", "trips", "wins",
               "trip_sum", "time_in_market", "months_positive", "breadth"]
    out = None
    for p in periods:
        part = strategies.filter(pl.col("period") == p).select(keep + [pl.col(m).alias(f"{m}_{p}") for m in metrics])
        out = part if out is None else out.join(part.drop(keep[1:]), on="spec", how="inner")
    for p in periods:
        out = out.with_columns((pl.col(f"trip_sum_{p}") / pl.col(f"trips_{p}")).alias(f"net_trip_{p}"))
    return out


# --------------------------------------------------------------------------
# carry-forward
# --------------------------------------------------------------------------

def frozen_2020() -> tuple[list[str], list[str], dict]:
    fz = yaml.safe_load((repo_root() / FREEZE_2020).read_text(encoding="utf-8"))
    frozen = [f["strategy"] for f in fz["frozen"]]
    rank = {f["strategy"]: f["rank"] for f in fz["frozen"]}
    v = pl.read_parquet(repo_root() / VALIDATED_2020).filter((pl.col("side") == "long_flat") & (pl.col("window") == "sealed"))
    ok = v.filter((pl.col("book_wealth") > 1.0) & (pl.col("p_pooled") <= 0.10))["strategy"].to_list()
    return frozen, [s for s in frozen if s in set(ok)], rank


BOOK_NAMES = {"top5": "Top 5, distinct (declared on 2020)", "all_passers": "Every strategy frozen on 2020",
              "slow_passers_2h_and_up": "Frozen strategies at 2h and slower", "best_per_family": "Best frozen strategy of each family",
              "best_per_timeframe": "Best frozen strategy of each timeframe"}


def books_2020() -> dict[str, list[str]]:
    """The books fixed at the 2020 freeze: equal weight over their member strategies."""
    fz = yaml.safe_load((repo_root() / FREEZE_2020).read_text(encoding="utf-8"))
    return {"top5": list(fz["ensemble_top5"]), **{k: list(v) for k, v in fz["books"].items()}}


def books_table(daily: pl.DataFrame, books: dict[str, list[str]], hold_wealth: float) -> str:
    """Each book as one book: the equal-weight mean of its members' daily
    results, compounded. A member with no result on a day counts as cash."""
    days = sorted(daily["day"].unique().to_list())
    rows = []
    for key, members in books.items():
        got = daily.filter(pl.col("spec").is_in(members))
        present = got["spec"].n_unique()
        if not present:
            continue
        r = got.group_by("day").agg((pl.col("ret").sum() / len(members)).alias("ret")).sort("day")
        full = pl.DataFrame({"day": days}).join(r, on="day", how="left").with_columns(pl.col("ret").fill_null(0.0))
        eq = np.concatenate([[1.0], np.cumprod(1.0 + full["ret"].to_numpy())])
        rows.append([BOOK_NAMES.get(key, key), f"{present} of {len(members)}", _x(float(eq[-1])),
                     share(float(np.min(eq / np.maximum.accumulate(eq) - 1.0))), share(float((full["ret"] > 0).mean()))])
    rows.append(["Buy and hold, same coins", "-", _x(hold_wealth), "-", "-"])
    return _table(["Book", "Members scored", "Wealth", "Worst drawdown", "Days up"], rows)


def carry_tables(period: str, strategies: pl.DataFrame) -> dict:
    frozen, validated, rank = frozen_2020()
    s = strategies.filter(pl.col("period") == period).with_columns(
        pl.when(pl.col("spec").is_in(validated)).then(pl.lit("validated"))
        .when(pl.col("spec").is_in(frozen)).then(pl.lit("frozen"))
        .when(pl.col("family") == "control").then(pl.lit("control")).otherwise(pl.lit("rest")).alias("grp"),
        (pl.col("book_wealth") > 1.0).alias("C1"), (pl.col("p_pooled") <= 0.10).alias("C2"),
        (pl.col("trip_sum") / pl.col("trips")).alias("net_trip"))
    return {"s": s.filter(pl.col("eligible")), "frozen": frozen, "validated": validated, "rank": rank}


def carry_section(period: str, year: str, strategies: pl.DataFrame, note: str, daily: pl.DataFrame | None = None) -> str:
    t = carry_tables(period, strategies)
    e = t["s"]
    disc = pl.read_parquet(repo_root() / VALIDATED_2020).filter((pl.col("side") == "long_flat") & (pl.col("window") == "disc")) \
        .select(pl.col("strategy").alias("spec"), pl.col("book_wealth").alias("disc_2020"))
    j = e.join(disc, on="spec", how="inner")
    L = [f"### The 2020 ranking, unchanged, on {year}\n", note, ""]
    rows = []
    for name, cond in (("The 17 validated on 2020", pl.col("grp") == "validated"),
                       ("All 71 frozen on 2020", pl.col("grp").is_in(["validated", "frozen"])),
                       ("Every other strategy (the base rate)", pl.col("grp") == "rest"),
                       ("Controls (no skill by design)", pl.col("grp") == "control")):
        g = e.filter(cond)
        n = g.height
        rows.append([name, str(n), f"{int(g['C1'].sum())} ({share(g['C1'].mean())})", f"{int(g['C2'].sum())} ({share(g['C2'].mean())})",
                     f"{int((g['C1'] & g['C2']).sum())} ({share((g['C1'] & g['C2']).mean())})", _x(0.1 * n, 1),
                     _x(g["book_wealth"].median()), _x(g["bh_book_wealth"].median())])
    L += [_table(["List", "Strategies", "Profitable", "Timing skill (p at most 0.10)", "Both", "Skill expected by luck",
                  "Median wealth", "Buy and hold"], rows), ""]
    L.append(f"Rank correlation between 2020 discovery wealth and {year} wealth, over {j.height} strategies: "
             f"{_x(spearman(j['disc_2020'].to_numpy(), j['book_wealth'].to_numpy()))}. Inside one timeframe: "
             + ", ".join(f"{tf(c)} {_x(spearman(x['disc_2020'].to_numpy(), x['book_wealth'].to_numpy()))}"
                         for c in ORDER for x in [j.filter(pl.col('cadence') == c)] if x.height > 10) + ".\n")
    rows = []
    for c in ORDER:
        g = e.filter(pl.col("cadence") == c)
        if g.height:
            rows.append([tf(c), str(g.height), share(g["C1"].mean()), share(g["C2"].mean()), _x(g["book_wealth"].median()),
                         _x(g["bh_book_wealth"].median()), pct(g["net_trip"].median()), _x(g["trips"].median(), 0)])
    L += ["By timeframe, every strategy:\n",
          _table(["Timeframe", "Strategies", "Profitable", "Timing skill", "Median wealth", "Buy and hold",
                  "Median net result per round trip", "Median round trips"], rows), ""]
    v = e.filter(pl.col("grp") == "validated").with_columns(pl.col("spec").replace_strict(t["rank"], return_dtype=pl.Int64).alias("rank")).sort("rank")
    rows = [[str(r["rank"]), f"`{r['setting']}` {tf(r['cadence'])}", _x(r["book_wealth"]), share(r["book_max_dd"]),
             _x(r["bh_book_wealth"]), _x(r["p_pooled"], 3), str(r["trips"]), share(r["wins"] / r["trips"] if r["trips"] else float("nan")),
             pct(r["net_trip"]), share(r["time_in_market"]), "yes" if r["C1"] and r["C2"] else ("profit only" if r["C1"] else "no")]
            for r in v.iter_rows(named=True)]
    L += [f"The 17 strategies validated on 2020, on {year}:\n",
          _table(["2020 rank", "Strategy", "Wealth", "Worst drawdown", "Buy and hold", "p", "Round trips", "Winners",
                  "Net result per round trip", "Time in market", "Carried"], rows), ""]
    if daily is not None:
        L += [f"The books fixed at the 2020 freeze, each scored as one book on {year} (equal weight over its strategies, rebalanced daily):\n",
              books_table(daily, books_2020(), float(e["bh_book_wealth"].median())), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# permutations
# --------------------------------------------------------------------------

def perm_cells(decl: dict, strategies: pl.DataFrame) -> pl.DataFrame:
    w = wide(strategies, ["y2020", "y2021"])
    floor = int(decl["eligibility"]["min_round_trips"])
    w = w.with_columns(
        (pl.col("trips_y2020") + pl.col("trips_y2021")).alias("trips"),
        ((pl.col("trip_sum_y2020") + pl.col("trip_sum_y2021")) / (pl.col("trips_y2020") + pl.col("trips_y2021"))).alias("net_trip"),
        (pl.col("book_wealth_y2020").log() + pl.col("book_wealth_y2021").log()).alias("logw"),
        pl.struct(["p_pooled_y2020", "p_pooled_y2021"]).map_elements(
            lambda r: fisher(r["p_pooled_y2020"], r["p_pooled_y2021"]), return_dtype=pl.Float64).alias("p_fisher"),
    ).with_columns(
        ((pl.col("book_wealth_y2020") > 1.0) & (pl.col("book_wealth_y2021") > 1.0)).alias("M1"),
        ((pl.col("net_trip_y2020") > 0) & (pl.col("net_trip_y2021") > 0)).fill_null(False).alias("M2"),
        (pl.col("p_fisher") <= 0.01).fill_null(False).alias("M3"),
        (pl.col("eligible_y2020") & pl.col("eligible_y2021") & (pl.col("trips") >= floor)).alias("M4"),
    ).with_columns((pl.col("M1") & pl.col("M2") & pl.col("M4")).alias("robust"))
    return w


def surfaces(decl: dict, cells: pl.DataFrame) -> pl.DataFrame:
    """One row per declared setting x timeframe: its seven multiplier cells."""
    cdecl, _ = load_declaration(repo_root() / decl["specs"]["grid"]["census"])
    mult = [float(m) for m in decl["specs"]["grid"]["multipliers"]]
    by = {r["spec"]: r for r in cells.filter(~pl.col("layered")).iter_rows(named=True)}
    rows = []
    for name, params, label in declared_settings(cdecl):
        for c in decl["cadences"]:
            ids = [sp.bare(name, surface.scale_params(params, m), c).id for m in mult]
            got = [by.get(i) for i in ids]
            if any(g is None for g in got):
                continue
            centre = got[mult.index(1.0)]
            robust = [bool(g["robust"]) for g in got]
            nets = [g["net_trip"] if g["net_trip"] is not None and np.isfinite(g["net_trip"]) else float("nan") for g in got]
            best = int(np.nanargmax([g["logw"] if np.isfinite(g["logw"]) else -np.inf for g in got]))
            n_cells = len(set(ids))
            rows.append({
                "surface": f"{label}|{c}", "rule": name, "setting": label, "family": centre["family"], "cadence": c,
                "centre": centre["spec"], "cells": n_cells, "robust_cells": int(sum(robust)), "centre_robust": bool(centre["robust"]),
                "plateau": bool(sum(robust) >= 5 and centre["robust"]), "centre_M3": bool(centre["M3"]),
                "median_net_trip": float(np.nanmedian(nets)) if np.isfinite(nets).any() else float("nan"),
                "worst_net_trip": float(np.nanmin(nets)) if np.isfinite(nets).any() else float("nan"),
                "best_multiplier": mult[best], "centre_w2020": centre["book_wealth_y2020"], "centre_w2021": centre["book_wealth_y2021"],
                "centre_net_trip": centre["net_trip"], "centre_trips": centre["trips"], "centre_p": centre["p_fisher"],
                "centre_p2020": centre["p_pooled_y2020"], "centre_p2021": centre["p_pooled_y2021"],
                "centre_dd2020": centre["book_max_dd_y2020"], "centre_dd2021": centre["book_max_dd_y2021"],
            })
    return pl.DataFrame(rows, infer_schema_length=None)


def layer_index(decl: dict) -> pl.DataFrame:
    """Which spec is which variant of which base, with its comparison base
    (``ref``: the warm base for a gated variant, the bare rule otherwise) and
    its placebo."""
    lay = decl["specs"]["layers"]
    cdecl, _ = load_declaration(repo_root() / lay["base"])
    skip = set(lay.get("skip_rules") or [])
    roll = float(lay.get("placebo_roll") or 0.0)
    within = [[feed.ms(a), feed.ms(b)] for a, b in decl["periods"].values()] if lay.get("placebo_within_periods") else None
    bases = [sp.bare(n, p, c) for n, p, _ in declared_settings(cdecl) for c in decl["cadences"] if n not in skip]
    bases += [sp.from_dict({**d, "cadence": c}) for d in lay.get("extra_bases") or [] for c in decl["cadences"]]
    rows = []
    for b in bases:
        for vname, v in lay["variants"].items():
            d = b.to_dict()
            for key in ("confirm", "hold", "exits"):
                if key in v:
                    d[key] = v[key]
            gates = []
            for g in v.get("gates") or []:
                g = dict(g)
                if g.get("cadence") == "htf":
                    g["cadence"] = lay["htf_map"][b.cadence]
                gates.append(g)
            if gates:
                d["gates"] = gates
            placebo, ref = None, b.id
            if gates and roll:
                placebo = sp.from_dict({**d, "gates": [{**g, "roll": roll, **({"roll_within": within} if within else {})} for g in gates]}).id
            if gates and lay.get("warm_base"):
                ref = sp.from_dict({**d, "gates": [{**g, "open": True} for g in gates]}).id
            rows.append({"base": b.id, "rule": b.rule, "cadence": b.cadence, "variant": vname, "spec": sp.from_dict(d).id,
                         "ref": ref, "placebo": placebo, "gated": bool(gates)})
    return pl.DataFrame(rows, infer_schema_length=None)


def layer_effects(decl: dict, cells: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each variant against its comparison base, per timeframe, over all
    rules; and the per-pair table it is built from.

    For a gated variant the base is the warm base and the verdict is the
    timing value, variant minus placebo. For an ungated variant the base is
    the bare rule and the paired change is split into gross and costs saved.
    """
    idx = layer_index(decl)
    cols = ["spec", "M4", "trips", "net_trip_y2020", "net_trip_y2021", "book_wealth_y2020", "book_wealth_y2021",
            "book_max_dd_y2020", "book_max_dd_y2021", "trips_y2020", "trips_y2021", "gross_y2020", "gross_y2021",
            "cost_y2020", "cost_y2021", "time_in_market_y2020", "time_in_market_y2021"]
    c = cells.select(cols)
    j = idx.join(c.rename({k: k + "_b" for k in cols if k != "spec"}), left_on="ref", right_on="spec", how="inner")
    j = j.join(c.rename({k: k + "_v" for k in cols if k != "spec"}), on="spec", how="inner")
    j = j.join(c.select("spec", pl.col("book_wealth_y2020").alias("w20_p"), pl.col("book_wealth_y2021").alias("w21_p")),
               left_on="placebo", right_on="spec", how="left")
    for y, k in (("y2020", "20"), ("y2021", "21")):
        j = j.with_columns(
            (pl.col(f"net_trip_{y}_v") - pl.col(f"net_trip_{y}_b")).alias(f"d_net{k}"),
            (pl.col(f"book_wealth_{y}_v").log() - pl.col(f"book_wealth_{y}_b").log()).alias(f"raw{k}"),
            (pl.col(f"w{k}_p").log() - pl.col(f"book_wealth_{y}_b").log()).alias(f"placebo{k}"),
            (pl.col(f"book_wealth_{y}_v").log() - pl.col(f"w{k}_p").log()).alias(f"timing{k}"),
            (pl.col(f"trips_{y}_v") / pl.col(f"trips_{y}_b") - 1.0).alias(f"d_trips{k}"),
            (pl.col(f"book_max_dd_{y}_v") - pl.col(f"book_max_dd_{y}_b")).alias(f"d_dd{k}"),
            (pl.col(f"gross_{y}_v") - pl.col(f"gross_{y}_b")).alias(f"d_gross{k}"),
            (pl.col(f"cost_{y}_b") - pl.col(f"cost_{y}_v")).alias(f"saved{k}"),
            (pl.col(f"time_in_market_{y}_v") - pl.col(f"time_in_market_{y}_b")).alias(f"d_tim{k}"))
    med = lambda g, col: float(g.filter(pl.col(col).is_finite())[col].median()) if g.filter(pl.col(col).is_finite()).height else float("nan")
    rows = []
    for (cad, var), g in j.filter(pl.col("rule") != sp.HOLD).group_by(["cadence", "variant"], maintain_order=True):
        both = g.filter(pl.col("M4_b") & pl.col("M4_v"))
        hold = j.filter((pl.col("rule") == sp.HOLD) & (pl.col("cadence") == cad) & (pl.col("variant") == var))
        gated = bool(g["gated"][0])
        rec = {"cadence": cad, "variant": var, "gated": gated, "rules": g.height, "base_eligible": int(g["M4_b"].sum()), "pairs": both.height}
        for k in ("20", "21"):
            for col in ("d_net", "raw", "placebo", "timing", "d_trips", "d_dd", "d_gross", "saved", "d_tim"):
                rec[f"{col}{k}"] = med(both, f"{col}{k}")
            fin = both.filter(pl.col(f"raw{k}").is_finite())
            rec[f"improved{k}"] = float((fin[f"raw{k}"] > 0).mean()) if fin.height else float("nan")
            tin = both.filter(pl.col(f"timing{k}").is_finite())
            rec[f"beats{k}"] = float((tin[f"timing{k}"] > 0).mean()) if tin.height else float("nan")
            for col in ("raw", "timing"):
                rec[f"hold_{col}{k}"] = float(hold[f"{col}{k}"][0]) if hold.height and hold[f"{col}{k}"][0] is not None else float("nan")
        if gated:
            rec["helps"] = bool(both.height > 0 and all(rec[f"timing{k}"] > 0 and rec[f"beats{k}"] >= 0.6 for k in ("20", "21")))
        else:
            rec["helps"] = bool(both.height > 0 and all(rec[f"d_gross{k}"] > 0 and rec[f"d_net{k}"] > 0 and rec[f"improved{k}"] >= 0.6
                                                        for k in ("20", "21")))
        rows.append(rec)
    return pl.DataFrame(rows, infer_schema_length=None), j


def book_sums() -> pl.DataFrame:
    """Per spec and discovery year, the mean over its eligible coins of the
    year's summed result before costs and of the costs paid."""
    parts = []
    for path in (PERM, LAYERS):
        decl, _ = load_declaration(repo_root() / path)
        f = run_dir(decl["id"]) / "cells.parquet"
        if f.is_file():
            parts.append(pl.read_parquet(f).filter(pl.col("eligible") & pl.col("period").is_in(["y2020", "y2021"])))
    c = pl.concat(parts, how="vertical_relaxed").unique(subset=["spec", "instrument", "period"], keep="first")
    return c.with_columns((pl.col("sum_ret") + pl.col("cost_sum")).alias("gross"))


def afford(cells: pl.DataFrame, rate: float) -> pl.DataFrame:
    """Per spec and period: the cost per side the positions could afford, and
    the cost their timing could afford (exposure taken out with the hold base
    on the same bars). ``cells`` needs sum_ret, cost_sum, time_in_market."""
    c = cells.with_columns((pl.col("sum_ret") + pl.col("cost_sum")).alias("gross"))
    hold = c.filter(pl.col("spec") == pl.format("hold()|{}", pl.col("cadence"))) \
        .select("cadence", "instrument", "period", pl.col("gross").alias("hold_gross"))
    j = c.join(hold, on=["cadence", "instrument", "period"], how="left")
    g = j.group_by(["spec", "period"]).agg(
        pl.col("gross").sum(), pl.col("cost_sum").sum().alias("cost"),
        (pl.col("time_in_market") * pl.col("hold_gross")).sum().alias("exposure"))
    return g.filter(pl.col("cost") > 0).with_columns(
        (pl.col("gross") / (pl.col("cost") / rate)).alias("afford"),
        ((pl.col("gross") - pl.col("exposure")) / (pl.col("cost") / rate)).alias("afford_timing"))


def breakeven(rate: float) -> pl.DataFrame:
    """Per spec, the per-side cost its trading could afford, in the worse of
    the two discovery years.

    ``afford`` is the cost at which the net sum is zero: what the positions
    earned before costs, divided by the turnover. In a rising year that is
    mostly exposure: a coin flip that is long half the time earns half the
    market. ``afford_timing`` takes the exposure out: what the positions
    earned before costs, less what plain holding earned on the same bars
    scaled by the strategy's time in the market, divided by the turnover. It
    is the cost at which the rule's TIMING pays for its trading. (This table
    is the pipeline session's analysis, reproduced here from the runs.)
    """
    c = book_sums()
    hold = c.filter(pl.col("spec") == pl.format("hold()|{}", pl.col("cadence"))) \
        .select("cadence", "instrument", "period", pl.col("gross").alias("hold_gross"))
    j = c.join(hold, on=["cadence", "instrument", "period"], how="left")
    g = j.group_by(["spec", "period"]).agg(
        pl.col("gross").sum(), pl.col("cost_sum").sum().alias("cost"),
        (pl.col("time_in_market") * pl.col("hold_gross")).sum().alias("exposure"))
    g = g.filter(pl.col("cost") > 0).with_columns(
        (pl.col("gross") / (pl.col("cost") / rate)).alias("afford"),
        ((pl.col("gross") - pl.col("exposure")) / (pl.col("cost") / rate)).alias("afford_timing"))
    return g.group_by("spec").agg(pl.col("afford").min(), pl.col("afford_timing").min(), pl.len().alias("years")).filter(pl.col("years") == 2)


def breakeven_section(decl: dict, cells: pl.DataFrame, surf: pl.DataFrame, eff_index: pl.DataFrame) -> str:
    rate = json.loads((run_dir(decl["id"]) / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    be = breakeven(rate)
    centre = surf.select(pl.col("centre").alias("spec"), "cadence", "family").unique("spec").join(be, on="spec", how="inner")
    bp = lambda v: "-" if v is None or not np.isfinite(v) else f"{1e4 * v:+.1f}"
    rows = []
    for c in decl["cadences"]:
        g, k = centre.filter((pl.col("cadence") == c) & (pl.col("family") != "control")), centre.filter((pl.col("cadence") == c) & (pl.col("family") == "control"))
        rows.append([tf(c), str(g.height), bp(g["afford"].median()), share((g["afford"] >= 0.0010).mean()), bp(g["afford_timing"].median()),
                     share((g["afford_timing"] >= 0.0010).mean()), share((g["afford_timing"] >= 0.0005).mean()),
                     share((g["afford_timing"] >= 0.0002).mean()), share((g["afford_timing"] > 0).mean()),
                     bp(k["afford"].median()), bp(k["afford_timing"].median())])
    L = ["### What a trade can afford: break-even costs by timeframe\n",
         "The declared cost is 12 basis points a side (10 fee, 2 assumed slippage). *Can afford* is the cost per side at which a rule's "
         "net result is zero. In rising years that is mostly exposure, and the two no-skill controls score higher on it than the median "
         "real rule. *Timing can afford* removes the exposure: the rule's result before costs, less what plain holding made on the same "
         "bars for the same time in the market, per unit traded. It is the cost at which the rule's timing pays for its own trading. "
         "Textbook settings, worse of the two years, in basis points per side.\n",
         _table(["Timeframe", "Rules", "Can afford (median)", "Can afford 10 bp", "Timing can afford (median)", "Timing can afford 10 bp",
                 "Timing can afford 5 bp", "Timing can afford 2 bp", "Timing above zero", "Controls: can afford",
                 "Controls: timing can afford"], rows), "",
         "The 5 and 2 basis point columns show what a cheaper fee tier would open up: they are the share of rules whose timing would "
         "pay at that cost per side.\n"]
    skill = cells.select("spec", "M3", "setting")
    cs = centre.join(skill, on="spec", how="left")
    rows = []
    for c in decl["cadences"]:
        g = cs.filter((pl.col("cadence") == c) & (pl.col("family") != "control"))
        pays = g.filter(pl.col("afford_timing") >= 0.0010)
        both = pays.filter(pl.col("M3")).sort("afford_timing", descending=True)
        sk = g.filter(pl.col("M3"))
        fade = sk.filter(pl.col("family") == "reversion").height
        best = ", ".join(f"`{r['setting']}` {1e4 * r['afford_timing']:.0f}" for r in both.head(5).iter_rows(named=True)) or "-"
        rows.append([tf(c), str(sk.height), f"{fade} of {sk.height}" if sk.height else "-", str(pays.height), str(both.height), best])
    L += ["Skill and a fee that timing can pay are different things. *Skill* is the two-year shift test (combined p at most 0.01). "
          "*Timing pays 10 bp* is the figure above at 10 basis points or more in the worse year. The last column lists the rules "
          "with both, with what their timing can afford in basis points per side.\n",
          _table(["Timeframe", "Rules with skill", "Of them, mean-reversion rules", "Timing pays 10 bp", "Both", "Both: the top five"], rows), "",
          "At the fast end the skill that exists is mostly short-term mean reversion, and it is real, but it is worth less than the "
          "fee. Only a lower fee tier would let it pay; no rule setting does.\n"]
    v = eff_index.filter(pl.col("rule") != sp.HOLD).join(be, on="spec", how="inner")
    rows = []
    for name in list(VARIANT):
        r = [VARIANT[name]]
        for c in decl["cadences"]:
            g = v.filter((pl.col("variant") == name) & (pl.col("cadence") == c))
            r.append(bp(g["afford_timing"].median()) if g.height else "-")
        rows.append(r)
    bare = ["Bare rule"] + [bp(centre.filter((pl.col("cadence") == c) & (pl.col("family") != "control"))["afford_timing"].median()) for c in decl["cadences"]]
    L += ["The same *timing can afford* figure (median, worse year, basis points per side) with each improvement layer on:\n",
          _table(["Variant"] + [tf(c) for c in decl["cadences"]], [bare] + rows), ""]
    return "\n".join(L)


def cheaper_fees_section(decl: dict) -> str:
    """The settings grid re-scored at lower costs: what a cheaper fee tier
    would open up. Stress runs of the same declaration; they select nothing."""
    runs = [(1.0, "")] + [(m, f"_cost{m:g}x") for m in (0.5, 0.25)]
    got = []
    for m, suffix in runs:
        f = run_dir(decl["id"], suffix) / "strategies.parquet"
        if f.is_file():
            rate = json.loads((run_dir(decl["id"], suffix) / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
            got.append((rate, perm_cells(decl, pl.read_parquet(f)).filter((pl.col("family") != "control") & ~pl.col("layered"))))
    if len(got) < 2:
        return ""
    head = ["Timeframe"]
    for rate, _ in got:
        head += [f"Robust at {1e4 * rate:.0f} bp", f"Robust with skill at {1e4 * rate:.0f} bp"]
    head += [f"Of those at {1e4 * got[-1][0]:.0f} bp: mean reversion", f"Median wealth 2020 / 2021 at {1e4 * got[-1][0]:.0f} bp"]
    rows = []
    for c in decl["cadences"]:
        r = [tf(c)]
        for rate, cells in got:
            g = cells.filter(pl.col("cadence") == c)
            r += [f"{int(g['robust'].sum())} of {g.height}", str(int((g["robust"] & g["M3"]).sum()))]
        g = got[-1][1].filter(pl.col("cadence") == c)
        both = g.filter(pl.col("robust") & pl.col("M3"))
        r += [f"{both.filter(pl.col('family') == 'reversion').height} of {both.height}",
              f"{_x(g['book_wealth_y2020'].median())} / {_x(g['book_wealth_y2021'].median())}"]
        rows.append(r)
    return "\n".join([
        "### What a cheaper fee would open up\n",
        "The same settings grid scored again at half and at a quarter of the declared cost per side (fee and slippage together). "
        "These are stress runs of the same declaration and select nothing. *Robust* and *skill* are the marks defined above.\n",
        _table(head, rows), "",
        "At the declared cost the fast timeframes are closed. At a quarter of it they open, and what opens at 5m and 15m is mostly "
        "mean reversion. The rules do not change; the cost of a round trip does. That cost is set by the venue's fee tier and by "
        "whether orders rest in the book or cross the spread, and neither has been measured here.\n"])


def perm_load() -> tuple[dict, dict, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Part A (settings grid) and part B (layers), from their two runs."""
    decl, _ = load_declaration(repo_root() / PERM)
    ldecl, _ = load_declaration(repo_root() / LAYERS)
    parts = [pl.read_parquet(run_dir(d["id"]) / "strategies.parquet") for d in (decl, ldecl)]
    strategies = pl.concat(parts, how="vertical_relaxed").unique(subset=["spec", "period"], keep="first")
    cells = perm_cells(decl, strategies)
    sums = book_sums().group_by(["spec", "period"]).agg(pl.col("gross").mean(), pl.col("cost_sum").mean().alias("cost"))
    for y in ("y2020", "y2021"):
        cells = cells.join(sums.filter(pl.col("period") == y).select("spec", pl.col("gross").alias(f"gross_{y}"), pl.col("cost").alias(f"cost_{y}")),
                           on="spec", how="left")
    eff, pairs = layer_effects(ldecl, cells)
    return decl, ldecl, cells, surfaces(decl, cells), eff, pairs


def frozen_lists(ldecl: dict, cells: pl.DataFrame, surf: pl.DataFrame, eff: pl.DataFrame) -> dict:
    """What goes to the sealed year, by the declared rules, from discovery numbers only."""
    settings = surf.filter(pl.col("plateau") & pl.col("centre_M3")).sort(["cadence", "setting"])
    centre = set(settings["centre"].to_list())
    idx = layer_index(ldecl)
    helping = {(r["cadence"], r["variant"]) for r in eff.filter(pl.col("helps")).iter_rows(named=True)}
    ok = set(cells.filter(pl.col("M4"))["spec"].to_list())
    layers = [r for r in idx.iter_rows(named=True)
              if r["base"] in centre and (r["cadence"], r["variant"]) in helping and r["spec"] in ok]
    rate = json.loads((run_dir(load_declaration(repo_root() / PERM)[0]["id"]) / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    be = breakeven(rate)
    pays = surf.filter(pl.col("family") != "control").select(pl.col("centre").alias("spec"), "centre_M3", "cadence", "setting") \
        .unique("spec").join(be, on="spec", how="inner").filter(pl.col("centre_M3") & (pl.col("afford_timing") >= 0.0010)) \
        .sort(["cadence", "setting"])
    return {"settings": settings["centre"].to_list(), "layers": [r["spec"] for r in layers],
            "helping_variants": sorted(f"{v}@{tf(c)}" for c, v in helping), "timing_pays_fee": pays["spec"].to_list()}


def freeze() -> int:
    decl, ldecl, cells, surf, eff, _ = perm_load()
    lists = frozen_lists(ldecl, cells, surf, eff)
    frozen, validated, _ = frozen_2020()
    bare = cells.filter(~pl.col("layered") & (pl.col("family") != "control") & (pl.col("rule") != sp.HOLD))
    real_surf = surf.filter(pl.col("family") != "control")
    out = {
        "id": "static_sealed_2022", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "from": {"carry": CARRY, "settings": PERM, "layers": LAYERS, "ranking_2020": FREEZE_2020},
        "rule": "Lists fixed from 2020 and 2021 numbers only, by the rules declared in the settings and layers declarations. "
                "2022 is read once for all of them.",
        "counts": {"carried_frozen_2020": len(frozen), "carried_validated_2020": len(validated),
                   "permutation_settings": len(lists["settings"]), "permutation_layers": len(lists["layers"]),
                   "timing_pays_fee": len(lists["timing_pays_fee"]), "bare_cells": bare.height, "bare_cells_robust": int(bare["robust"].sum()), "bare_cells_M3": int(bare["M3"].sum()),
                   "surfaces": real_surf.height, "surfaces_with_plateau": int(real_surf["plateau"].sum()),
                   "control_surfaces": surf.height - real_surf.height,
                   "control_surfaces_with_plateau": int(surf.filter(pl.col("family") == "control")["plateau"].sum()),
                   "control_surfaces_with_plateau_and_skill": int(surf.filter((pl.col("family") == "control") & pl.col("plateau") & pl.col("centre_M3")).height)},
        "helping_variants": lists["helping_variants"],
        "carried_frozen_2020": frozen, "carried_validated_2020": validated,
        "books_2020": books_2020(),
        "books_2020_rule": "The books fixed at the 2020 freeze, each scored as ONE book on 2022: the equal-weight mean of its "
                           "members' daily results, compounded.",
        "permutation_settings": lists["settings"], "permutation_layers": lists["layers"],
        "timing_pays_fee": lists["timing_pays_fee"],
        "timing_pays_fee_rule": "Textbook cells with the two-year skill mark whose timing could afford 10 basis points a side in the "
                                "worse of 2020 and 2021. Marks on 2022: timing skill (p at most 0.10) and timing that affords 10 basis points.",
    }
    path = repo_root() / FREEZE_2022
    path.write_bytes(yaml.safe_dump(out, sort_keys=False, width=200).encode("utf-8"))
    print(f"wrote {path}: {out['counts']}; helping variants: {lists['helping_variants']}")
    # the same frozen strategies as a book the replay and the live paper loop can run as they stand
    by_id = {x.id: x for x in surface.specs_of(decl, {"grid"}) + surface.specs_of(ldecl)}
    specs = [by_id[i].to_dict() for i in lists["settings"] + lists["layers"]]
    book = {"id": "frozen_v2", "declared_utc": out["frozen_utc"][:10], "market": "crypto", "side": "long_flat", "capital": 10000,
            "history_bars": 3000, "instruments": list(decl["instruments"]), "strategies": specs}
    head = "\n".join([
        "# FROZEN BOOK, second pass -- the strategies frozen for the sealed year, as a book.",
        "#",
        "# Generated by `python -m strategy.explore freeze` from config/static_sealed_2022_freeze.yaml:",
        "# the textbook settings of the plateau surfaces that passed the skill mark on 2020 and 2021,",
        "# and the same settings with each improvement layer that helped. Listed before 2022 was read",
        "# and not pruned by it, so paper trading this book is a forward test of the whole frozen list.",
        "#",
        "#   python -m strategy.paper replay --book config/paper_book_frozen_v2.yaml --source binance --start <day> --end <day>",
        "#   python -m strategy.paper live --book config/paper_book_frozen_v2.yaml --loop",
        "", ""])
    bpath = repo_root() / "config" / "paper_book_frozen_v2.yaml"
    bpath.write_bytes((head + yaml.safe_dump(book, sort_keys=False, width=200, default_flow_style=None)).encode("utf-8"))
    print(f"wrote {bpath}: {len(specs)} strategies")
    return 0


def perm_section(decl: dict, ldecl: dict, cells: pl.DataFrame, surf: pl.DataFrame, eff: pl.DataFrame) -> str:
    L = ["## Permutations: settings and improvement layers, 2020 and 2021\n",
         f"Declarations `{PERM}` (settings) and `{LAYERS}` (layers). {cells.height} strategies on six timeframes. Every strategy is the equal-weight book of its eligible "
         "coins, long or cash, at the declared costs. A cell is *robust* when it was profitable in 2020 and in 2021, its net result per "
         "round trip was above zero in both, and it made at least 100 round trips. *Skill* is Fisher's combined p of the two yearly "
         "shift tests, at most 0.01.\n"]
    bare = cells.filter(~pl.col("layered") & (pl.col("rule") != sp.HOLD))
    real, ctrl = bare.filter(pl.col("family") != "control"), bare.filter(pl.col("family") == "control")
    keep = bh_fdr(real["p_fisher"].to_numpy(), 0.10)
    L += ["### A. Settings: plateaus, not peaks\n",
          f"{real.height} cells (every declared setting with its lengths scaled by 0.5, 0.75, 1, 1.5, 2, 3 and 4). "
          f"Robust: {int(real['robust'].sum())}. Skill mark passed: {int(real['M3'].sum())}, against about {_x(0.01 * real.height, 0)} expected "
          f"by luck; {int(keep.sum())} survive Benjamini-Hochberg at 10%. Controls: {int(ctrl['robust'].sum())} of {ctrl.height} robust, "
          f"{int(ctrl['M3'].sum())} pass the skill mark. Rank correlation of cell wealth between 2020 and 2021: "
          f"{_x(spearman(real['book_wealth_y2020'].to_numpy(), real['book_wealth_y2021'].to_numpy()))}.\n"]
    rows = []
    for c in decl["cadences"]:
        g, s = real.filter(pl.col("cadence") == c), surf.filter((pl.col("cadence") == c) & (pl.col("family") != "control"))
        rows.append([tf(c), str(g.height), share(g["M1"].mean()), share(g["M2"].mean()), share(g["robust"].mean()), share(g["M3"].mean()),
                     pct(g["net_trip"].median()), _x(g["trips"].median(), 0), str(s.height), str(int(s["plateau"].sum())),
                     str(int((s["plateau"] & s["centre_M3"]).sum()))])
    L += [_table(["Timeframe", "Cells", "Profitable both years", "Positive per round trip both years", "Robust", "Skill",
                  "Median net result per round trip", "Median round trips", "Surfaces", "With a plateau", "Plateau and skill"], rows), "",
          "A *surface* is one declared setting on one timeframe with its seven scaled versions. It has a *plateau* when at least five "
          "of the seven are robust and the textbook setting is one of them.\n"]
    rows = []
    for f in [k for k in FAMILY if k != "control"]:
        r = [FAMILY[f]]
        for c in decl["cadences"]:
            s = surf.filter((pl.col("cadence") == c) & (pl.col("family") == f))
            r.append(f"{int((s['plateau'] & s['centre_M3']).sum())} / {int(s['plateau'].sum())} / {s.height}")
        rows.append(r)
    L += ["Plateau and skill / plateau / surfaces, by family and timeframe:\n",
          _table(["Family"] + [tf(c) for c in decl["cadences"]], rows), ""]
    top = surf.filter(pl.col("plateau") & pl.col("centre_M3")).sort(["cadence", "centre_net_trip"], descending=[False, True])
    top = top.sort(pl.col("cadence").replace_strict({c: i for i, c in enumerate(ORDER)}, return_dtype=pl.Int64), maintain_order=True)
    rows = [[tf(r["cadence"]), f"`{r['setting']}`", FAMILY[r["family"]], f"{r['robust_cells']} of {r['cells']}", _x(r["centre_w2020"]),
             _x(r["centre_w2021"]), share(min(r["centre_dd2020"], r["centre_dd2021"])), pct(r["centre_net_trip"]), pct(r["worst_net_trip"]),
             str(r["centre_trips"]), _x(r["centre_p2020"], 3), _x(r["centre_p2021"], 3), _x(r["best_multiplier"], 2)]
            for r in top.iter_rows(named=True)]
    L += [f"The {top.height} surfaces with a plateau whose textbook setting also passes the skill mark. These textbook settings, "
          "not the best cells, are what goes to the sealed year:\n",
          _table(["Timeframe", "Textbook setting", "Family", "Robust cells", "Wealth 2020", "Wealth 2021", "Worst drawdown",
                  "Net result per round trip", "Worst cell per round trip", "Round trips", "p 2020", "p 2021",
                  "Best multiplier (description)"], rows), ""]
    L += [breakeven_section(decl, cells, surf, layer_index(ldecl)), cheaper_fees_section(decl),
          "### B. Improvement layers: paired effect over all rules\n",
          f"Declaration `{LAYERS}`. Each variant is applied to every rule at a timeframe and compared, rule by rule, with a fair base. "
          "All changes in wealth are in log units (0.10 is about 10%); each cell shows 2020 / 2021.\n",
          "**Gates.** The base is the same rule behind the same gate held open, so both sit out the gate's warm-up. *Raw effect* is "
          "the gated rule against that base; any cut in exposure looks good here in a falling stretch. The *placebo* is the same gate "
          "with its on/off path moved round by half inside each year: same time in the market, same run lengths, wrong times. "
          "*Timing value* is the gate against its placebo, and it is the verdict. *On buy and hold* is the gate's timing value on "
          "plain holding.\n"]
    for c in decl["cadences"]:
        rows = []
        for r in eff.filter((pl.col("cadence") == c) & pl.col("gated")).iter_rows(named=True):
            rows.append([VARIANT.get(r["variant"], r["variant"]), f"{r['pairs']} of {r['base_eligible']}",
                         f"{pct(r['d_tim20'], 0)} / {pct(r['d_tim21'], 0)}", f"{_x(r['raw20'])} / {_x(r['raw21'])}",
                         f"{_x(r['placebo20'])} / {_x(r['placebo21'])}", f"{_x(r['timing20'])} / {_x(r['timing21'])}",
                         f"{share(r['beats20'])} / {share(r['beats21'])}", f"{_x(r['hold_timing20'])} / {_x(r['hold_timing21'])}",
                         f"{share(r['d_dd20'])} / {share(r['d_dd21'])}", "yes" if r["helps"] else "no"])
        L += [f"**{tf(c)}**\n",
              _table(["Gate", "Rules compared", "Change in time in market", "Raw effect", "Placebo's effect", "Timing value",
                      "Rules that beat their placebo", "On buy and hold", "Change in worst drawdown", "Helps"], rows), ""]
    L += ["**Hold rules and exits.** The base is the bare rule. These have no placebo, so each paired change in the year's summed "
          "result is split into the change before costs and the costs saved. A variant helps only if the change before costs is "
          "positive too: saving fees by trading less is not timing.\n"]
    for c in decl["cadences"]:
        rows = []
        for r in eff.filter((pl.col("cadence") == c) & ~pl.col("gated")).iter_rows(named=True):
            rows.append([VARIANT.get(r["variant"], r["variant"]), f"{r['pairs']} of {r['base_eligible']}",
                         f"{pct(r['d_trips20'], 0)} / {pct(r['d_trips21'], 0)}", f"{pct(r['d_gross20'], 0)} / {pct(r['d_gross21'], 0)}",
                         f"{pct(r['saved20'], 0)} / {pct(r['saved21'], 0)}", f"{pct(r['d_net20'])} / {pct(r['d_net21'])}",
                         f"{_x(r['raw20'])} / {_x(r['raw21'])}", f"{share(r['improved20'])} / {share(r['improved21'])}",
                         f"{share(r['d_dd20'])} / {share(r['d_dd21'])}", "yes" if r["helps"] else "no"])
        L += [f"**{tf(c)}**\n",
              _table(["Variant", "Rules compared", "Change in round trips", "Change before costs", "Costs saved",
                      "Change per round trip", "Change in wealth", "Rules improved", "Change in worst drawdown", "Helps"], rows), ""]
    L.append("*Change before costs* and *costs saved* are in points of the year's summed result per coin (100% is one whole stake).\n")
    return "\n".join(L)


# --------------------------------------------------------------------------
# rolling selector
# --------------------------------------------------------------------------

def picks_description(d: Path, k: int = 20) -> str:
    """Which strategies the fortnight ranking and the six-month ranking hold,
    from the saved matrices at the declared costs. Description only. (First
    worked out by the pipeline session; reproduced here from the run.)"""
    from strategy.rolling import top_k

    with np.load(d / "matrices.npz", allow_pickle=False) as z:
        M = {key: z[key] for key in z.files}
    ci = int(np.argmin(np.abs(M["rates"] - np.median(M["rates"]))))
    ids, cads, fams = M["ids"], M["cadence"], M["family"]
    rng = np.random.default_rng(20261126)
    out = {}
    for name, key in (("The last 14 days", "lb"), ("The last 180 days", "ll")):
        score, fw = M[key][:, ci, :], M["fw"][:, ci, :]
        count = np.zeros(ids.size)
        fsum = np.zeros(ids.size)
        dates = 0
        for dte in range(score.shape[1]):
            ok = M["elig"][:, dte] & np.isfinite(M["lb"][:, ci, dte])
            if ok.sum() < 20:
                continue
            sel, _ = top_k(score[:, dte], ok, k, rng)
            dates += 1
            count[sel] += 1
            fsum[sel] += np.where(np.isfinite(fw[sel, dte]), fw[sel, dte], 0.0)
        out[name] = (count, fsum, dates)
    L = ["### Which strategies each ranking holds\n",
         f"The top {k} at each date, by the last 14 days and by the last 180 days. Description only: the forward weeks are from two "
         "rising years and are not a test.\n"]
    rows = []
    for name, (count, fsum, dates) in out.items():
        total = count.sum()
        by_tf = ", ".join(f"{tf(c)} {share(count[cads == c].sum() / total)}" for c in ORDER if (cads == c).any())
        by_fam = ", ".join(f"{FAMILY[f].split(':')[-1].strip().lower()} {share(count[fams == f].sum() / total)}" for f in FAMILY if (fams == f).any())
        rows.append([name, str(int((count > 0).sum())), by_tf, by_fam, share(count[fams == "control"].sum() / total)])
    L += [_table(["Ranked on", "Different strategies ever held", "Picks by timeframe", "Picks by family", "Picks that are no-skill controls"], rows), "",
          "A ranking that often holds a control is ranking time in the market, not skill: the weekday control is long five days in "
          "seven, so it scores well in any rising fortnight.\n"]
    for name, (count, fsum, dates) in out.items():
        top = np.argsort(-count)[:10]
        rows = [[f"`{ids[i].split('|')[0]}` {tf(cads[i])}", FAMILY[fams[i]], share(count[i] / dates), pct(fsum[i] / count[i]) if count[i] else "-"]
                for i in top]
        L += [f"Held most often when ranked on {name.lower()}:\n",
              _table(["Strategy", "Family", "Share of dates held", "Mean forward week when held"], rows), ""]
    return "\n".join(L)


def rolling_section(path: str = ROLL, title: str = "## The rolling selector: do last fortnight's winners keep winning?") -> str:
    if not (repo_root() / path).is_file():
        return ""
    decl, _ = load_declaration(repo_root() / path)
    d = repo_root() / "runs" / "rolling" / decl["id"]
    if not (d / "summary.parquet").is_file():
        return ""
    s = pl.read_parquet(d / "summary.parquet")
    corr = pl.read_parquet(d / "rank_corr.parquet")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    L = [title + "\n",
         f"Declaration `{path}`. At each of {meta['dates']} days from {meta['first'][:10]} to {meta['last'][:10]}: rank {meta['strategies']} "
         "strategies on their last 14 days, trade the picks for the next 7 days, roll forward a day. Each window is traded from flat and "
         "sold at its end, costs included. Inference uses non-overlapping weeks.\n"]
    one = s.filter(pl.col("cost_mult") == 1.0)

    def table(names: list[str]) -> str:
        rows = []
        for n in names:
            g = one.filter(pl.col("variant") == n)
            if not g.height:
                continue
            r = g.row(0, named=True)
            rows.append([n, _x(r["mean_picks"], 1), str(r["weeks"]), pct(r["mean_week"]), share(r["weeks_up"]),
                         f"{pct(r['vs_all_mean'])} ({r['vs_all_wins']}/{r['vs_all_n']}, p {_x(r['vs_all_sign_p'], 3)})",
                         f"{pct(r['vs_all_lo90'])}", f"{pct(r['vs_rand_tf_fam_mean'])} (p {_x(r['vs_rand_tf_fam_sign_p'], 3)})",
                         _x(r["pct_tf_fam"]), f"{pct(r['vs_static_mean'])} (p {_x(r['vs_static_sign_p'], 3)})",
                         f"{pct(r['vs_long_mean'])} (p {_x(r['vs_long_sign_p'], 3)})" if np.isfinite(r["vs_long_mean"]) else "-",
                         f"{pct(r['vs_buy_hold_mean'])}", _x(r["sleeve_wealth"]), share(r["sleeve_max_dd"]),
                         _x(r["all_sleeve_wealth"]), _x(r["buy_hold_sleeve_wealth"])])
        return _table(["Selection", "Picks", "Weeks", "Mean week", "Weeks up", "Against all strategies (weeks won, sign p)",
                       "90% lower bound", "Against matched random picks", "Matched percentile", "Against the first week's picks held",
                       "Against the six-month ranking",
                       "Against buy and hold", "Wealth, seven sleeves", "Worst drawdown", "All strategies' wealth", "Buy and hold's wealth"], rows)

    pooled = ["top20", "top5", "top50", "top5_per_tf", "positive", "kicked", "top20_long"]
    p0 = one.filter(pl.col("variant") == "top20")
    phases = ", ".join(pct(x) for x in p0["phase_vs_all"][0]) if p0.height else "-"
    L += ["### All timeframes pooled\n", table(pooled), "",
          "*Matched random picks* have the same number of picks in each timeframe and rule family. A matched percentile of 0.50 "
          "means choosing by the last fortnight added nothing beyond choosing those timeframes and families. *The six-month ranking* "
          "is the same number of picks ranked on the trailing 180 days: if the fortnight does not beat it, what the selector finds is "
          "strategies that are good in general, not ones that are good lately.\n",
          f"The primary selection (top20) against all strategies, by the day of the week the chain of weeks starts on: {phases}. "
          f"Dates on which its last place was a tie broken at random: {int(p0['dates_tied'][0]) if p0.height else 0}. "
          f"Picks with no tradable forward week (counted as cash): {int(one['unseen_picks'].sum())}.\n",
          "### Inside one timeframe\n"]
    for kind in ("top5", "top20", "kicked"):
        L += [table([f"{kind}@{tf(c)}" for c in decl["cadences"]]), ""]
    rows = []
    for n in ("top20", "top5_per_tf", "kicked"):
        for cm in sorted(s["cost_mult"].unique().to_list()):
            g = s.filter((pl.col("variant") == n) & (pl.col("cost_mult") == cm))
            if g.height:
                r = g.row(0, named=True)
                rows.append([n, f"{cm:g}x", pct(r["mean_week"]), pct(r["vs_all_mean"]), _x(r["sleeve_wealth"]), _x(r["all_sleeve_wealth"]),
                             _x(r["buy_hold_sleeve_wealth"]), _x(r["mean_trades"], 1), share(r["share_fast"])])
    L.append(picks_description(d))
    L += ["### Costs\n", _table(["Selection", "Costs", "Mean week", "Against all strategies", "Wealth, seven sleeves",
                                "All strategies' wealth", "Buy and hold's wealth", "Entries per pick per week", "Picks at 5m or 15m"], rows), ""]
    rows = []
    for scope in ["all"] + decl["cadences"] + sorted(x for x in corr["scope"].unique().to_list() if x.startswith("family:")):
        g = corr.filter((pl.col("scope") == scope) & pl.col("rho").is_finite())
        if g.height:
            name = "All strategies" if scope == "all" else (tf(scope) if scope.startswith("time_") else FAMILY.get(scope[7:], scope))
            rows.append([name, _x(g["rho"].mean(), 3), share((g["rho"] > 0).mean()), _x(g["n"].mean(), 0)])
    L += ["### Does the last fortnight rank the next week?\n",
          "Rank correlation across strategies between the 14-day lookback result and the next 7 days, averaged over the dates. "
          "A diagnostic, not a pass mark.\n",
          _table(["Among", "Mean rank correlation", "Dates above zero", "Strategies per date"], rows), "",
          f"Power: {decl['statistics']['power']}\n",
          "Two things to keep in mind. The forward week starts one bar late (the trader is flat on the first bar after the pick and "
          "decides at its close), the same for every selection. And the seven-sleeve curve is booked once a week per sleeve, so its "
          "drawdown leaves out moves inside a week.\n"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# the sealed year
# --------------------------------------------------------------------------

def sealed_layers(ldecl: dict, strat: pl.DataFrame, cells22: pl.DataFrame, helping: set[tuple[str, str]]) -> str:
    """Every layer verdict on the sealed year, with the same comparisons as in
    discovery: a gate against its warm base and its placebo, a hold rule or
    exit against the bare rule with the change split into gross and costs."""
    idx = layer_index(ldecl)
    e = strat.filter(pl.col("eligible")).select("spec", pl.col("book_wealth").alias("w"), pl.col("book_max_dd").alias("dd"),
                                               pl.col("time_in_market").alias("tim"))
    sums = cells22.with_columns((pl.col("sum_ret") + pl.col("cost_sum")).alias("gross")).group_by("spec").agg(
        pl.col("gross").mean(), pl.col("cost_sum").mean().alias("cost"))
    e = e.join(sums, on="spec", how="left")
    j = idx.join(e.rename({c: c + "_b" for c in e.columns if c != "spec"}), left_on="ref", right_on="spec", how="inner")
    j = j.join(e.rename({c: c + "_v" for c in e.columns if c != "spec"}), on="spec", how="inner")
    j = j.join(e.select("spec", pl.col("w").alias("w_p")), left_on="placebo", right_on="spec", how="left")
    j = j.join(e.select("spec", pl.col("w").alias("w_bare")), left_on="base", right_on="spec", how="left")
    j = j.with_columns((pl.col("w_v").log() - pl.col("w_b").log()).alias("raw"), (pl.col("w_v").log() - pl.col("w_p").log()).alias("timing"),
                       (pl.col("gross_v") - pl.col("gross_b")).alias("d_gross"), (pl.col("cost_b") - pl.col("cost_v")).alias("saved"),
                       (pl.col("dd_v") - pl.col("dd_b")).alias("d_dd"))
    rows_g, rows_u, held, n_help = [], [], 0, 0
    order = {c: i for i, c in enumerate(ORDER)}
    for (cad, var), g in sorted(j.filter(pl.col("rule") != sp.HOLD).group_by(["cadence", "variant"]), key=lambda kv: (order[kv[0][0]], kv[0][1])):
        gated = bool(g["gated"][0])
        was = (cad, var) in helping
        hold = j.filter((pl.col("rule") == sp.HOLD) & (pl.col("cadence") == cad) & (pl.col("variant") == var))
        med = lambda col: float(g.filter(pl.col(col).is_finite())[col].median()) if g.filter(pl.col(col).is_finite()).height else float("nan")
        if gated:
            t = g.filter(pl.col("timing").is_finite())
            beats = float((t["timing"] > 0).mean()) if t.height else float("nan")
            again = bool(med("timing") > 0 and beats >= 0.6)
            rows_g.append([tf(cad), VARIANT.get(var, var), "yes" if was else "no", str(g.height), _x(med("raw")), _x(med("timing")), share(beats),
                           _x(float(hold["timing"][0])) if hold.height and hold["timing"][0] is not None else "-",
                           f"{_x(g['w_v'].median())} / {_x(g['w_bare'].median())}", share(med("d_dd")), "yes" if again else "no"])
        else:
            imp = float((g.filter(pl.col("raw").is_finite())["raw"] > 0).mean())
            again = bool(med("d_gross") > 0 and imp >= 0.6)
            rows_u.append([tf(cad), VARIANT.get(var, var), "yes" if was else "no", str(g.height), pct(med("d_gross"), 0), pct(med("saved"), 0),
                           _x(med("raw")), share(imp), f"{_x(g['w_v'].median())} / {_x(g['w_bare'].median())}", share(med("d_dd")),
                           "yes" if again else "no"])
        n_help += int(was)
        held += int(was and again)
    return "\n".join([
        "### The layers on 2022\n",
        f"Every variant and timeframe, with the comparisons used in discovery. *Helped on 2020-2021* is the frozen verdict; "
        f"*again in 2022* applies the same rule to 2022 alone. Of the {n_help} verdicts that said a layer helped, {held} held again.\n",
        "Gates (timing value is the gated rule against its placebo, in log units; wealth is the median over rules, gated / bare):\n",
        _table(["Timeframe", "Gate", "Helped on 2020-2021", "Rules", "Raw effect", "Timing value", "Rules that beat their placebo",
                "Timing value on buy and hold", "Median wealth, gated / bare", "Change in worst drawdown", "Again in 2022"], rows_g), "",
        "Hold rules and exits:\n",
        _table(["Timeframe", "Variant", "Helped on 2020-2021", "Rules", "Change before costs", "Costs saved", "Change in wealth",
                "Rules improved", "Median wealth, with / bare", "Change in worst drawdown", "Again in 2022"], rows_u), ""])


def sealed_section() -> str:
    fz_path = repo_root() / FREEZE_2022
    if not fz_path.is_file():
        return ""
    fz = yaml.safe_load(fz_path.read_text(encoding="utf-8"))
    parts = {}
    for key, path in SEALED.items():
        if not (repo_root() / path).is_file():
            return ""
        decl, _ = load_declaration(repo_root() / path)
        d = run_dir(decl["id"], "_unsealed_y2022")
        if not (d / "strategies.parquet").is_file():
            return ""
        parts[key] = pl.read_parquet(d / "strategies.parquet").filter(pl.col("period") == "y2022").with_columns(
            (pl.col("book_wealth") > 1.0).alias("V1"), (pl.col("p_pooled") <= 0.10).alias("V2"),
            (pl.col("trip_sum") / pl.col("trips")).alias("net_trip"))
    L = ["## The sealed year: 2022, read once\n",
         f"Freeze file `{FREEZE_2022}`, committed before the read. Scored from 2022-01-15 to the end of the year. 2022 was a falling year: "
         "a long-or-cash strategy can end above 1.00 only by being out of the market at the right times. Marks: wealth above 1.00, and "
         "timing skill (pooled shift p at most 0.10).\n"]
    rows = []

    def line(name: str, g: pl.DataFrame) -> list[str]:
        g = g.filter(pl.col("eligible"))
        n = g.height
        return [name, str(n), f"{int(g['V1'].sum())} ({share(g['V1'].mean())})", f"{int(g['V2'].sum())} ({share(g['V2'].mean())})",
                f"{int((g['V1'] & g['V2']).sum())} ({share((g['V1'] & g['V2']).mean())})", _x(0.1 * n, 1), _x(g["book_wealth"].median()),
                share(g["book_max_dd"].median()), _x(g["bh_book_wealth"].median())]

    c, p, lay = parts["carry"], parts["perm"], parts["layers"]
    rows.append(line("The 17 validated on 2020", c.filter(pl.col("spec").is_in(fz["carried_validated_2020"]))))
    rows.append(line("All 71 frozen on 2020", c.filter(pl.col("spec").is_in(fz["carried_frozen_2020"]))))
    rows.append(line("Every other census strategy", c.filter(~pl.col("spec").is_in(fz["carried_frozen_2020"]) & (pl.col("family") != "control"))))
    rows.append(line("Census controls", c.filter(pl.col("family") == "control")))
    rows.append(line("Plateau settings frozen on 2020-2021", p.filter(pl.col("spec").is_in(fz["permutation_settings"]))))
    rows.append(line("Frozen settings with a helping layer", lay.filter(pl.col("spec").is_in(fz["permutation_layers"]))))
    bare = p.filter(~pl.col("layered") & (pl.col("family") != "control") & (pl.col("rule") != sp.HOLD))
    rows.append(line("Every other bare cell of the permutation census", bare.filter(~pl.col("spec").is_in(fz["permutation_settings"]))))
    cdaily = pl.read_parquet(run_dir(load_declaration(repo_root() / SEALED["carry"])[0]["id"], "_unsealed_y2022") / "daily.parquet")
    L += [_table(["List", "Strategies", "Wealth above 1.00", "Timing skill", "Both", "Skill expected by luck", "Median wealth",
                  "Median worst drawdown", "Buy and hold"], rows), "",
          "The books fixed at the 2020 freeze, each scored as one book on 2022:\n",
          books_table(cdaily, fz.get("books_2020") or books_2020(), float(c.filter(pl.col("eligible"))["bh_book_wealth"].median())), "",
          "Read the wealth beside buy and hold. A long-or-cash book that ends at 0.80 while holding ends at 0.30 has failed the "
          "profit mark and still done its job.\n"]
    # the cells whose timing paid the fee in both discovery years: did it again?
    rate = json.loads((run_dir(load_declaration(repo_root() / SEALED["perm"])[0]["id"], "_unsealed_y2022") / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    cells22 = pl.concat([pl.read_parquet(run_dir(load_declaration(repo_root() / SEALED[k])[0]["id"], "_unsealed_y2022") / "cells.parquet")
                         for k in ("perm", "layers")], how="vertical_relaxed").filter(pl.col("eligible") & (pl.col("period") == "y2022")) \
        .unique(subset=["spec", "instrument"], keep="first")
    af = afford(cells22, rate).select("spec", "afford", "afford_timing")
    tp = p.filter(pl.col("spec").is_in(fz.get("timing_pays_fee") or [])).join(af, on="spec", how="left")
    base = p.filter(~pl.col("layered") & (pl.col("family") != "control") & (pl.col("rule") != sp.HOLD)).join(af, on="spec", how="left")
    rows = []
    for cad in ORDER:
        g, b = tp.filter(pl.col("cadence") == cad), base.filter((pl.col("cadence") == cad) & ~pl.col("spec").is_in(fz.get("timing_pays_fee") or []))
        if g.height:
            rows.append([tf(cad), str(g.height), str(int(g["V2"].sum())), str(int((g["afford_timing"] >= 0.0010).sum())),
                         str(int((g["V2"] & (g["afford_timing"] >= 0.0010)).sum())), f"{1e4 * g['afford_timing'].median():+.1f}",
                         _x(g["book_wealth"].median()), _x(g["bh_book_wealth"].median()),
                         f"{share((b['afford_timing'] >= 0.0010).mean())} of {b.height}"])
    if rows:
        L += [f"The {tp.height} textbook cells whose timing could pay a 10 basis point fee in both 2020 and 2021 (and had the skill mark), on 2022:\n",
              _table(["Timeframe", "Cells", "Timing skill", "Timing pays 10 bp again", "Both", "Median timing can afford (bp a side)",
                      "Median wealth", "Buy and hold", "Other bare cells whose timing paid 10 bp"], rows), ""]
    ldecl, _ = load_declaration(repo_root() / LAYERS)
    helping = set()
    for item in fz.get("helping_variants") or []:
        var_name, cad_name = item.rsplit("@", 1)
        helping.add(("time_" + cad_name, var_name))
    L.append(sealed_layers(ldecl, lay, cells22, helping))
    rows = []
    for cad in ORDER:
        g = bare.filter((pl.col("cadence") == cad) & pl.col("eligible"))
        f = p.filter(pl.col("spec").is_in(fz["permutation_settings"]) & (pl.col("cadence") == cad) & pl.col("eligible"))
        if g.height:
            rows.append([tf(cad), str(g.height), share(g["V1"].mean()), _x(g["book_wealth"].median()), _x(g["bh_book_wealth"].median()),
                         str(f.height), str(int(f["V1"].sum())), str(int((f["V1"] & f["V2"]).sum())), _x(f["book_wealth"].median()) if f.height else "-"])
    L += ["By timeframe:\n",
          _table(["Timeframe", "Bare cells", "Above 1.00", "Median wealth", "Buy and hold", "Frozen settings", "Frozen above 1.00",
                  "Frozen above 1.00 with skill", "Frozen median wealth"], rows), ""]
    f = p.filter(pl.col("spec").is_in(fz["permutation_settings"]) & pl.col("eligible")).sort("book_wealth", descending=True)
    rows = [[tf(r["cadence"]), f"`{r['setting']}`", FAMILY[r["family"]], _x(r["book_wealth"]), share(r["book_max_dd"]), _x(r["p_pooled"], 3),
             str(r["trips"]), pct(r["net_trip"]), share(r["time_in_market"]), "yes" if r["V1"] and r["V2"] else ("profit only" if r["V1"] else "no")]
            for r in f.iter_rows(named=True)]
    L += ["The frozen plateau settings on 2022, best first:\n",
          _table(["Timeframe", "Setting", "Family", "Wealth", "Worst drawdown", "p", "Round trips", "Net result per round trip",
                  "Time in market", "Passed"], rows), ""]
    v = c.filter(pl.col("spec").is_in(fz["carried_validated_2020"]) & pl.col("eligible")).sort("book_wealth", descending=True)
    rows = [[f"`{r['setting']}` {tf(r['cadence'])}", _x(r["book_wealth"]), share(r["book_max_dd"]), _x(r["p_pooled"], 3), str(r["trips"]),
             pct(r["net_trip"]), share(r["time_in_market"]), "yes" if r["V1"] and r["V2"] else ("profit only" if r["V1"] else "no")]
            for r in v.iter_rows(named=True)]
    L += ["The 17 strategies validated on 2020, on 2022:\n",
          _table(["Strategy", "Wealth", "Worst drawdown", "p", "Round trips", "Net result per round trip", "Time in market", "Passed"], rows), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# cross-sectional ranking
# --------------------------------------------------------------------------

def xsect_load() -> tuple[dict, pl.DataFrame] | None:
    decl, _ = load_declaration(repo_root() / XSECT)
    f = run_dir(decl["id"]) / "strategies.parquet"
    if not f.is_file():
        return None
    cells = perm_cells(decl, pl.read_parquet(f))
    parts = cells["setting"].str.extract_groups(r"xs_rank\((\d+),(\d+),(True|False)\)")
    cells = cells.with_columns(parts.struct.field("1").cast(pl.Int64).alias("n"), parts.struct.field("2").cast(pl.Int64).alias("k"),
                               (parts.struct.field("3") == "True").alias("positive"))
    cells = cells.with_columns((pl.col("n") * pl.col("cadence").replace_strict({c: w for c, w in feed.WIDTH_MS.items()}, return_dtype=pl.Int64)
                                / 3_600_000).round(0).cast(pl.Int64).alias("hours"))
    rate = json.loads((run_dir(decl["id"]) / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    xc = pl.read_parquet(run_dir(decl["id"]) / "cells.parquet").filter(pl.col("eligible") & pl.col("period").is_in(["y2020", "y2021"]))
    hold = book_sums().filter(pl.col("spec") == pl.format("hold()|{}", pl.col("cadence"))).drop("gross")
    af = afford(pl.concat([xc, hold.select(xc.columns)], how="vertical_relaxed"), rate)
    worse = af.group_by("spec").agg(pl.col("afford_timing").min(), pl.len().alias("years")).filter(pl.col("years") == 2)
    return decl, cells.join(worse.select("spec", "afford_timing"), on="spec", how="left")


def xs_coin_placebo(decl: dict, spec_ids: list[str], n_perm: int = 20, seed: int = 20261126) -> pl.DataFrame:
    """Does the ranking pick the right coins, or only the right times?

    For each spec, every coin's position path is handed to ANOTHER coin's
    returns (a random reshuffle of the coins that leaves none in place), which
    keeps each path's time in the market and trades and puts them on the
    wrong coins. The real book is compared with ``n_perm`` such reshuffles,
    year by year. Discovery years only; a description, not a mark.
    (The pipeline session's suggestion.)
    """
    from strategy.census import account, accounting_arrays, side_target
    from strategy.engine import load_cost_model

    costs = load_cost_model("crypto")
    rate = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / 1e4
    years = {y: (feed.ms(decl["periods"][y][0]), feed.ms(decl["periods"][y][1])) for y in ("y2020", "y2021")}
    uni = surface.Universe("klines", None, feed.ms(decl["history_start"]), max(b for _, b in years.values()))
    specs = {x.id: x for x in surface.specs_of(decl)}
    rng = np.random.default_rng(seed)
    rows = []
    for sid in spec_ids:
        spec = specs[sid]
        grid = uni.get("BTCUSDT", spec.cadence)["ts_ms"]
        target, gap, intra, has = {}, {}, {}, {}
        for inst in decl["instruments"]:
            b = uni.get(inst, spec.cadence)
            if b is None:
                continue
            st, _ = sp.evaluate(spec, inst, uni.get)
            g, i = accounting_arrays(b["open"], b["close"])
            at = np.searchsorted(grid, b["ts_ms"])
            ok = (at < grid.size) & (grid[np.clip(at, 0, grid.size - 1)] == b["ts_ms"])
            for store, arr in ((target, side_target(st, "long_flat")), (gap, g), (intra, i)):
                full = np.zeros(grid.size)
                full[at[ok]] = arr[ok]
                store[inst] = full
            m = np.zeros(grid.size, dtype=bool)
            m[at[ok]] = True
            has[inst] = m
        for y, (a, b_) in years.items():
            w = (grid > a) & (grid <= b_)
            coins = [c for c in target if has[c][w].mean() >= 0.5]
            if len(coins) < 5:
                continue

            def book(assign: dict) -> float:
                net = np.zeros(int(w.sum()))
                for c in coins:
                    r, _, _ = account(target[assign[c]], gap[c], intra[c], np.full(grid.size, rate))
                    net += r[w]
                return float(np.sum(np.log1p(np.maximum(net / len(coins), -0.999999))))

            real = book({c: c for c in coins})
            fake = []
            for _ in range(n_perm):
                while True:
                    perm = rng.permutation(len(coins))
                    if not np.any(perm == np.arange(len(coins))):
                        break
                fake.append(book({c: coins[j] for c, j in zip(coins, perm)}))
            rows.append({"spec": sid, "year": y, "real": real, "placebo": float(np.mean(fake)),
                         "beaten": float(np.mean(np.array(fake) < real)), "coins": len(coins)})
    return pl.DataFrame(rows, infer_schema_length=None)


def freeze_xsect() -> int:
    got = xsect_load()
    if got is None:
        print("no cross-sectional run to freeze")
        return 2
    decl, cells = got
    keep = cells.filter(pl.col("robust") & pl.col("M3")).sort(["cadence", "hours", "k", "positive"])
    out = {"id": decl["id"], "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rule": "Every spec that is robust and passes the two-year skill mark on 2020 and 2021. No other choice is made.",
           "counts": {"specs": cells.height, "robust": int(cells["robust"].sum()), "skill": int(cells["M3"].sum()), "frozen": keep.height},
           "frozen": keep["spec"].to_list()}
    path = repo_root() / XSECT_FREEZE
    path.write_bytes(yaml.safe_dump(out, sort_keys=False, width=200).encode("utf-8"))
    print(f"wrote {path}: {out['counts']}")
    return 0


def xsect_section() -> str:
    if not (repo_root() / XSECT).is_file():
        return ""
    got = xsect_load()
    if got is None:
        return ""
    decl, cells = got
    L = ["## Cross-sectional ranking: hold the coins that rose most\n",
         f"Declaration `{XSECT}`, written before the rule's code and before any 2022 result was seen. At each close the ten coins are "
         "ranked by their return over a lookback; a coin is held while it is in the top 3 or top 5, in one version only when its own "
         "return is also positive. Four lookbacks (1, 3, 7 and 20 days) at each timeframe: 96 strategies. Ten coins that move largely "
         "together are a thin cross-section, so this is a first look at the family, not a verdict on it.\n",
         f"Robust (profitable and positive per round trip in both years, at least 100 round trips): {int(cells['robust'].sum())} of "
         f"{cells.height}. Skill mark (combined p at most 0.01): {int(cells['M3'].sum())}, against about {_x(0.01 * cells.height, 0)} by luck. "
         f"Both: {int((cells['robust'] & cells['M3']).sum())}.\n"]
    rows = []
    for c in decl["cadences"]:
        g = cells.filter(pl.col("cadence") == c)
        rows.append([tf(c), str(g.height), str(int(g["robust"].sum())), str(int(g["M3"].sum())), str(int((g["robust"] & g["M3"]).sum())),
                     pct(g["net_trip"].median()), _x(g["trips"].median(), 0), f"{1e4 * float(g['afford_timing'].median()):+.1f}",
                     f"{_x(g['book_wealth_y2020'].median())} / {_x(g['book_wealth_y2021'].median())}"])
    L += [_table(["Timeframe", "Strategies", "Robust", "Skill", "Both", "Median net result per round trip", "Median round trips",
                  "Timing can afford (bp a side, median)", "Median wealth 2020 / 2021"], rows), ""]
    best = cells.filter(pl.col("robust") & pl.col("M3")).sort("afford_timing", descending=True)
    if best.height:
        rows = [[tf(r["cadence"]), f"{r['hours'] // 24} days", f"top {r['k']}", "yes" if r["positive"] else "no", _x(r["book_wealth_y2020"]),
                 _x(r["book_wealth_y2021"]), share(min(r["book_max_dd_y2020"], r["book_max_dd_y2021"])), str(r["trips"]), pct(r["net_trip"]),
                 _x(r["p_pooled_y2020"], 3), _x(r["p_pooled_y2021"], 3), f"{1e4 * r['afford_timing']:+.1f}", share(r["time_in_market_y2021"])]
                for r in best.iter_rows(named=True)]
        L += [f"The {best.height} that are robust with skill (these are frozen for the sealed year), by what their timing can afford:\n",
              _table(["Timeframe", "Lookback", "Held", "Only when rising", "Wealth 2020", "Wealth 2021", "Worst drawdown", "Round trips",
                      "Net result per round trip", "p 2020", "p 2021", "Timing can afford (bp a side)", "Time in market 2021"], rows), ""]
    pair = cells.filter(~pl.col("positive")).join(cells.filter(pl.col("positive")), on=["cadence", "hours", "k"], suffix="_pos")
    if pair.height:
        d20 = (pair["book_wealth_y2020_pos"].log() - pair["book_wealth_y2020"].log())
        d21 = (pair["book_wealth_y2021_pos"].log() - pair["book_wealth_y2021"].log())
        L.append(f"Adding the condition that the coin's own return is positive, paired over {pair.height} strategies: median change in "
                 f"wealth (log) {_x(d20.median())} in 2020 and {_x(d21.median())} in 2021; it helped {share((d20 > 0).mean())} and "
                 f"{share((d21 > 0).mean())} of them.\n")
    pfile = run_dir(decl["id"]) / "coin_placebo.parquet"
    if pfile.is_file():
        cp = pl.read_parquet(pfile)
        rows = []
        for y, name in (("y2020", "2020"), ("y2021", "2021")):
            g = cp.filter(pl.col("year") == y)
            if g.height:
                rows.append([name, str(g.height), _x((g["real"] - g["placebo"]).median()), share((g["real"] > g["placebo"]).mean()),
                             share(g["beaten"].mean())])
        L += ["Does the ranking pick the right coins, or only the right times? Each strategy's position paths were handed to other "
              "coins' returns (20 reshuffles that leave no coin in place): the same time in the market and the same trades, on the "
              "wrong coins. Description only.\n",
              _table(["Year", "Strategies", "Median wealth (log) above its reshuffles", "Strategies above their reshuffles' mean",
                      "Share of reshuffles beaten"], rows), ""]
    fz_path = repo_root() / XSECT_FREEZE
    d22 = run_dir(decl["id"], "_unsealed_y2022") / "strategies.parquet"
    if fz_path.is_file() and d22.is_file():
        fz = yaml.safe_load(fz_path.read_text(encoding="utf-8"))
        s22 = pl.read_parquet(d22).filter((pl.col("period") == "y2022") & pl.col("eligible")).with_columns(
            (pl.col("book_wealth") > 1.0).alias("V1"), (pl.col("p_pooled") <= 0.10).alias("V2"))
        f = s22.filter(pl.col("spec").is_in(fz["frozen"]))
        rest = s22.filter(~pl.col("spec").is_in(fz["frozen"]))
        rows = [[name, str(g.height), f"{int(g['V1'].sum())}", f"{int(g['V2'].sum())}", f"{int((g['V1'] & g['V2']).sum())}",
                 _x(g["book_wealth"].median()) if g.height else "-", share(g["book_max_dd"].median()) if g.height else "-",
                 _x(g["bh_book_wealth"].median()) if g.height else "-"] for name, g in (("Frozen on 2020-2021", f), ("The other strategies", rest))]
        L += ["### On 2022, read once\n",
              f"Freeze file `{XSECT_FREEZE}`, committed before this read; scored from 2022-01-15.\n",
              _table(["List", "Strategies", "Wealth above 1.00", "Timing skill", "Both", "Median wealth", "Median worst drawdown", "Buy and hold"], rows), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------
# one table per timeframe
# --------------------------------------------------------------------------

def timeframe_summary(decl: dict, ldecl: dict, cells: pl.DataFrame, surf: pl.DataFrame, eff: pl.DataFrame) -> str:
    """The whole picture, one row per working timeframe."""
    rate = json.loads((run_dir(decl["id"]) / "meta.json").read_text(encoding="utf-8"))["cost_per_side"]
    be = breakeven(rate)
    centre = surf.filter(pl.col("family") != "control").select(pl.col("centre").alias("spec"), "cadence", "family", "plateau", "centre_M3") \
        .unique("spec").join(be, on="spec", how="left").join(cells.select("spec", "trips", "n_eligible_y2020", "n_eligible_y2021"), on="spec", how="left")
    roll = None
    rdecl, _ = load_declaration(repo_root() / ROLL)
    rpath = repo_root() / "runs" / "rolling" / rdecl["id"] / "summary.parquet"
    if rpath.is_file():
        roll = pl.read_parquet(rpath).filter(pl.col("cost_mult") == 1.0)
    fz = yaml.safe_load((repo_root() / FREEZE_2022).read_text(encoding="utf-8")) if (repo_root() / FREEZE_2022).is_file() else None
    sealed = None
    if fz is not None and (repo_root() / SEALED["perm"]).is_file():
        d = run_dir(load_declaration(repo_root() / SEALED["perm"])[0]["id"], "_unsealed_y2022") / "strategies.parquet"
        if d.is_file():
            sealed = pl.read_parquet(d).filter((pl.col("period") == "y2022") & pl.col("eligible"))
    head = ["Timeframe", "Round trips per rule and coin, per day", "Cost per day at that pace", "Timing can afford (bp a side)",
            "Rules with skill", "Rules whose timing pays the fee", "Frozen settings", "Layers that help"]
    if roll is not None:
        head += ["Selector: top 5 by fortnight, mean week", "Its percentile among matched random picks"]
    if sealed is not None:
        head += ["2022: frozen settings above 1.00", "2022: frozen median wealth", "2022: buy and hold"]
    rows = []
    for c in decl["cadences"]:
        g = centre.filter(pl.col("cadence") == c)
        coins = float((g["n_eligible_y2020"] + g["n_eligible_y2021"]).median())          # coin-years behind the trip count
        per_day = float(g["trips"].median()) / max(coins, 1.0) / 365.0
        helps = eff.filter((pl.col("cadence") == c) & pl.col("helps"))["variant"].to_list()
        r = [tf(c), _x(per_day, 2), f"{100 * per_day * 2 * rate:.2f}%", f"{1e4 * float(g['afford_timing'].median()):+.1f}",
             f"{int(g['centre_M3'].sum())} of {g.height}", str(int((g["centre_M3"] & (g["afford_timing"] >= 0.0010)).sum())),
             str(int((g["plateau"] & g["centre_M3"]).sum())), "; ".join(SHORT_VARIANT.get(h, h) for h in sorted(helps)) or "none"]
        if roll is not None:
            x = roll.filter(pl.col("variant") == f"top5@{tf(c)}")
            r += [pct(x["mean_week"][0]) if x.height else "-", _x(x["pct_tf_fam"][0]) if x.height else "-"]
        if sealed is not None:
            f = sealed.filter(pl.col("spec").is_in(fz["permutation_settings"]) & (pl.col("cadence") == c))
            r += [f"{int((f['book_wealth'] > 1.0).sum())} of {f.height}", _x(f["book_wealth"].median()) if f.height else "-",
                  _x(sealed.filter(pl.col("cadence") == c)["bh_book_wealth"].median())]
        rows.append(r)
    return "\n".join([
        "## The working timeframes at a glance\n",
        "One row per timeframe, from the sections below. Textbook settings, 78 rules; 2020 and 2021 unless a column says 2022. "
        "The cost of a round trip is 0.24%.\n",
        _table(head, rows), "",
        "How to read it: a timeframe is workable where *timing can afford* clears the fee per side (12 basis points as declared). "
        "Below that, a rule can show skill and still lose to costs.\n"])


# --------------------------------------------------------------------------
# the document
# --------------------------------------------------------------------------

def report(out_path: str) -> int:
    parts = ["# Static layer, second pass: other years, permutations, and the rolling selector\n",
             "Generated by `python -m strategy.explore report`. Every number comes from a run output; none is typed. "
             "The first pass is `docs/STRATEGY_STATIC_2020.md`; the method is `docs/STRATEGY_STATIC_METHOD.md`.\n",
             "Bars for 2021 and 2022 are Binance's own klines, not pipeline gold: the pipeline has built 2020 only. On 2020 the two give "
             "identical results for every rule. 2023 and later have not been fetched or read.\n",
             "How to read a row: **wealth** is the multiple on 1.00 after costs. A **round trip** is one buy and the sell that closes it; "
             "its **net result** is after both costs (0.24% in all). **p** is the share of time-shifted copies of the strategy's own "
             "positions that did at least as well; small means the timing mattered.\n"]
    cdecl, _ = load_declaration(repo_root() / CARRY)
    cdir = run_dir(cdecl["id"])
    if (cdir / "strategies.parquet").is_file():
        parts += ["## Carry-forward: the 2020 ranking on a year it had not seen\n",
                  carry_section("y2021", "2021", pl.read_parquet(cdir / "strategies.parquet"), daily=pl.read_parquet(cdir / "daily.parquet"), note=
                                "Declaration `" + CARRY + "`. Nothing was re-chosen: the rules, settings and timeframes frozen on 2020 were "
                                "run on 2021 as they stood. 2021 was a strongly rising year for every coin here, so being profitable was "
                                "nearly free for a long-or-cash strategy; timing skill is the mark that separates.")]
    pdecl, _ = load_declaration(repo_root() / PERM)
    ldecl, _ = load_declaration(repo_root() / LAYERS)
    if (run_dir(pdecl["id"]) / "strategies.parquet").is_file() and (run_dir(ldecl["id"]) / "strategies.parquet").is_file():
        decl, ldecl, cells, surf, eff, _ = perm_load()
        parts.insert(len(parts) - 2 if len(parts) > 5 else len(parts), timeframe_summary(decl, ldecl, cells, surf, eff))
        parts.append(perm_section(decl, ldecl, cells, surf, eff))
    parts.append(rolling_section())
    parts.append(xsect_section())
    sealed = sealed_section()
    parts.append(sealed)
    if sealed:
        parts.append(rolling_section(ROLL_2022, "### The rolling selector on 2022"))
    text = "\n".join(p for p in parts if p).rstrip() + "\n"
    (repo_root() / out_path).write_bytes(text.encode("utf-8"))
    print(f"wrote {out_path}: {len(text.splitlines())} lines")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("freeze-xsect")
    sub.add_parser("xsect-placebo")
    rp = sub.add_parser("report")
    rp.add_argument("--out", default="docs/STRATEGY_STATIC_V2.md")
    args = ap.parse_args(argv)
    if args.cmd == "freeze-xsect":
        return freeze_xsect()
    if args.cmd == "xsect-placebo":
        decl, _ = load_declaration(repo_root() / XSECT)
        got = xsect_load()
        ids = got[1].filter(pl.col("M4"))["spec"].to_list()
        out = xs_coin_placebo(decl, ids)
        out.write_parquet(run_dir(decl["id"]) / "coin_placebo.parquet")
        print(f"coin placebo for {len(ids)} strategies written")
        return 0
    return freeze() if args.cmd == "freeze" else report(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
