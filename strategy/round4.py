"""Round four of the static layer: entries and exits.

    python -m strategy.round4 report            # writes docs/STRATEGY_STATIC_V4.md

Reads the outputs of the declared entry and exit study
(``config/static_exits_v1.yaml``): the surface run under
``runs/surface/static_exits_v1/`` and the trip table under
``runs/trips/static_exits_v1/``. Nothing is scored here. Timeframe is the
first axis of every table. The three years are 2020, 2021 and 2022; 2023 is
sealed and this module never reads it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.paths import repo_root
from strategy import feed, surface
from strategy import round3 as r3
from strategy import spec as sp
from strategy import trips as tr
from strategy.census import load_declaration
from strategy.round3 import SHORT, YEARS, bp, num, pc, table, tf

EXITS = "config/static_exits_v1.yaml"
ITEMS = ["time12", "time48", "trail3", "trail5", "pct5", "tp3_sl1.5", "tp1.5_sl3"]
ITEM_TEXT = {"own": "The rule's own exit", "time12": "Out after 12 bars", "time48": "Out after 48 bars",
             "trail3": "Trailing stop, 3 ATR", "trail5": "Trailing stop, 5 ATR", "pct5": "Trailing stop, 5%",
             "tp3_sl1.5": "Target 3 ATR, stop 1.5 ATR", "tp1.5_sl3": "Target 1.5 ATR, stop 3 ATR"}
BRACKETS = {"tp3_sl1.5": (3.0, 1.5), "tp1.5_sl3": (1.5, 3.0)}      # item: (target, stop) in ATR
FAMS = ["trend_ma", "trend_osc", "breakout", "volume", "reversion", "control"]
FAM_TEXT = {"trend_ma": "Moving-average rules", "trend_osc": "Trend oscillators", "breakout": "Channels and breakouts",
            "volume": "Volume and order flow", "reversion": "Mean reversion", "control": "Controls (no skill by construction)"}
CADS = ["time_5m", "time_15m", "time_30m", "time_1h", "time_2h", "time_4h"]
MIN_ITEMS = 4                      # an entry carries when at least this many of its seven items pass
SHARE = 0.6                        # an exit helps when at least this share of a family's entries improve
GOALS = {1: 0.01, 3: 0.02, 7: 0.03}    # window in days: the return goal
BANDS = [(0.0, 2.0, "under 2h"), (2.0, 24.0, "2h to 24h"), (24.0, 168.0, "1 to 7 days"), (168.0, float("inf"), "over 7 days")]
HOUR_MS = 3_600_000


def trips_dir() -> Path:
    return repo_root() / "runs" / "trips" / "static_exits_v1"


# --------------------------------------------------------------------------
# the surface run: marks per spec, with its base and its menu item
# --------------------------------------------------------------------------

def with_hold(cells: pl.DataFrame, hold_cells: pl.DataFrame) -> pl.DataFrame:
    """The run's cells with buy and hold of the same coins, timeframes and
    periods added from another run on the same bars. Refuses if the two runs
    disagree on what holding a coin made."""
    key = ["cadence", "instrument", "period"]
    a = cells.select(key + ["bh_wealth"]).unique(key)
    b = hold_cells.select(key + [pl.col("bh_wealth").alias("other")])
    j = a.join(b, on=key, how="inner")
    if j.height != a.height or not ((j["bh_wealth"] - j["other"]).abs() <= 1e-9 * j["bh_wealth"].abs()).all():
        raise ValueError("buy and hold of the two runs does not agree: they did not read the same bars")
    return pl.concat([cells, hold_cells.select(cells.columns)])


def load() -> dict | None:
    got = r3.load(EXITS)
    other = r3.load(r3.VOTE)
    if got is None or other is None:
        return None
    decl, cells, strategies, rate = got
    hold = other[1].filter(pl.col("rule") == sp.HOLD)
    w = r3.marks(r3.wide(strategies, with_hold(cells, hold), rate), int(decl["eligibility"]["min_round_trips"]))
    place = tr.spec_table(decl, surface.specs_of(decl)).select("spec", "base", "item")
    return {"decl": decl, "cells": cells, "rate": rate, "w": w.join(place, on="spec", how="inner"),
            "hold": other[2].filter(pl.col("rule") == sp.HOLD)}


def entries(w: pl.DataFrame) -> pl.DataFrame:
    """One row per entry (a rule setting on a timeframe): how many of its
    seven menu items pass the three-year rule, whether it carries, and whether
    each time item has the skill mark."""
    it = w.filter(pl.col("item") != "own")
    timing = lambda name: ((pl.col("item") == name) & pl.col("skill") & pl.col("enough")).any()   # noqa: E731
    g = it.group_by("base").agg(
        pl.col("family").first(), pl.col("cadence").first(), pl.col("setting").first(), pl.len().alias("items"),
        pl.col("passes").sum().alias("items_pass"), (pl.col("skill") & pl.col("enough")).sum().alias("items_skill"),
        (pl.col("robust") & pl.col("enough")).sum().alias("items_robust"),
        timing("time12").alias("timing12"), timing("time48").alias("timing48"),
        *[pl.col(f"book_wealth_{y}").log().median().exp().alias(f"menu_wealth_{y}") for y in YEARS],
        *[pl.col(f"net_trip_{y}").median().alias(f"menu_net_trip_{y}") for y in YEARS])
    own = w.filter(pl.col("item") == "own").select(
        "base", pl.col("passes").alias("own_passes"), *[pl.col(f"book_wealth_{y}").alias(f"own_wealth_{y}") for y in YEARS])
    return g.join(own, on="base", how="left").with_columns((pl.col("items_pass") >= MIN_ITEMS).alias("carries"))


def exit_pairs(w: pl.DataFrame) -> pl.DataFrame:
    """Each menu item beside the baseline of the same entry: the change in
    book wealth (log) and in the summed result before costs, per year."""
    cols = [f"{m}_{y}" for m in ("book_wealth", "gross", "trips", "time_in_market") for y in YEARS] + ["eligible"]
    own = w.filter(pl.col("item") == "own").select("base", *[pl.col(c).alias("own_" + c) for c in cols])
    j = w.filter(pl.col("item") != "own").join(own, on="base", how="inner").filter(pl.col("eligible") & pl.col("own_eligible"))
    return j.with_columns(
        *[(pl.col(f"book_wealth_{y}").log() - pl.col(f"own_book_wealth_{y}").log()).alias(f"d_logw_{y}") for y in YEARS],
        *[(pl.col(f"gross_{y}") - pl.col(f"own_gross_{y}")).alias(f"d_gross_{y}") for y in YEARS],
        (sum(pl.col(f"trips_{y}") for y in YEARS) / sum(pl.col(f"own_trips_{y}") for y in YEARS)).alias("trip_ratio"))


def exit_effects(pairs: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """Per rule family, timeframe and item: the median paired change and the
    share of entries that improve, per year, and the verdict."""
    by = by or ["family", "cadence", "item"]
    g = pairs.group_by(by).agg(
        pl.len().alias("pairs"), pl.col("trip_ratio").median(),
        *[pl.col(f"d_logw_{y}").median().alias(f"med_{y}") for y in YEARS],
        *[(pl.col(f"d_logw_{y}") > 0).mean().alias(f"share_{y}") for y in YEARS],
        *[pl.col(f"d_gross_{y}").median().alias(f"gross_{y}") for y in YEARS])
    return g.with_columns(pl.all_horizontal(
        [(pl.col(f"med_{y}") > 0) & (pl.col(f"share_{y}") >= SHARE) & (pl.col(f"gross_{y}") > 0) for y in YEARS]).alias("helps"))


def coin_spread(cells: pl.DataFrame, ids: list[str]) -> pl.DataFrame:
    """Per spec: on how many of its eligible coins the three-year result is above 1."""
    c = cells.filter(pl.col("spec").is_in(ids) & pl.col("period").is_in(YEARS) & pl.col("eligible"))
    per = c.group_by(["spec", "instrument"]).agg(pl.col("wealth").log().sum().alias("logw"), pl.len().alias("years"))
    per = per.filter(pl.col("years") == len(YEARS))
    return per.group_by("spec").agg((pl.col("logw") > 0).sum().alias("coins_up"), pl.len().alias("coins"))


# --------------------------------------------------------------------------
# the trip table
# --------------------------------------------------------------------------

def scan_trips(cadence: str) -> pl.LazyFrame | None:
    p = trips_dir() / f"trips_{cadence}.parquet"
    if not p.is_file():
        return None
    names = pl.read_parquet(trips_dir() / "specs.parquet").select("spec", "family", "item", "base")
    return pl.scan_parquet(p).join(names.lazy(), on="spec", how="inner")


HAS_ATR = pl.col("atr_frac").is_finite() & (pl.col("atr_frac") > 0)      # NaN while ATR(22) warms up; polars ranks NaN above every number


def in_atr(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Best and worst excursion and the gross result, in units of the ATR at
    the decision. The excursions are against the entry fill; the ATR is a
    share of the deciding close, so the entry fill is put on that base."""
    unit = pl.col("atr_frac") * pl.col("decision_close") / pl.col("entry_price")
    return lf.filter(HAS_ATR).with_columns(
        (pl.col("best") / unit).alias("best_atr"), (pl.col("worst") / unit).alias("worst_atr"), (pl.col("gross") / unit).alias("gross_atr"))


def excursion_table(lf: pl.LazyFrame, by: list[str]) -> pl.DataFrame:
    """Per group: how far trades went for and against, in ATR, whether the
    worst came before the best, and how far against them winners went."""
    win = pl.col("net") > 0
    return in_atr(lf).group_by(by).agg(
        pl.len().alias("trips"), win.mean().alias("win_rate"),
        pl.col("best_atr").median().alias("best_med"), pl.col("worst_atr").median().alias("worst_med"),
        (pl.col("bars_to_worst") < pl.col("bars_to_best")).mean().alias("worst_first"),
        pl.col("worst_atr").filter(win).quantile(0.10).alias("winners_worst_p10"),
        pl.col("worst_atr").filter(win).median().alias("winners_worst_med"),
        pl.col("best_atr").filter(~win).median().alias("losers_best_med"),
        pl.col("bars_to_best").filter(win).median().alias("winners_bars_to_best"),
        pl.col("bars").filter(win).median().alias("winners_bars"), pl.col("bars").filter(~win).median().alias("losers_bars"),
    ).collect()


def how_ended(lf: pl.LazyFrame, item: str) -> pl.LazyFrame:
    """For a bracket item: which exit fired on each trip, from the close that
    decided the exit, and the fill against the level that fired."""
    target, stop = BRACKETS[item]
    up = pl.col("decision_close") * (1.0 + target * pl.col("atr_frac"))
    down = pl.col("decision_close") * (1.0 - stop * pl.col("atr_frac"))
    kind = pl.when(pl.col("last_close") >= up).then(pl.lit("target")).when(pl.col("last_close") <= down).then(pl.lit("stop")).otherwise(pl.lit("time"))
    atr_px = pl.col("atr_frac") * pl.col("decision_close")
    return lf.filter((pl.col("item") == item) & HAS_ATR).with_columns(kind.alias("ended")).with_columns(
        pl.when(pl.col("ended") == "target").then((pl.col("exit_price") - up) / atr_px)
        .when(pl.col("ended") == "stop").then((pl.col("exit_price") - down) / atr_px).alias("past_level_atr"),
        pl.when(pl.col("ended") == "target").then((pl.col("last_close") - up) / atr_px)
        .when(pl.col("ended") == "stop").then((pl.col("last_close") - down) / atr_px).alias("close_past_level_atr"),
        (pl.col("touch_bars") >= 0).alias("touched"))


def bracket_table(lf: pl.LazyFrame, item: str, by: list[str]) -> pl.DataFrame:
    e = how_ended(lf, item)
    return e.group_by(by).agg(
        pl.len().alias("trips"),
        *[(pl.col("ended") == k).mean().alias(f"share_{k}") for k in ("target", "stop", "time")],
        *[pl.col("net").filter(pl.col("ended") == k).mean().alias(f"net_{k}") for k in ("target", "stop", "time")],
        pl.col("past_level_atr").filter(pl.col("ended") == "target").mean().alias("fill_past_target"),
        pl.col("past_level_atr").filter(pl.col("ended") == "stop").mean().alias("fill_past_stop"),
        pl.col("close_past_level_atr").filter(pl.col("ended") == "stop").mean().alias("close_past_stop"),
        pl.col("touched").mean().alias("touched"),
        (pl.col("touched") & (pl.col("ended") != "target")).mean().alias("touched_not_taken"),
        pl.col("net").filter(pl.col("touched") & (pl.col("ended") != "target")).mean().alias("net_touched_not_taken"),
        pl.col("net").mean().alias("net"), pl.col("atr_frac").median().alias("atr_frac"),
    ).collect()


def horizon_table(lf: pl.LazyFrame, cadence: str, by: list[str]) -> pl.DataFrame:
    """Clock time held: the median, winners against losers, and the share of
    trips and of the summed result in each band."""
    hours = pl.col("bars") * (feed.WIDTH_MS[cadence] / HOUR_MS)
    win = pl.col("net") > 0
    aggs = [pl.len().alias("trips"), hours.median().alias("hold_med"), hours.filter(win).median().alias("hold_win"),
            hours.filter(~win).median().alias("hold_loss"), pl.col("net").sum().alias("net_sum")]
    for lo, hi, name in BANDS:
        inb = (hours >= lo) & (hours < hi)
        aggs += [inb.mean().alias(f"trips[{name}]"), pl.col("net").filter(inb).sum().alias(f"net[{name}]")]
    return lf.group_by(by).agg(aggs).collect()


# --------------------------------------------------------------------------
# return goals
# --------------------------------------------------------------------------

def year_of_day(day: pl.Expr) -> pl.Expr:
    return (pl.lit(dt.date(1970, 1, 1)) + pl.duration(days=day)).dt.year()


def goal_shares(days: pl.DataFrame | pl.LazyFrame, by: list[str]) -> pl.DataFrame:
    """Per group and year: the share of days, of three-day windows and of
    seven-day windows at or above the goal, and at or below the same size of
    loss. Windows step one day and are compounded from the day results inside
    one year. Needs columns ``by``, ``day`` and ``ret``."""
    lf = days.lazy().with_columns(year_of_day(pl.col("day")).alias("year"), pl.col("ret").log1p().alias("lr")).sort(by + ["day"])
    keys = by + ["year"]
    aggs = [pl.len().alias("days"), pl.col("ret").mean().alias("mean_day")]
    for n, goal in GOALS.items():
        r = pl.col("lr").rolling_sum(n).over(keys).exp() - 1.0 if n > 1 else pl.col("ret")
        lf = lf.with_columns(r.alias(f"w{n}"))
        aggs += [(pl.col(f"w{n}") >= goal).mean().alias(f"up{n}"), (pl.col(f"w{n}") <= -goal).mean().alias(f"down{n}")]
    return lf.group_by(keys).agg(aggs).collect()


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------

def _three(r: dict, col: str, fmt=num) -> str:
    return " / ".join(fmt(r.get(f"{col}_{y}")) for y in YEARS)


def _real(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("family") != "control")


def _order(df: pl.DataFrame, extra: list[str] | None = None) -> pl.DataFrame:
    df = df.with_columns(pl.col("cadence").replace_strict({c: i for i, c in enumerate(CADS)}, default=99).alias("_c"))
    keys = ["_c"]
    if "family" in df.columns:
        df = df.with_columns(pl.col("family").replace_strict({f: i for i, f in enumerate(FAMS)}, default=99).alias("_f"))
        keys.append("_f")
    if "item" in df.columns:
        df = df.with_columns(pl.col("item").replace_strict({k: i for i, k in enumerate(["own"] + ITEMS)}, default=99).alias("_i"))
        keys.append("_i")
    return df.sort(keys + (extra or [])).drop([k for k in ("_c", "_f", "_i") if k in df.columns])


def menu_section(w: pl.DataFrame) -> str:
    """Per timeframe and item, the typical real entry and the typical control entry."""
    L = ["## The menu, timeframe by timeframe\n",
         "Each row is the median over the 78 textbook entries of one timeframe with one exit; the controls' median is in the last "
         "columns. Wealth is the ten-coin book at the end of 2020 / 2021 / 2022, each year started at 1.00. The result per trade is "
         "after costs, in basis points (100 = 1%).\n"]
    g = w.with_columns((pl.col("family") == "control").alias("ctl")).group_by(["cadence", "item", "ctl"]).agg(
        pl.len().alias("n"),
        *[pl.col(f"book_wealth_{y}").median().alias(f"w_{y}") for y in YEARS],
        *[pl.col(f"net_trip_{y}").median().alias(f"e_{y}") for y in YEARS],
        (sum(pl.col(f"wins_{y}") for y in YEARS) / sum(pl.col(f"trips_{y}") for y in YEARS)).median().alias("win"),
        pl.col("trips").median().alias("trips"),
        pl.mean_horizontal([pl.col(f"time_in_market_{y}") for y in YEARS]).median().alias("tim"),
        *[(pl.col(f"p_pooled_{y}") <= 0.10).mean().alias(f"s_{y}") for y in YEARS])
    for c in CADS:
        rows = []
        for item in ["own"] + ITEMS:
            a = g.filter((pl.col("cadence") == c) & (pl.col("item") == item) & ~pl.col("ctl"))
            b = g.filter((pl.col("cadence") == c) & (pl.col("item") == item) & pl.col("ctl"))
            if not a.height:
                continue
            r, k = a.row(0, named=True), (b.row(0, named=True) if b.height else {})
            rows.append([ITEM_TEXT[item], _three(r, "w"), _three(r, "e", bp), pc(r["win"]), f"{r['trips']:.0f}", pc(r["tim"]),
                         _three(r, "s", pc), _three(k, "w"), _three(k, "e", bp), _three(k, "s", pc)])
        if rows:
            L += [f"**{tf(c)}**\n",
                  table(["Exit", "Wealth 20 / 21 / 22", "Per trade, bp", "Win rate", "Trips, 3 years", "Time in market",
                         "Share with timing skill (p <= 0.10)", "Controls: wealth", "Controls: per trade, bp", "Controls: share with skill"], rows), ""]
    return "\n".join(L)


def timing_section(ent: pl.DataFrame, w: pl.DataFrame) -> str:
    L = ["## Is there value in the entry?\n",
         "The two time-stop items have no price exit: enter when the rule turns on, leave 12 or 48 bars later. The shift test slides "
         "those same entries to other dates of the same year. An entry *has timing* at a horizon when that item carries the skill "
         f"mark of the three-year rule (the three yearly p-values combined at most {r3.P_SKILL}, and the 2022 p-value at most "
         f"{r3.P_LAST}). The yearly columns are the share of entries with p at most 0.10 in that year, where 10% is luck.\n"]
    rows = []
    t = w.filter(pl.col("item").is_in(["time12", "time48"]))
    for c in CADS:
        for fam in FAMS:
            e = ent.filter((pl.col("cadence") == c) & (pl.col("family") == fam))
            if not e.height:
                continue
            row = [tf(c), FAM_TEXT[fam], str(e.height)]
            for item, col in (("time12", "timing12"), ("time48", "timing48")):
                x = t.filter((pl.col("cadence") == c) & (pl.col("family") == fam) & (pl.col("item") == item))
                row += [str(int(e[col].sum())), " / ".join(pc(float((x[f"p_pooled_{y}"] <= 0.10).mean())) for y in YEARS),
                        " / ".join(bp(float(x[f"net_trip_{y}"].median())) for y in YEARS)]
            rows.append(row)
    L += [table(["Timeframe", "Family", "Entries", "Timing at 12 bars", "p <= 0.10 in 20 / 21 / 22", "Per trade, bp",
                 "Timing at 48 bars", "p <= 0.10 in 20 / 21 / 22", "Per trade, bp"], rows), ""]
    return "\n".join(L)


def carries_section(ent: pl.DataFrame, w: pl.DataFrame, cells: pl.DataFrame) -> tuple[str, pl.DataFrame]:
    L = ["## Which entries carry\n",
         f"An entry carries when at least {MIN_ITEMS} of its seven menu items pass the three-year rule (robust and skill, with enough "
         "trades): the median of the menu, never its best item. The fourteen controls per timeframe go through the same rule.\n"]
    rows = []
    for c in CADS:
        e = ent.filter(pl.col("cadence") == c)
        real, ctl = e.filter(pl.col("family") != "control"), e.filter(pl.col("family") == "control")
        rows.append([tf(c), f"{int(real['carries'].sum())} of {real.height}", f"{int(ctl['carries'].sum())} of {ctl.height}",
                     f"{int((real['items_pass'] >= 1).sum())}", f"{int((ctl['items_pass'] >= 1).sum())}",
                     f"{int(real['own_passes'].sum())}", f"{int(ctl['own_passes'].sum())}"])
    L += [table(["Timeframe", "Entries that carry", "Controls that carry", "Entries with at least one passing item",
                 "Controls with at least one", "Entries whose own exit passes", "Controls whose own exit passes"], rows), ""]
    car = _order(ent.filter(pl.col("carries")), ["setting"])
    cand = w.filter(pl.col("base").is_in(car["base"].to_list()) & pl.col("passes") & (pl.col("item") != "own"))
    if car.height:
        spread = coin_spread(cells, cand["spec"].to_list())
        L += ["The entries that carry, with the median of their seven items and their own exit beside it:\n"]
        rows = []
        for r in car.iter_rows(named=True):
            its = _order(cand.filter(pl.col("base") == r["base"]))
            sp_ = spread.filter(pl.col("spec").is_in(its["spec"].to_list()))
            rows.append([tf(r["cadence"]), f"`{r['setting']}`", FAM_TEXT[r["family"]], f"{r['items_pass']} of {r['items']}",
                         ", ".join(its["item"].to_list()), _three(r, "menu_wealth"), _three(r, "menu_net_trip", bp), _three(r, "own_wealth"),
                         "yes" if r["own_passes"] else "no",
                         f"{int(sp_['coins_up'].median())} of {int(sp_['coins'].median())}" if sp_.height else "-"])
        L += [table(["Timeframe", "Entry", "Family", "Items passing", "Which", "Median item: wealth 20 / 21 / 22", "Median item: per trade, bp",
                     "Own exit: wealth", "Own exit passes", "Coins up over three years (median passing item)"], rows), ""]
    return "\n".join(L), cand


def exits_section(eff: pl.DataFrame) -> str:
    L = ["## Which exit helps which kind of entry\n",
         "Each item is paired with the rule's own exit on the same entry. *Change* is the median over a family's entries of the change "
         f"in book wealth (log, so +0.10 is about 10% more wealth that year). An exit *helps* a family at a timeframe when, in each "
         f"of the three years, that median is above zero, at least {SHARE:.0%} of the entries improve, and the result before costs "
         "improves too. The control rows are what the exit does to random entries.\n"]
    for c in CADS:
        rows = []
        for r in _order(eff.filter(pl.col("cadence") == c)).iter_rows(named=True):
            rows.append([FAM_TEXT[r["family"]], ITEM_TEXT[r["item"]], str(r["pairs"]), _three(r, "med", r3._signed), _three(r, "share", pc),
                         _three(r, "gross", r3._signed), num(r["trip_ratio"]), "**helps**" if r["helps"] else "no"])
        if rows:
            L += [f"**{tf(c)}**\n",
                  table(["Family", "Exit", "Entries", "Change 20 / 21 / 22", "Share improving", "Change before costs", "Trips against own exit", "Verdict"], rows), ""]
    return "\n".join(L)


def sizes_section() -> str:
    L = ["## What the levels are in percent\n",
         "A level of k ATR is a different percentage on each timeframe and coin. The median ATR(22) at the deciding close, as a share "
         "of price, over all trades of the baseline rules, and what the menu's levels come to:\n"]
    rows = []
    for c in CADS:
        lf = scan_trips(c)
        if lf is None:
            continue
        a = lf.filter((pl.col("item") == "own") & HAS_ATR).select(
            pl.col("atr_frac").median().alias("med"), pl.col("atr_frac").quantile(0.1).alias("lo"), pl.col("atr_frac").quantile(0.9).alias("hi")).collect().row(0, named=True)
        rows.append([tf(c), pc(a["med"], 2), f"{pc(a['lo'], 2)} to {pc(a['hi'], 2)}", pc(1.5 * a["med"], 2), pc(3 * a["med"], 2), pc(5 * a["med"], 2)])
    L += [table(["Timeframe", "Median ATR(22)", "Middle 80% of trades", "1.5 ATR", "3 ATR", "5 ATR"], rows), ""]
    return "\n".join(L)


def brackets_section() -> str:
    L = ["## Targets, stops, and fills\n",
         "For the two bracket items, pooled over the real entries of a timeframe: how trades ended, what each ending made after costs, "
         "and where the fill landed against the level. Exits are decided on a close and filled at the next open, so a stop fills past "
         "its level; *fill past the stop* is that distance in ATR (negative is worse than the level). *High touched the target* counts "
         "trades where a bar's high reached the target while the trade was held; *touched, not taken* is the share where it did and "
         "the trade still did not end on the target, with what those trades made. A resting limit order would have been filled on "
         "those; nothing here books that fill.\n"]
    for item in BRACKETS:
        rows = []
        for c in CADS:
            lf = scan_trips(c)
            if lf is None:
                continue
            t = bracket_table(lf.filter(pl.col("family") != "control"), item, ["cadence"])
            if not t.height:
                continue
            r = t.row(0, named=True)
            rows.append([tf(c), f"{r['trips']:,}", " / ".join(pc(r[f"share_{k}"]) for k in ("target", "stop", "time")),
                         " / ".join(bp(r[f"net_{k}"]) for k in ("target", "stop", "time")), bp(r["net"]),
                         num(r["fill_past_stop"]), num(r["close_past_stop"]), num(r["fill_past_target"]),
                         pc(r["touched"]), pc(r["touched_not_taken"]), bp(r["net_touched_not_taken"])])
        if rows:
            L += [f"**{ITEM_TEXT[item]}**\n",
                  table(["Timeframe", "Trips", "Ended on target / stop / time", "Per trade, bp, by ending", "Per trade, bp, all",
                         "Fill past the stop, ATR", "Deciding close past the stop, ATR", "Fill past the target, ATR",
                         "High touched the target", "Touched, not taken", "Per trade, bp, touched and not taken"], rows), ""]
    return "\n".join(L)


def excursions_section() -> str:
    L = ["## How far trades go for and against\n",
         "The baseline rules (own exit), pooled over the ten coins in units of ATR(22) at the decision, against the entry fill. "
         "*Worst first* is the share of trades whose lowest point came before their highest. *Winners went against by* is how far "
         "below the entry the typical winner fell, and the depth only one winner in ten exceeded. These are the raw material for "
         "setting a stop from past trades; nothing here is calibrated yet.\n"]
    rows = []
    for c in CADS:
        lf = scan_trips(c)
        if lf is None:
            continue
        t = excursion_table(lf.filter(pl.col("item") == "own"), ["cadence", "family"])
        for r in _order(t).iter_rows(named=True):
            rows.append([tf(c), FAM_TEXT[r["family"]], f"{r['trips']:,}", pc(r["win_rate"]), num(r["best_med"]), num(r["worst_med"]),
                         pc(r["worst_first"]), num(r["winners_worst_med"]), num(r["winners_worst_p10"]), num(r["losers_best_med"]),
                         f"{r['winners_bars']:.0f} / {r['losers_bars']:.0f}"])
    L += [table(["Timeframe", "Family", "Trips", "Win rate", "Median best, ATR", "Median worst, ATR", "Worst first",
                 "Winners went against by (median), ATR", "One winner in ten went against by more than, ATR",
                 "Losers' median best, ATR", "Bars held: winners / losers"], rows), ""]
    return "\n".join(L)


def horizon_section() -> str:
    L = ["## How long trades last\n",
         "Clock time held, per timeframe and exit, over the real entries. Hold time is an outcome, known only after the trade. A rule "
         "that cuts losers and lets winners run always shows short losers and long winners; that is not a reason to skip short "
         "trades, which nobody can do in advance.\n"]
    rows = []
    for c in CADS:
        lf = scan_trips(c)
        if lf is None:
            continue
        t = horizon_table(lf.filter(pl.col("family") != "control"), c, ["cadence", "item"])
        for r in _order(t).iter_rows(named=True):
            shares = " / ".join(pc(r[f"trips[{n}]"]) for _, _, n in BANDS)
            nets = " / ".join(bp(r[f"net[{n}]"] / (r[f"trips[{n}]"] * r["trips"])) if r[f"trips[{n}]"] else "-" for _, _, n in BANDS)
            rows.append([tf(c), ITEM_TEXT[r["item"]], f"{r['hold_med']:.1f}h", f"{r['hold_win']:.1f}h / {r['hold_loss']:.1f}h", shares, nets])
    L += [table(["Timeframe", "Exit", "Median hold", "Winners / losers", "Trips: under 2h / 2h-24h / 1-7d / over 7d",
                 "Result per trip in each band, bp"], rows), ""]
    return "\n".join(L)


def goals_section(w: pl.DataFrame, hold_daily: pl.DataFrame | None) -> str:
    L = ["## Return goals\n",
         "The owner's goals are +1% in a day, +2% in three days and +3% in a week, as goals and not floors. For the ten-coin book of "
         "each entry and exit, the share of days (and of overlapping three-day and seven-day windows) that reached the goal, beside "
         "the share that lost as much. Each cell is the median over the real entries of the timeframe, for 2020 / 2021 / 2022. "
         "Holding the ten coins is the first row of each block. This is a lens: it favours whatever is in the market most, so it is "
         "read with the loss share beside it and never used as a pass mark.\n"]
    d = surface_daily()
    if d is None:
        return "\n".join(L + ["(the surface run's daily table is missing)\n"])
    g = goal_shares(d, ["spec"]).join(w.select("spec", "cadence", "family", "item"), on="spec", how="inner")
    med = _real(g).group_by(["cadence", "item", "year"]).agg(
        *[pl.col(k).median() for k in ("mean_day", "up1", "down1", "up3", "down3", "up7", "down7")])
    hold = None if hold_daily is None else goal_shares(hold_daily, ["spec"]).with_columns(pl.col("spec").str.extract(r"\|(time_\w+)$").alias("cadence"))
    for c in CADS:
        rows = []
        if hold is not None:
            h = hold.filter(pl.col("cadence") == c)
            rows.append(["Holding the ten coins"] + _goal_cells(h))
        for item in ["own"] + ITEMS:
            m = med.filter((pl.col("cadence") == c) & (pl.col("item") == item))
            if m.height:
                rows.append([ITEM_TEXT[item]] + _goal_cells(m))
        if rows:
            L += [f"**{tf(c)}**\n",
                  table(["Exit", "Days at +1% or better", "Days at -1% or worse", "3 days at +2%", "3 days at -2%", "Week at +3%",
                         "Week at -3%", "Mean day"], rows), ""]
    return "\n".join(L)


def _goal_cells(g: pl.DataFrame) -> list[str]:
    by_year = {int(r["year"]): r for r in g.iter_rows(named=True)}
    cell = lambda k, fmt: " / ".join(fmt(by_year[y][k]) if y in by_year else "-" for y in (2020, 2021, 2022))   # noqa: E731
    return [cell("up1", pc), cell("down1", pc), cell("up3", pc), cell("down3", pc), cell("up7", pc), cell("down7", pc),
            cell("mean_day", lambda v: pc(v, 2))]


def surface_daily() -> pl.DataFrame | None:
    decl, _ = load_declaration(repo_root() / EXITS)
    p = r3.run_dir(decl["id"]) / "daily.parquet"
    return pl.read_parquet(p) if p.is_file() else None


def roster_section(w: pl.DataFrame) -> str:
    """The strategies named before the run: the three-year passers of round three, in every item."""
    frz = load_declaration(repo_root() / r3.FREEZE_2023)[0]
    ids = [i for i in frz.get("three_year_rule_bare", []) if isinstance(i, str)]
    L = ["## The roster named before the run\n",
         "The thirteen bare rules that passed the three-year rule in round three, each with its own exit and the seven items. A "
         "bold wealth triple is a cell that passes the three-year rule here.\n"]
    rows = []
    for base in ids:
        x = w.filter(pl.col("base") == base)
        if not x.height:
            continue
        row = [tf(x["cadence"][0]), f"`{x['setting'][0]}`"]
        for item in ["own"] + ITEMS:
            r = x.filter(pl.col("item") == item)
            if not r.height:
                row.append("-")
                continue
            r = r.row(0, named=True)
            cell = _three(r, "book_wealth")
            row.append(f"**{cell}**" if r["passes"] else cell)
        rows.append(row)
    L += [table(["Timeframe", "Entry"] + [ITEM_TEXT[i] for i in ["own"] + ITEMS], rows), ""]
    return "\n".join(L)


def diagnosis_section(ent: pl.DataFrame, eff: pl.DataFrame, w: pl.DataFrame) -> str:
    """One row per timeframe: the counts every later section breaks down."""
    L = ["## The diagnosis, one row per timeframe\n",
         "Counts are over the 78 textbook entries of a timeframe, with the 14 control entries in brackets. *Typical trade* is the "
         "median entry's result per round trip after costs, in basis points, for 2020 / 2021 / 2022: first with the rule's own exit, "
         "then the median over the seven menu items.\n"]
    rows = []
    for c in CADS:
        e = ent.filter(pl.col("cadence") == c)
        if not e.height:
            continue
        real, ctl = e.filter(pl.col("family") != "control"), e.filter(pl.col("family") == "control")
        count = lambda col: f"{int(real[col].sum())} ({int(ctl[col].sum())})"      # noqa: E731
        helped = eff.filter((pl.col("cadence") == c) & pl.col("helps") & (pl.col("family") != "control"))
        helped_ctl = eff.filter((pl.col("cadence") == c) & pl.col("helps") & (pl.col("family") == "control"))
        own = w.filter((pl.col("cadence") == c) & (pl.col("item") == "own") & (pl.col("family") != "control"))
        names = "; ".join(f"{FAM_TEXT[r['family']].lower()}: {r['item']}" for r in _order(helped).iter_rows(named=True)) or "none"
        rows.append([tf(c), count("timing12"), count("timing48"), count("carries"), names, str(helped_ctl.height),
                     " / ".join(bp(float(own[f"net_trip_{y}"].median())) for y in YEARS),
                     " / ".join(bp(float(real[f"menu_net_trip_{y}"].median())) for y in YEARS)])
    L += [table(["Timeframe", "Entries with timing at 12 bars", "At 48 bars", "Entries that carry", "Exits that help a family",
                 "Exits that help the controls", "Typical trade, own exit, bp", "Typical trade, menu median, bp"], rows), ""]
    return "\n".join(L)


HEAD = """# Static layer, round four: entries and exits

**Status (2026-11-29).** This round follows `docs/STRATEGY_STATIC_V3.md`. Crypto, long or cash, ten coins, 12 basis points a side, 5m to 4h, one setting for every coin. Each textbook rule is used as an entry only, ended by one of seven fixed exits, and set beside its own exit. The declaration is `config/static_exits_v1.yaml`. The pipeline session reviewed it before the run and recomputed all 58,777,490 round trips blind from its words: the trade counts and every time stamp matched, and the results agreed to within 5e-8. The three years 2020 to 2022 had been read before, so everything here is a hypothesis. 2023 is still not fetched or read.

## The short version

1. **On their own, the entries have almost no timing.** Enter when a rule turns on and leave 12 or 48 bars later, with no price exit. Then 11 of 936 entry-and-horizon tests carry the timing mark, about the rate luck gives; none of the 168 random-entry tests do. At 48 bars the typical rule's trade earns what a random entry earns: at 4h +4.1% / +6.3% / -2.3% per trade against +4.5% / +7.3% / -2.8% for the coin flips.
2. **Below 1h, the timing there is belongs to mean reversion.** Six of the seven entries with timing at 5m to 30m are mean-reversion rules: buy a dip, out within hours. This matches round three, where mean reversion was the family that kept its timing on 30 other coins.
3. **One entry carries across the menu: the short pullback in an uptrend (`rsi2_pullback`) at 30m.** Four of its seven exits pass the three-year rule: out after 12 bars, the 3 ATR trailing stop, and both target-and-stop brackets. The median of its seven exits ended the years at 1.87 / 2.64 / 0.73, against 0.93 / 1.44 / 0.61 with its own exit, which fails the rule. With its own exit the same rule passed at 1h and 2h in round three. It is up over the three years on 5 of the 8 coins with full history, and it still lost money in 2022.
4. **The best general exit is a wide trailing stop, and that is not timing.** At 1h to 4h, a 5 ATR trailing stop lifts the typical rule's rising years: at 4h 2.96 / 5.96 / 0.60, against 2.45 / 4.65 / 0.66 with its own exit. The coin-flip entries get a lift of similar size, smaller in 2020 and larger in 2021: to 2.33 / 5.11 / 0.50 from 2.20 / 3.43 / 0.45. A wide trail holds longer in a rising market. By the declared verdict, no exit helps any rule family at 1h or 2h. At 4h two help mean reversion: out after 12 bars, and the 3 ATR trail.
5. **Below 30m, exits that "help" turn heavy losses into smaller losses.** At 5m and 15m a fixed exit beats the rule's own exit for most moving-average, channel and volume rules, before costs as well as after, because the rule's own exit trades too often. Every one of them still loses money: the typical 5m rule ends every year at 0.3 or below with any exit.
6. **Target-and-stop brackets give the win rate and give up the expectancy.** A 1.5 ATR target with a 3 ATR stop wins 51% to 58% of trades at every timeframe. Its trades still lose money after costs below 2h, and earn +0.3% at 4h. The 3 ATR target with a 1.5 ATR stop ends on the stop in 54% to 61% of trades.
7. **A stop read on closes costs about half an ATR per stopped trade, and it is the close, not the gap.** Stopped trades fill 0.5 to 0.7 ATR beyond the stop level. Nearly all of that distance is already in the close that triggered the exit, not in the move to the next open. A stop order resting on the exchange would fill nearer its level. Targets fill 0.6 to 0.7 ATR beyond the level, in the trade's favour. A bar's high reached the target in 35% to 60% of bracket trades, and in 4% to 10% of trades it did so without the trade ending there; those trades lost 0.4% to 2.8%. Limit and stop orders are therefore worth measuring on finer bars. Nothing here books those fills.
8. **Measured in ATR, trades look the same at every timeframe.** That makes one setting comparable across coins and timeframes; whether it is usable on all of them is a separate result, not shown here. A moving-average or channel rule's typical winner first falls about 0.5 ATR below its entry, and one winner in ten falls more than 1.4 to 1.8 ATR; for oscillator and volume rules it is about 1.1 ATR. Random entries' winners fall further, about 1.9 to 2.0 ATR. A 3 ATR level is 1.1% of price at 5m, 2.0% at 15m, 2.9% at 30m and 4.1% at 1h, so the owner's 1% to 5% intraday goal is a move of about 3 ATR at 5m to 1h.
9. **No rule-and-exit book reaches +1% on as many days as holding the ten coins.** Holding reached it on 45% / 53% / 38% of days. The best of all 4,416 books came within about a point of that in each year (45% / 52% / 37%). The best were wide trails at 1h to 2h, at about 33% / 41% / 24%, with fewer -1% days than holding. The brackets give the fewest losing days and the fewest goal days. How often the goal is met follows the year more than the strategy, as expected.

10. **Where the textbook entries differ from random ones is in falls, not rises.** The pipeline session scored every trade against the moves found by its move finder (`review/`). At every timeframe the textbook entries catch about the same share of rises as random entries, 0.4 to 0.6, and get in later. They take about 0.37 to 0.42 of a fall, where random entries take 0.53 to 0.58. The menu exits lift random entries almost as much as real ones.

**What this adds up to.** At 1h to 4h, these rules make most of their money by being in a rising market, and the exit decides how much of that market they keep, not whether they beat it. The value that remains in the entry itself is small. It is concentrated in buying short dips inside an uptrend, where a quick or bracketed exit suits it better than the rule's own exit. For a quick-money lane that is the only lead this round. It is a hypothesis for 2023 or for forward paper trading, and nothing here supports calibrating exits per coin yet.

"""


TAIL = """## What was not done, and the limits of this round

- **2023 is unread.** The four cells of `rsi2_pullback` at 30m that pass, the only cells of an entry that carries, are written into `config/static_sealed_2023_exits.yaml` before that year is read, as the declaration requires. Whether to read the year is still the owner's decision.
- **Gates at the entry were not tried.** The round-three passers that sit behind a gate need them. That is a second declaration.
- **Finer stops and resting orders.** Every exit is read on a close and filled at the next open. The stop overshoot and the touched-target counts measure what that costs. Reading the same trades on 5m bars, or with an order resting at the level, is the next study, on the 30m pullback rule and the 1h and 4h rules only.
- **Per-coin calibration** (step two) would set stops from earlier trades' excursions. With so little timing in the entries, it has little to work with, and the excursion shapes in ATR are nearly the same across coins and timeframes. It is held until an entry with timing exists to calibrate.
- **One falling year.** 2022 is the only bear market in the data, and every exit lost money in it for the typical rule.
- **Costs.** 12 basis points a side, taker. The brackets' targets would be limit orders in practice; whether the account's real fee tier is lower for them is the owner's question from round three.
- **FX** is still waiting for certified data.
"""




def report(out_path: str) -> int:
    got = load()
    if got is None:
        print("the entry and exit run (or the round-three vote run it takes buy and hold from) has not finished")
        return 2
    w, cells = got["w"], got["cells"]
    ent = entries(w)
    eff = exit_effects(exit_pairs(w))
    carries, _ = carries_section(ent, w, cells)
    hold_daily = None
    hv = r3.run_dir(load_declaration(repo_root() / r3.VOTE)[0]["id"]) / "daily.parquet"
    if hv.is_file():
        hold_daily = pl.read_parquet(hv).filter(pl.col("spec").str.starts_with("hold()"))
    parts = [HEAD, diagnosis_section(ent, eff, w), timing_section(ent, w), carries, exits_section(eff), menu_section(w), roster_section(w), sizes_section(),
             brackets_section(), excursions_section(), horizon_section(), goals_section(w, hold_daily), TAIL]
    out = repo_root() / out_path
    out.write_bytes(("\n".join(p for p in parts if p).rstrip("\n") + "\n").encode("utf-8"))
    print(f"wrote {out}  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", default="docs/STRATEGY_STATIC_V4.md")
    args = ap.parse_args(argv)
    return report(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
