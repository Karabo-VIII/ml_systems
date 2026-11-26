"""Round-three analysis: the combined p-value, the exposure-matched measure,
and the three-year freeze rule."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from strategy import explore
from strategy import round3 as r3


def test_fisher_matches_the_two_value_form_and_the_reviewers_example():
    assert math.isclose(r3.fisher([0.2]), 0.2)
    assert math.isclose(r3.fisher([0.03, 0.4]), explore.fisher(0.03, 0.4))
    # two strong rising years and nothing in the falling year still combine to a tiny p: the reason for the 2022 guard
    assert 4e-5 < r3.fisher([0.001, 0.001, 0.5]) < 8e-5
    assert math.isclose(r3.fisher([1.0, 1.0, 1.0]), 1.0)
    assert np.isnan(r3.fisher([0.1, float("nan"), 0.2])) and np.isnan(r3.fisher([0.1, 0.0, 0.2]))
    a, b = r3.fisher([0.05, 0.05, 0.05]), r3.fisher([0.05, 0.05, 0.20])
    assert a < b < 0.05


def _cells() -> pl.DataFrame:
    rows = []
    for y, hold_gross in (("y2020", 1.0), ("y2021", 2.0), ("y2022", -1.2)):
        for inst in ("A", "B"):
            base = {"cadence": "time_4h", "instrument": inst, "period": y, "eligible": True}
            rows.append({**base, "spec": "hold()|time_4h", "sum_ret": hold_gross - 0.001, "cost_sum": 0.001, "time_in_market": 1.0})
            # in the market 40% of the time; before costs it makes -0.30 in the falling year, where exposure alone gives -0.48
            gross = {"y2020": 0.6, "y2021": 1.1, "y2022": -0.30}[y]
            rows.append({**base, "spec": "x|time_4h", "sum_ret": gross - 0.06, "cost_sum": 0.06, "time_in_market": 0.4})
    return pl.DataFrame(rows)


def test_afford_takes_the_exposure_out():
    af = r3.afford(_cells(), rate=0.0012)
    r = {row["period"]: row for row in af.filter(pl.col("spec") == "x|time_4h").iter_rows(named=True)}
    assert math.isclose(r["y2022"]["gross_excess"], -0.30 - 0.4 * -1.2)             # +0.18: lost less than its exposure
    assert math.isclose(r["y2020"]["gross_excess"], 0.6 - 0.4 * 1.0)
    turnover = 0.06 / 0.0012
    assert math.isclose(r["y2022"]["afford_timing"], 0.18 / turnover) and math.isclose(r["y2022"]["afford"], -0.30 / turnover)
    hold = af.filter(pl.col("spec") == "hold()|time_4h")
    assert np.allclose(hold["gross_excess"].to_numpy(), 0.0)                        # holding has no timing


def _wide(**over) -> pl.DataFrame:
    row = {"spec": "s", "eligible": True, "trips": 500, "years_up": 2, "excess_y2022": 0.1, "p_fisher": 0.005, "p_pooled_y2022": 0.15}
    row.update(over)
    return pl.DataFrame([row])


def test_the_three_year_rule():
    ok = r3.marks(_wide(), 100).to_dicts()[0]
    assert ok["robust"] and ok["skill"] and ok["enough"] and ok["passes"]
    for change, mark in (({"years_up": 1}, "robust"), ({"excess_y2022": -0.01}, "robust"), ({"excess_y2022": None}, "robust"),
                         ({"p_fisher": 0.02}, "skill"), ({"p_pooled_y2022": 0.5}, "skill"), ({"p_fisher": None}, "skill"),
                         ({"trips": 50}, "enough"), ({"eligible": False}, "enough")):
        got = r3.marks(_wide(**change), 100).to_dicts()[0]
        assert not got[mark] and not got["passes"], change


def test_expectancy_adds_up():
    df = pl.DataFrame([
        {"k": "a", "trips": 10, "wins": 4, "sum": 0.20, "sq": 0.1, "win_sum": 0.50, "loss_sum": -0.30, "bars": 100},
        {"k": "a", "trips": 30, "wins": 6, "sum": -0.10, "sq": 0.2, "win_sum": 0.50, "loss_sum": -0.60, "bars": 500},
    ])
    e = r3.expectancy(df, ["k"]).to_dicts()[0]
    assert e["trips"] == 40 and math.isclose(e["win_rate"], 0.25) and math.isclose(e["expectancy"], 0.10 / 40)
    assert math.isclose(e["mean_win"], 0.1) and math.isclose(e["mean_loss"], -0.03) and math.isclose(e["payoff"], 0.1 / 0.03)
    # expectancy is win rate x mean winner + loss rate x mean loser
    assert math.isclose(e["expectancy"], e["win_rate"] * e["mean_win"] + (1 - e["win_rate"]) * e["mean_loss"])
