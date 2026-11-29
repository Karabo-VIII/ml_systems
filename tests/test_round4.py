"""Round-four analysis: an entry carries on the median of its menu, an exit
helps only if it improves before costs too, a bracket's ending is read from
the deciding close, and goal windows are compounded from days inside a year."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from strategy import round4 as r4
from strategy.round3 import YEARS


def _w(rows: list[dict]) -> pl.DataFrame:
    base = {"family": "breakout", "cadence": "time_4h", "setting": "x(1)", "eligible": True, "enough": True,
            "robust": True, "skill": True, "passes": True, "trips": 300}
    for y in YEARS:
        base.update({f"book_wealth_{y}": 1.2, f"net_trip_{y}": 0.002, f"gross_{y}": 0.30, f"trips_{y}": 100, f"time_in_market_{y}": 0.4})
    return pl.DataFrame([{**base, **r} for r in rows])


def test_an_entry_carries_on_four_of_seven_items_and_timing_is_read_from_the_time_items():
    rows = [{"spec": "a|own", "base": "a", "item": "own", "passes": False}]
    for i, item in enumerate(r4.ITEMS):                       # entry a: four items pass, time12 has skill, time48 does not
        rows.append({"spec": f"a|{item}", "base": "a", "item": item, "passes": i < 4, "skill": item != "time48"})
    rows.append({"spec": "b|own", "base": "b", "item": "own", "passes": True})
    for i, item in enumerate(r4.ITEMS):                       # entry b: three items pass; skill without enough trades is not timing
        rows.append({"spec": f"b|{item}", "base": "b", "item": item, "passes": i < 3, "enough": item != "time12"})
    e = {r["base"]: r for r in r4.entries(_w(rows)).iter_rows(named=True)}
    assert e["a"]["items"] == 7 and e["a"]["items_pass"] == 4 and e["a"]["carries"]
    assert e["a"]["timing12"] and not e["a"]["timing48"] and not e["a"]["own_passes"]
    assert e["b"]["items_pass"] == 3 and not e["b"]["carries"] and e["b"]["own_passes"]
    assert not e["b"]["timing12"] and e["b"]["timing48"]


def test_an_exit_helps_only_when_it_improves_in_every_year_before_costs_too():
    rows = []
    for k in range(5):
        b = f"r{k}"
        rows.append({"spec": b, "base": b, "item": "own"})
        # trail3: more wealth in every year and more before costs
        rows.append({"spec": b + "|t3", "base": b, "item": "trail3", **{f"book_wealth_{y}": 1.3 for y in YEARS}, **{f"gross_{y}": 0.35 for y in YEARS}})
        # time12: more wealth in every year, but less before costs (it only traded less)
        rows.append({"spec": b + "|t12", "base": b, "item": "time12", **{f"book_wealth_{y}": 1.3 for y in YEARS},
                     **{f"gross_{y}": 0.25 for y in YEARS}, **{f"trips_{y}": 50 for y in YEARS}})
        # pct5: better in two years, worse in 2022
        rows.append({"spec": b + "|p5", "base": b, "item": "pct5", "book_wealth_y2020": 1.5, "book_wealth_y2021": 1.5, "book_wealth_y2022": 1.0,
                     **{f"gross_{y}": 0.35 for y in YEARS}})
        # trail5: improves for two entries of five only
        rows.append({"spec": b + "|t5", "base": b, "item": "trail5", **{f"book_wealth_{y}": 1.3 if k < 2 else 1.1 for y in YEARS},
                     **{f"gross_{y}": 0.35 for y in YEARS}})
    rows.append({"spec": "z", "base": "z", "item": "own", "eligible": False})        # an ineligible base makes no pair
    rows.append({"spec": "z|t3", "base": "z", "item": "trail3"})
    eff = {r["item"]: r for r in r4.exit_effects(r4.exit_pairs(_w(rows))).iter_rows(named=True)}
    assert eff["trail3"]["pairs"] == 5 and eff["trail3"]["helps"]
    assert np.isclose(eff["trail3"]["med_y2021"], np.log(1.3 / 1.2)) and eff["trail3"]["share_y2022"] == 1.0
    assert not eff["time12"]["helps"] and np.isclose(eff["time12"]["trip_ratio"], 0.5) and eff["time12"]["gross_y2020"] < 0
    assert not eff["pct5"]["helps"] and not eff["trail5"]["helps"] and np.isclose(eff["trail5"]["share_y2020"], 0.4)


def test_a_bracket_ending_is_read_from_the_close_that_decided_the_exit():
    # decision close 100, ATR 2% of price: target 3 ATR = 106, stop 1.5 ATR = 97
    rows = [
        {"last_close": 106.5, "exit_price": 106.8, "net": 0.06, "touch_bars": 3},     # target; filled 0.4 ATR past it
        {"last_close": 96.0, "exit_price": 95.0, "net": -0.05, "touch_bars": -1},     # stop; filled 1 ATR past it
        {"last_close": 101.0, "exit_price": 101.2, "net": 0.01, "touch_bars": 5},     # time; the high had touched the target
        {"last_close": 99.0, "exit_price": 99.0, "net": -0.012, "touch_bars": -1},    # time
    ]
    lf = pl.DataFrame([{"item": "tp3_sl1.5", "cadence": "time_1h", "decision_close": 100.0, "atr_frac": 0.02, **r} for r in rows]).lazy()
    e = r4.how_ended(lf, "tp3_sl1.5").collect()
    assert e["ended"].to_list() == ["target", "stop", "time", "time"]
    assert np.allclose(e["past_level_atr"].to_list()[:2], [0.4, -1.0]) and e["past_level_atr"][2] is None
    t = r4.bracket_table(lf, "tp3_sl1.5", ["cadence"]).row(0, named=True)
    assert t["trips"] == 4 and t["share_target"] == 0.25 and t["share_stop"] == 0.25 and t["share_time"] == 0.5
    assert np.isclose(t["fill_past_stop"], -1.0) and np.isclose(t["close_past_stop"], -0.5) and np.isclose(t["fill_past_target"], 0.4)
    assert t["touched"] == 0.5 and t["touched_not_taken"] == 0.25 and np.isclose(t["net_touched_not_taken"], 0.01)


def test_excursions_are_put_in_atr_units_of_the_deciding_close():
    nan = float("nan")
    lf = pl.DataFrame({"g": ["a"] * 5, "decision_close": [100.0] * 5, "entry_price": [100.0, 100.0, 50.0, 100.0, 100.0], "atr_frac": [0.02, 0.02, 0.02, 0.0, nan],
                       "best": [0.04, 0.01, 0.08, 0.5, 0.5], "worst": [-0.01, -0.03, -0.04, -0.5, -0.5], "gross": [0.03, -0.02, 0.04, 0.0, 0.0],
                       "net": [0.03, -0.02, 0.04, 0.0, 0.0], "bars": [10, 4, 8, 1, 1], "bars_to_best": [8, 0, 6, 0, 0], "bars_to_worst": [1, 3, 2, 0, 0]}).lazy()
    x = r4.in_atr(lf).collect()
    assert x.height == 3                                               # the rows with no ATR, zero or still warming up, are left out
    assert np.allclose(x["best_atr"].to_list(), [2.0, 0.5, 2.0])        # 8% of a 50 fill is 4, which is 2 ATR of 2
    t = r4.excursion_table(lf, ["g"]).row(0, named=True)
    assert t["trips"] == 3 and np.isclose(t["win_rate"], 2 / 3) and np.isclose(t["worst_first"], 2 / 3)
    assert np.isclose(t["winners_worst_med"], -0.75) and t["winners_bars"] == 9 and t["losers_bars"] == 4


def test_goal_windows_step_one_day_and_never_cross_a_year():
    d0 = (dt.date(2020, 12, 26) - dt.date(1970, 1, 1)).days
    ret = [0.012, -0.02, 0.011, 0.0, 0.03, 0.0,      # 26..31 December 2020
           0.01, 0.01, 0.01, -0.03, 0.0, 0.0, 0.04]   # 1..7 January 2021
    days = pl.DataFrame({"spec": ["s"] * len(ret), "day": [d0 + i for i in range(len(ret))], "ret": ret})
    g = {r["year"]: r for r in r4.goal_shares(days, ["spec"]).iter_rows(named=True)}
    a, b = g[2020], g[2021]
    assert a["days"] == 6 and b["days"] == 7
    assert np.isclose(a["up1"], 3 / 6) and np.isclose(a["down1"], 1 / 6)
    w3 = [np.prod(1 + np.array(ret[i:i + 3])) - 1 for i in range(4)]                      # four full windows inside 2020
    assert np.isclose(a["up3"], np.mean(np.array(w3) >= 0.02)) and np.isclose(a["down3"], np.mean(np.array(w3) <= -0.02))
    assert a["up7"] is None or np.isnan(a["up7"])                                         # no seven-day window fits in six days
    w7 = np.prod(1 + np.array(ret[6:13])) - 1                                             # exactly one inside 2021, none borrowed from December
    assert np.isclose(b["up7"], float(w7 >= 0.03)) and np.isclose(b["mean_day"], np.mean(ret[6:]))


def test_buy_and_hold_from_another_run_must_be_the_same_bars():
    cols = {"spec": "x|time_1h", "rule": "x", "cadence": "time_1h", "instrument": "A", "period": "y2020", "bh_wealth": 2.0}
    cells = pl.DataFrame([cols, {**cols, "spec": "y|time_1h"}])
    hold = pl.DataFrame([{**cols, "spec": "hold()|time_1h", "rule": "hold"}])
    assert r4.with_hold(cells, hold).height == 3
    with pytest.raises(ValueError):
        r4.with_hold(cells, hold.with_columns(pl.lit(2.1).alias("bh_wealth")))
    with pytest.raises(ValueError):
        r4.with_hold(pl.concat([cells, pl.DataFrame([{**cols, "instrument": "B"}])]), hold)   # a coin the other run does not have
