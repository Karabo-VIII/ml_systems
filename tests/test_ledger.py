"""The expectancy ledger: its round trips are the surface runner's, and every
market state is read as of the decision, never later."""

from __future__ import annotations

import numpy as np

from strategy import ledger, surface
from strategy import spec as sp
from strategy.census import account, make_asset, side_target

DAY = 86_400_000
T0 = 1_546_300_800_000          # 2019-01-01 00:00 UTC


def _bars(n: int, width: int, seed: int, start: int = T0, drift: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
    open_ = np.r_[100.0, close[:-1]] * (1.0 + rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    ts = start + width * np.arange(1, n + 1, dtype=np.int64)
    return {"ts_ms": ts, "ts_open_ms": ts - width, "open": open_, "high": high, "low": low, "close": close,
            "volume": np.ones(n), "volume_usd": close.copy(), "n_trades": np.ones(n)}


def _cut(b: dict, n: int) -> dict:
    return {k: v[:n] for k, v in b.items()}


def test_round_trips_are_the_surface_runners():
    rng = np.random.default_rng(1)
    b = _bars(4000, 3_600_000, 2)
    target = (rng.random(4000) < 0.5).astype(np.float64)
    target = np.repeat(target[::7], 7)[:4000]
    a = make_asset("X", b, np.full(4000, 0.0012))
    net, held, _ = account(target, a.gap, a.intra, a.rate)
    entries, exits, r = ledger.round_trips(net, held)
    mask = np.ones(4000, dtype=bool)
    trips, wins, s, sq = surface.trade_stats(net, held, mask)
    assert trips == r.size and wins == int((r > 0).sum())
    assert np.isclose(s, r.sum()) and np.isclose(sq, (r * r).sum())
    assert (exits > entries).all() and (entries >= 1).all()
    # one trip, by hand: compounded net returns from the entry bar to the bar that pays the exit
    e, x = int(entries[3]), int(exits[3])
    assert np.isclose(r[3], np.prod(1.0 + net[e:x + 1]) - 1.0)


def test_as_of_reads_the_last_closed_day_only():
    ts = T0 + DAY * np.arange(1, 11, dtype=np.int64)            # ten daily closes
    code = np.arange(10, dtype=np.int8)
    decisions = np.array([T0 + DAY - 1, T0 + DAY, T0 + DAY + 1, T0 + 5 * DAY + 3_600_000, T0 + 30 * DAY])
    got = ledger.as_of((ts, code), decisions)
    assert got.tolist() == [-1, 0, 0, 4, 9]                     # before any close: unknown; on a close: that day
    assert ledger.as_of(None, decisions).tolist() == [-1] * 5


def test_states_do_not_change_when_later_days_are_removed():
    full = {c: _bars(900, DAY, i, drift=0.001 * (i - 2)) for i, c in enumerate(["BTCUSDT", "A", "B", "C", "D", "E"])}
    cut = {c: _cut(b, 700) for c, b in full.items()}
    insts = list(full)
    s_full = ledger.market_states(lambda c: full[c], insts)
    s_cut = ledger.market_states(lambda c: cut[c], insts)
    decisions = full["A"]["ts_ms"][:700] + 3_600_000 * 5        # intraday decisions up to the cut
    decisions = decisions[decisions <= cut["A"]["ts_ms"][-1]]
    for inst in insts:
        a, b = ledger.tags(s_full, inst, decisions), ledger.tags(s_cut, inst, decisions)
        for name in ledger.STATES:
            assert np.array_equal(a[name], b[name]), (inst, name)
    # and the states are not all one value, so the comparison above means something
    t = ledger.tags(s_full, "A", decisions)
    assert len(np.unique(t["coin_trend"])) >= 2 and len(np.unique(t["vol"])) >= 3


def test_trend_and_breadth_values():
    n = 400
    up = _bars(n, DAY, 1)
    up["close"] = np.linspace(100, 300, n)
    down = _bars(n, DAY, 2)
    down["close"] = np.linspace(300, 100, n)
    t_up, t_down = ledger.trend_state(up), ledger.trend_state(down)
    assert (t_up[:199] == -1).all() and (t_up[199:] == 1).all()
    assert (t_down[199:] == 0).all()
    ts = up["ts_ms"]
    grid, b = ledger.breadth_state({"a": (ts, t_up), "b": (ts, t_up), "c": (ts, t_up), "d": (ts, t_down), "e": (ts, t_down), "f": (ts, t_down)})
    assert (b[:199] == -1).all() and (b[199:] == 1).all()       # three of six up is a share of 0.5: broad
    _, b2 = ledger.breadth_state({"a": (ts, t_up), "b": (ts, t_up), "d": (ts, t_down), "e": (ts, t_down), "f": (ts, t_down)})
    assert (b2[199:] == 0).all()                                # two of five: narrow
    _, b3 = ledger.breadth_state({"a": (ts, t_up), "b": (ts, t_up), "d": (ts, t_down), "e": (ts, t_down)})
    assert (b3 == -1).all()                                     # four coins: not enough to call


def test_vol_terciles_come_from_the_previous_year():
    b = _bars(1000, DAY, 5)                                     # 2019-01-02 to late 2021
    v = ledger.vol_state(b)
    year = ledger._year_of(b["ts_ms"])
    assert (v[year == 2019] == -1).all()                        # no previous year to take terciles from
    assert set(np.unique(v[year == 2020]).tolist()) <= {0, 1, 2}
    # the 2020 codes, recomputed by hand from 2019 values only
    lr = np.r_[np.nan, np.log(b["close"][1:] / b["close"][:-1])]
    rv = np.array([np.std(lr[i - 29:i + 1], ddof=1) if i >= 30 else np.nan for i in range(1000)])
    prior = rv[(year == 2019) & np.isfinite(rv)]
    lo, hi = np.quantile(prior, [1 / 3, 2 / 3])
    want = np.where(rv <= lo, 0, np.where(rv <= hi, 1, 2))
    assert np.array_equal(v[year == 2020], want[year == 2020])
    # a changed 2021 leaves 2020 as it was
    b2 = {k: x.copy() for k, x in b.items()}
    b2["close"][year == 2021] *= np.linspace(1.0, 3.0, int((year == 2021).sum()))
    assert np.array_equal(ledger.vol_state(b2)[year <= 2020], v[year <= 2020])


class _Uni:
    def __init__(self, series: dict):
        self.series = series

    def get(self, inst: str, cadence: str):
        return self.series.get((inst, cadence))


def test_run_spec_rows_add_up_and_match_the_surface_count():
    start = T0 + 365 * DAY                                      # hourly bars over 2020
    hourly = {c: _bars(24 * 366, 3_600_000, 10 + i, start=start) for i, c in enumerate(["BTCUSDT", "A", "B", "C", "D", "E"])}
    daily = {c: _bars(366 + 365, DAY, 40 + i) for i, c in enumerate(hourly)}
    uni = _Uni({(c, "time_1h"): b for c, b in hourly.items()})
    insts = list(hourly)
    states = ledger.market_states(lambda c: daily[c], insts)
    decl = {"instruments": insts}
    periods = {"y2020": (start, start + 366 * DAY)}
    spec = sp.bare("sma_cross", {"fast": 10, "slow": 50}, "time_1h")
    rows = ledger.run_spec(uni, states, decl, periods, spec, 0.0012)
    assert rows
    for inst in insts:
        mine = [r for r in rows if r["instrument"] == inst]
        total = next(r for r in mine if r["state"] == "all")
        state, _ = sp.evaluate(spec, inst, uni.get)
        a = make_asset(inst, hourly[inst], np.full(hourly[inst]["close"].size, 0.0012))
        net, held, _ = account(side_target(state, "long_flat"), a.gap, a.intra, a.rate)
        trips, wins, s, _ = surface.trade_stats(net, held, surface.period_masks(hourly[inst]["ts_ms"], periods, 0)["y2020"])
        assert (total["trips"], total["wins"]) == (trips, wins) and np.isclose(total["sum"], s)
        assert np.isclose(total["win_sum"] + total["loss_sum"], total["sum"])
        for name in ledger.STATES:                              # each state splits every trip exactly once
            part = [r for r in mine if r["state"] == name]
            assert sum(r["trips"] for r in part) == trips
            assert np.isclose(sum(r["sum"] for r in part), s)
