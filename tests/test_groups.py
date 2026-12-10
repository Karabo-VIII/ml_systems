"""Rule groups and the shared-account portfolio: the stepped account equals the
book's netted account, a live decision reads only closed bars, a free
rebalance gives the average of the coins, a charged one pays for its
turnover, and an order under the minimum is held back until it is big enough."""

from __future__ import annotations

import numpy as np
import pytest

from strategy import feed, groups

W8 = 8 * 3_600_000
DAY = 86_400_000
RATE = 0.0012


def make_bars(n: int = 600, seed: int = 3, width: int = W8, t0: int = 1_577_836_800_000) -> dict:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = np.r_[100.0, close[:-1]] * (1.0 + rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.uniform(1, 10, n)
    buy = vol * rng.uniform(0.3, 0.7, n)
    ts_open = t0 + width * np.arange(n, dtype=np.int64)
    return {"ts_open_ms": ts_open, "ts_ms": ts_open + width, "open": open_, "high": high, "low": low,
            "close": close, "volume": vol, "buy_volume": buy, "sell_volume": vol - buy}


def book_account(o, c, e, i0, rate=RATE):
    """The netted account of strategy book 2.6 C, written the way the studies wrote it."""
    n = o.size
    W = np.full(n, np.nan)
    cash, units, e_now, orders, cost = 1.0, 0.0, None, 0, 0.0
    W[i0] = 1.0
    for t in range(i0 + 1, n):
        tgt = e[t - 1]
        if e_now is None or tgt != e_now:
            v = cash + units * o[t]
            dv = tgt * v / (1 + rate) - units * o[t]
            cash += -dv * (1 + rate) if dv > 0 else -dv * (1 - rate)
            units += dv / o[t]
            if dv != 0:
                orders += 1
                cost += abs(dv) * rate
            e_now = tgt
        W[t] = cash + units * c[t]
    return W, orders, cost


def coin(seed: int, n: int = 600, steps: int = 9) -> dict:
    b = make_bars(n, seed)
    rng = np.random.default_rng(100 + seed)
    share = np.repeat(rng.integers(0, steps + 1, n // 5 + 1), 5)[:n] / steps
    return {"ts": b["ts_ms"], "open": b["open"], "close": b["close"], "share": share}


def bounds(c: dict, first: int = 90, every: int = 42, count: int = 8) -> list[int]:
    return [int(c["ts"][first + every * k]) for k in range(count + 1)]


def test_settings_follow_the_clock_lookback():
    s8, s1 = groups.group_settings("time_8h"), groups.group_settings("time_1h")
    assert {x["family"] for x in s8} == set(groups.FAMILIES)
    assert {x["lookback"] for x in s8} == {"2d", "4d", "8d", "16d", "32d", "64d"}     # 6h, 12h and 1d are under four 8h bars
    assert {x["lookback"] for x in s1} == set(groups.LOOKBACK_MS)
    for x in s8:
        longest = max(v for k, v in x["params"].items() if isinstance(v, int) and not isinstance(v, bool) and k != "seed")
        assert longest == max(2, round(groups.LOOKBACK_MS[x["lookback"]] / W8))
    labels = [(x["rule"], tuple(x["params"].items())) for x in s8]
    assert len(labels) == len(set(labels))
    ma_long = groups.members(s8, "trend_ma", "long")
    assert ma_long and all(m["family"] == "trend_ma" and m["group"] == "long" for m in ma_long)
    assert len(groups.members(s8, groups.ALL, "long")) == sum(len(groups.members(s8, f, "long")) for f in groups.FAMILIES)
    with pytest.raises(KeyError):
        groups.members(s8, "mean_reversion", "long")


def test_a_live_decision_equals_one_pass_and_reads_no_later_bar():
    b = make_bars(700, seed=7)
    mem = [m for m in groups.members(groups.group_settings("time_8h"), "trend_ma", "mid") if m["rule"] in ("sma_cross", "price_sma", "roc")]
    assert len(mem) >= 3
    one = groups.shares(mem, b)
    idx, live = groups.stepped(mem, b, 400, 699, keep=200, every=7)
    assert np.array_equal(live, one[idx])
    later = {k: v.copy() for k, v in b.items()}
    for k in ("open", "high", "low", "close"):
        later[k][651:] *= 3.0                                  # change every bar after bar 650
    assert groups.reading(mem, feed.cut(later, 0, 651)) == one[650]
    assert np.array_equal(groups.shares(mem, later)[:651], one[:651])


def test_stepped_account_equals_the_book_account():
    c = coin(1)
    b = bounds(c)
    i0, i1 = 90, 90 + 42 * 8
    W, orders, cost = book_account(c["open"][: i1 + 1], c["close"][: i1 + 1], c["share"][: i1 + 1], i0)
    res = groups.walk([c], b, RATE, charge_rebalance=False)
    want = [W[90 + 42 * (k + 1)] / W[90 + 42 * k] - 1 for k in range(8)]
    assert res["coins"][0] == pytest.approx(want, rel=1e-10)
    assert res["portfolio"] == pytest.approx(want, rel=1e-10)
    assert int(res["orders"][0]) == orders
    assert float(res["cost"][0]) == pytest.approx(cost, rel=1e-10)


def test_free_rebalance_is_the_average_of_the_coins():
    cs = [coin(s) for s in (1, 2, 3, 4)]
    b = bounds(cs[0])
    alone = np.array([groups.walk([c], b, RATE, charge_rebalance=False)["coins"][0] for c in cs])
    res = groups.walk(cs, b, RATE, charge_rebalance=False)
    assert res["coins"] == pytest.approx(alone, rel=1e-10)
    assert res["portfolio"] == pytest.approx(alone.mean(axis=0), rel=1e-10)


def test_charged_rebalance_costs_its_turnover_and_no_cash_is_made():
    cs = [coin(s) for s in (1, 2, 3, 4)]
    b = bounds(cs[0])
    free = groups.walk(cs, b, RATE, capital=10_000.0, charge_rebalance=False)
    paid = groups.walk(cs, b, RATE, capital=10_000.0, charge_rebalance=True)
    assert paid["cost"].sum() > free["cost"].sum()
    assert paid["equity"] < free["equity"]
    assert paid["cost"].sum() == pytest.approx(RATE * paid["turnover"].sum(), rel=1e-12)
    flat = [{**c, "share": np.zeros(c["share"].size)} for c in cs]          # nothing held: nothing to rebalance
    idle = groups.walk(flat, b, RATE, capital=10_000.0, charge_rebalance=True)
    assert idle["equity"] == pytest.approx(10_000.0, rel=1e-12) and idle["orders"].sum() == 0


def test_an_order_under_the_minimum_waits():
    pf = groups.Portfolio(1, 1000.0, RATE, min_notional=10.0, charge_rebalance=True)
    one = np.array([100.0])
    pf.set_share(np.array([0.005]), one)                       # 5 of 1000: under the minimum
    pf.open_(one)
    assert pf.orders[0] == 0 and pf.blocked[0] == 1 and pf.units[0] == 0
    pf.close(one, np.array([0.005]))
    pf.open_(one)
    assert pf.blocked[0] == 2                                  # tried again at the next open
    pf.close(one, np.array([0.5]))
    pf.open_(one)
    assert pf.orders[0] == 1 and pf.units[0] * 100.0 == pytest.approx(0.5 * 1000.0 / (1 + RATE))
    assert pf.cash[0] == pytest.approx(1000.0 - 0.5 * 1000.0, rel=1e-12)
    pf.close(one, np.array([0.5]))
    pf.open_(np.array([101.0]))
    assert pf.orders[0] == 1                                   # the share did not change: no order
    assert pf.cash.min() >= 0


def test_a_coin_that_stops_is_sold_and_its_cash_is_shared_out():
    a, d = coin(1), coin(2)
    b = bounds(a)
    last = 90 + 42 * 3 + 10                                    # the second coin's bars end inside the fourth period
    d = {k: (v[: last + 1] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    d["share"] = np.ones(last + 1)
    d["stops"] = True
    res = groups.walk([a, d], b, RATE, capital=1000.0, charge_rebalance=False)
    assert np.isfinite(res["coins"][1, :4]).all() and np.isnan(res["coins"][1, 4:]).all()
    assert res["portfolio"][4:] == pytest.approx(res["coins"][0, 4:], rel=1e-10)       # one coin left: the book is that coin
    assert res["portfolio"][3] == pytest.approx(np.mean(res["coins"][:, 3]), rel=1e-10)
    assert res["orders"][1] == 2                               # one buy, one sale at the last close


def test_year_slots_are_the_book_fortnights():
    s = groups.year_slots(2021)
    assert feed.iso(s[0])[:10] == "2021-01-04" and len(s) == 26
    assert all(b - a == 14 * DAY for a, b in zip(s, s[1:]))
    assert s[-1] <= feed.ms("2022-01-01")
    assert feed.iso(groups.year_slots(2020)[0])[:10] == "2020-01-06"
