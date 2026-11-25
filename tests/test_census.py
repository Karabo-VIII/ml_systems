"""The census runner: accounting, the shift null, the sealed months."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from strategy import census, nulls
from strategy.engine import CostModel, run_backtest

DECLARATION = Path(__file__).resolve().parents[1] / "config" / "strategy_static_2020.yaml"
HOUR = 3_600_000
T0 = 1_577_836_800_000  # 2020-01-01T00:00Z
RATE = 12.0 / 1e4


def year_of_bars(seed: int, n: int = 366 * 24, drift: float = 0.0) -> dict:
    g = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(g.normal(drift, 0.008, n)))
    o = np.r_[c[0], c[:-1]] * (1.0 + g.normal(0, 0.0003, n))
    h = np.maximum(o, c) * (1.0 + np.abs(g.normal(0, 0.002, n)))
    l = np.minimum(o, c) * (1.0 - np.abs(g.normal(0, 0.002, n)))
    v = np.abs(g.normal(1000, 300, n)) + 1.0
    bv = v * np.clip(0.5 + g.normal(0, 0.1, n), 0.05, 0.95)
    ts = T0 + (np.arange(n, dtype=np.int64) + 1) * HOUR
    return {"open": o, "high": h, "low": l, "close": c, "volume": v, "buy_volume": bv,
            "sell_volume": v - bv, "ts_ms": ts, "ts_open_ms": ts - HOUR}


def context(n_assets: int = 6) -> dict:
    assets = [census.make_asset(f"A{i}", year_of_bars(100 + i), RATE) for i in range(n_assets)]
    refs = {a.name: (a.bars["ts_ms"], a.bars["close"]) for a in assets}
    return census.make_context(assets, refs, 0.10)


def test_account_equals_the_engine():
    bars = year_of_bars(5, n=3000)
    g = np.random.default_rng(9)
    target = np.clip(np.round(g.normal(0, 1, 3000)), -1, 1)
    frame = pl.DataFrame({k: bars[k] for k in ("ts_ms", "open", "high", "low", "close")})
    ref = run_backtest(frame, target, costs=CostModel(10.0, 2.0, 0.0))
    a = census.make_asset("X", bars, RATE)
    net, held, cost = census.account(target, a.gap, a.intra, a.rate)
    assert np.allclose(net, ref.net_return, atol=1e-15)
    assert np.allclose(held, ref.position)
    assert np.allclose(cost, ref.cost, atol=1e-15)


def test_calendar_parts_put_a_midnight_close_in_the_day_it_covered():
    ts = np.array([np.datetime64(s, "ms").astype(np.int64) for s in
                   ("2020-02-01T00:00", "2020-02-01T00:01", "2020-03-08T00:00", "2020-12-31T23:59")])
    month, dom, _ = census.calendar_parts(ts)
    assert month.tolist() == [1, 2, 3, 12]
    assert dom.tolist() == [31, 1, 7, 31]


def test_circular_cross_correlation_matches_a_loop():
    g = np.random.default_rng(2)
    a, b = g.normal(size=37), g.normal(size=37)
    brute = np.array([sum(a[(t - s) % 37] * b[t] for t in range(37)) for s in range(37)])
    assert np.allclose(nulls.circ_xcorr(a, b), brute)


def test_shift_zero_is_the_real_sum_of_scored_returns():
    bars = year_of_bars(7, n=2000)
    a = census.make_asset("X", bars, RATE)
    g = np.random.default_rng(4)
    target = np.clip(np.round(g.normal(0, 1, 2000)), -1, 1)
    target[-1] = 0.0
    net, held, _ = census.account(target, a.gap, a.intra, a.rate)
    w = g.random(2000) < 0.5
    y, k = nulls.window_terms(a.intra, a.gap, a.rate, w)
    S = nulls.shift_sums(held, y, k)
    assert np.isclose(S[0], net[w].sum(), atol=1e-12)
    # a shifted path, scored by the long way round, equals the FFT value
    s = 321
    shifted = np.roll(held, s)
    e = np.abs(np.diff(np.r_[shifted[-1], shifted]))
    long_way = (shifted * y).sum() - (e * k).sum()
    assert np.isclose(S[s], long_way, atol=1e-9)


def test_null_says_no_to_luckless_rules_and_yes_to_planted_skill():
    bars = year_of_bars(21, n=6000)
    a = census.make_asset("X", bars, RATE)
    w = np.ones(6000, dtype=bool)
    y, k = nulls.window_terms(a.intra, a.gap, a.rate, w)

    always = np.ones(6000)
    p_always, _, _ = nulls.p_value(nulls.shift_sums(always, y, k))
    assert p_always > 0.99, "always-long has no timing, so every shift ties it"

    g = np.random.default_rng(8)
    flips = (np.cumsum(g.random(6000) < 1 / 24) % 2).astype(float)
    p_flip, _, _ = nulls.p_value(nulls.shift_sums(flips, y, k))
    assert 0.02 < p_flip < 0.98

    # planted skill: long exactly on the bars that go on to rise, in 48-bar blocks
    fwd = np.add.reduceat(a.intra, np.arange(0, 6000, 48))
    cheat = np.repeat((fwd > 0).astype(float), 48)[:6000]
    p_cheat, _, n_shifts = nulls.p_value(nulls.shift_sums(cheat, y, k))
    assert n_shifts > 5000 and p_cheat < 0.001


def test_fast_len_is_smooth_and_close():
    for n in (100, 2048, 8784, 105408, 527039):
        m = nulls.fast_len(n)
        assert m <= n and (n <= 2048 and m == n or m > 0.99 * n)
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        assert n <= 2048 or k == 1


def test_pooled_null_uses_one_common_shift():
    a = np.arange(10.0)
    b = np.arange(4.0) * 10
    t = nulls.pooled([a, b])
    assert t.size == 10 and np.isclose(t[7], (a[7] + b[7 % 4]) / 2)


def test_zigzag_legs():
    close = np.array([100, 105, 112, 108, 99, 95, 101, 106, 104, 97], dtype=float)
    idx, kind = census.zigzag(close, 0.10)
    assert idx.tolist() == [0, 2, 5, 7] and kind.tolist() == [-1, 1, -1, 1]
    ts = np.arange(10) * HOUR + HOUR
    up, down = census.leg_masks(ts, ts[idx], kind)
    assert up.tolist() == [False, True, True, False, False, False, True, True, False, False]
    assert down.tolist() == [False, False, False, True, True, True, False, False, False, False]


def _run(mode: str, rule: str = "sma_cross", params: dict | None = None):
    decl, _ = census.load_declaration(DECLARATION)
    params = params or {"fast": 10, "slow": 50}
    return decl, census.run_strategy(context(), decl, mode, "time_1h", rule, params,
                                     census.setting_label(rule, params), "crypto")


def test_discovery_never_scores_a_sealed_month_or_an_embargoed_day():
    decl, out = _run("discovery")
    sealed = set(decl["windows"]["sealed"])
    assert {r["window"] for r in out["cells"]} == {"find", "confirm", "disc"}
    assert {r["window"] for r in out["strategies"]} == {"find", "confirm", "disc"}
    assert not ({r["month"] for r in out["months"]} & sealed)
    for r in out["daily"]:
        d = np.datetime64(r["day"], "D")
        month = int(str(d)[5:7]); dom = int(str(d)[8:10])
        assert month not in sealed and dom > decl["windows"]["embargo_days"]


def test_reveal_scores_every_month_and_keeps_discovery_numbers():
    _, disc = _run("discovery")
    _, rev = _run("reveal")
    assert {r["window"] for r in rev["strategies"]} == {"find", "confirm", "sealed", "c1", "c2", "c3", "disc", "year"}
    key = lambda r: (r["side"], r["window"])
    d = {key(r): r for r in disc["strategies"]}
    r_ = {key(r): r for r in rev["strategies"]}
    for k_, row in d.items():
        assert np.isclose(row["book_wealth"], r_[k_]["book_wealth"])
        assert np.isclose(row["p_pooled"], r_[k_]["p_pooled"])


def test_book_window_wealth_is_the_product_of_its_months():
    _, out = _run("discovery")
    for side in census.SIDES:
        months = {r["month"]: r["book_wealth"] for r in out["months"] if r["side"] == side}
        disc = next(r for r in out["strategies"] if r["side"] == side and r["window"] == "disc")
        assert np.isclose(disc["book_wealth"], np.prod(list(months.values())))
        assert disc["months_total"] == 8 and disc["n_eligible"] == 6 and disc["eligible"]


def test_long_flat_never_holds_a_short_and_cells_reconcile():
    _, out = _run("discovery", "donchian", {"entry": 20, "exit": 10})
    lf = [r for r in out["cells"] if r["side"] == "long_flat" and r["window"] == "disc"]
    assert len(lf) == 6
    for r in lf:
        assert 0.0 < r["time_in_market"] < 1.0 and r["trades"] > 0 and r["cost_sum"] > 0
        assert 0.0 <= r["p_shift"] <= 1.0 and r["coverage"] > 0.9


def test_warmup_cannot_pass_as_skill():
    """A rule that is flat through a crash only because it is still warming up
    must not be credited with avoiding the crash."""
    bars = year_of_bars(31, n=6000)
    crash = np.r_[np.full(3000, -0.002), np.zeros(3000)]
    bars["close"] = bars["close"] * np.exp(np.cumsum(crash))
    bars["open"] = np.r_[bars["close"][0], bars["close"][:-1]]
    a = census.make_asset("X", bars, RATE)
    held = np.zeros(6000)
    g = np.random.default_rng(5)
    held[3001:] = (np.cumsum(g.random(2999) < 1 / 24) % 2).astype(float)   # no skill after warm-up
    w = np.ones(6000, dtype=bool)
    y, k = nulls.window_terms(a.intra, a.gap, a.rate, w)
    p_whole_year, _, _ = nulls.p_value(nulls.shift_sums(held, y, k))
    s0 = 3000
    y2, k2 = nulls.window_terms(a.intra[s0:], a.gap[s0:], a.rate[s0:], w[s0:])
    p_defined_bars, _, _ = nulls.p_value(nulls.shift_sums(held[s0:], y2, k2))
    assert p_whole_year < 0.05, "shifting over the whole year rewards the warm-up"
    assert p_defined_bars > 0.05, "shifting inside the defined bars does not"


def test_weekend_opens_are_saturday_and_sunday_utc():
    stamp = lambda s: np.datetime64(s, "ms").astype(np.int64)
    opens = np.array([stamp(s) for s in (
        "2020-01-03T21:00",   # Friday
        "2020-01-04T00:00",   # Saturday
        "2020-01-05T22:00",   # Sunday, the reopen
        "2020-01-05T23:59",   # Sunday, last minute
        "2020-01-06T00:00",   # Monday
    )])
    assert census.opens_at_weekend(opens).tolist() == [False, True, True, True, False]


def test_carry_accrues_over_the_bar_and_over_the_gap():
    day = 86_400_000
    # three daily bars: Thursday, Friday, then Monday (the Sunday stub dropped)
    ts_open = np.array([0, 1, 4], dtype=np.int64) * day
    ts = ts_open + day
    rate = np.full(3, 3.65)                         # 3.65% a year = 0.0001 a day
    gap, intra = census.carry_accrual(rate, ts, ts_open)
    assert np.allclose(intra, [0.0, 0.0001, 0.0001])
    assert np.allclose(gap, [0.0, 0.0, 0.0002])     # Saturday and Sunday, earned at the Friday position
    gap2, intra2 = census.carry_accrual(np.array([np.nan, 3.65, np.nan]), ts, ts_open)
    assert np.allclose(intra2, [0.0, 0.0001, 0.0]) and np.allclose(gap2, 0.0)

    bars = year_of_bars(3, n=500)
    plain = census.make_asset("X", bars, RATE)
    paid = census.make_asset("X", bars, RATE, np.full(500, 3.65))
    hours = (bars["ts_ms"] - bars["ts_open_ms"]) / day
    assert np.allclose((paid.intra - plain.intra)[1:], 0.0001 * hours[1:])
    assert np.allclose(paid.bh - plain.bh, (paid.gap - plain.gap) + (paid.intra - plain.intra))
