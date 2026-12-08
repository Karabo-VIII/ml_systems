"""The static rule library: no look-ahead, correct direction, correct maths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from strategy import census, indicators as ind, rules

DECLARATION = Path(__file__).resolve().parents[1] / "config" / "strategy_static_2020.yaml"
HOUR = 3_600_000
T0 = 1_577_836_800_000  # 2020-01-01T00:00Z


def make_bars(close: np.ndarray, seed: int = 0, wick: float = 0.003) -> dict:
    """OHLCV around a given close path. Open is the prior close."""
    g = np.random.default_rng(seed)
    n = close.size
    o = np.r_[close[0], close[:-1]]
    h = np.maximum(o, close) * (1.0 + np.abs(g.normal(0, wick, n)))
    l = np.minimum(o, close) * (1.0 - np.abs(g.normal(0, wick, n)))
    v = np.abs(g.normal(1000, 300, n)) + 1.0
    bv = v * np.clip(0.5 + g.normal(0, 0.1, n), 0.05, 0.95)
    ts = T0 + (np.arange(n, dtype=np.int64) + 1) * HOUR
    return {"open": o, "high": h, "low": l, "close": close, "volume": v, "buy_volume": bv,
            "sell_volume": v - bv, "ts_ms": ts, "ts_open_ms": ts - HOUR}


def random_walk(n: int, seed: int = 1) -> dict:
    g = np.random.default_rng(seed)
    r = g.normal(0, 0.01, n) + 0.0005 * np.sin(np.arange(n) / 200.0)
    return make_bars(100.0 * np.exp(np.cumsum(r)), seed)


def settings():
    decl, _ = census.load_declaration(DECLARATION)
    return census.declared_settings(decl)


def test_declaration_and_library_list_the_same_rules():
    decl, _ = census.load_declaration(DECLARATION)
    assert set(decl["rules"]) == set(rules.RULES)
    assert len({label for _, _, label in settings()}) == len(settings())


def test_every_setting_returns_a_signed_state_and_a_warmup_flag():
    bars = random_walk(1500)
    for name, params, label in settings():
        state, valid = rules.compute(name, params, bars)
        assert state.shape == valid.shape == (1500,), label
        assert set(np.unique(state)) <= {-1, 0, 1}, label
        assert not state[~valid].any(), f"{label}: a position during warm-up"
        assert valid.any(), f"{label}: never leaves warm-up in 1500 bars"


def test_no_setting_reads_the_future():
    assert census.truncation_failures(random_walk(1500), settings(), n_cuts=25) == []


def test_the_gate_catches_a_planted_look_ahead(monkeypatch):
    def peek(b):
        c = b["close"]
        nxt = np.r_[c[1:], c[-1]]          # tomorrow's close, known only later
        return rules._sig(nxt > c, nxt < c, c)

    monkeypatch.setitem(rules.RULES, "peek", rules.RuleSpec("peek", "control", peek, (), "planted"))
    bad = census.truncation_failures(random_walk(600), [("peek", {}, "peek()")], n_cuts=25)
    assert bad, "a rule that reads the next close passed the causality gate"


def reflect(bars: dict, level: float) -> dict:
    """The same path upside down: every price p becomes level - p."""
    out = dict(bars)
    out["open"] = level - bars["open"]
    out["close"] = level - bars["close"]
    out["high"] = level - bars["low"]
    out["low"] = level - bars["high"]
    return out


def _one_way(sign: float, n: int = 700, accelerate: bool = False) -> dict:
    """A rise in which every bar closes higher and the moves grow, or its
    exact mirror image, a fall in which the moves grow."""
    g = np.random.default_rng(3)
    drift = 0.001 + 0.00002 * np.arange(n) if accelerate else np.full(n, 0.005)
    up = make_bars(100.0 * np.exp(np.cumsum(drift + g.normal(0, 0.0005, n))), 3, wick=0.0005)
    return up if sign > 0 else reflect(up, float(up["high"].max()) * 1.05)


ACCELERATION_RULES = {"kst", "fisher"}     # read the change in momentum, not its sign
NEAR_ZERO_LAG = {"tema_cross"}             # both averages hug price, so noise can decide a smooth trend
STARTUP = 10                               # bars a recursive indicator may take to settle


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_trend_and_breakout_rules_never_take_the_wrong_side(sign):
    bars = _one_way(sign)
    for name, params, label in settings():
        if rules.RULES[name].family not in ("trend_ma", "trend_osc", "breakout") or name in ACCELERATION_RULES | NEAR_ZERO_LAG:
            continue
        state, valid = rules.compute(name, params, bars)
        settled = np.flatnonzero(valid)[STARTUP:]
        assert not (state[settled] == -sign).any(), f"{label}: against a one-way {'rise' if sign > 0 else 'fall'}"


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_core_trend_rules_are_in_the_market_in_a_one_way_move(sign):
    bars = _one_way(sign)
    core = {"sma_cross", "ema_cross", "wma_cross", "hma_cross", "dema_cross", "tema_cross", "zlema_cross",
            "vwma_cross", "price_sma", "macd", "trix", "roc", "linreg_slope", "supertrend", "psar", "ichimoku",
            "donchian", "donchian_mid", "atr_channel", "keltner", "aroon", "vortex", "adx_trend",
            "rsi_trend", "stoch_trend", "cci_trend", "ult_osc", "awesome_osc", "tsi", "elder_ray", "bop",
            "kama_price", "triple_ma", "golden_slope", "tsmom_va", "pivot_trend"}
    for name, params, label in settings():
        if name not in core:
            continue
        state, valid = rules.compute(name, params, bars)
        share = float((state[valid] == sign).mean())
        assert share > 0.8, f"{label}: on the right side only {share:.0%} of a one-way move"


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_momentum_change_rules_follow_a_move_that_speeds_up(sign):
    bars = _one_way(sign, accelerate=True)
    params = dict(census.load_declaration(DECLARATION)[0]["rules"]["kst"][0])
    state, valid = rules.compute("kst", params, bars)
    assert float((state[valid] == sign).mean()) > 0.8


def test_fisher_turns_with_price():
    g = np.random.default_rng(4)
    close = np.r_[np.linspace(120, 100, 60), np.linspace(100.5, 120, 40)] + g.normal(0, 0.01, 100)
    state, _ = rules.compute("fisher", {"n": 9}, make_bars(close, 4, wick=0.0002))
    assert (state[45:58] == -1).all() and (state[63:70] == 1).all()


MIRRORED = ["sma_cross", "ema_cross", "wma_cross", "hma_cross", "dema_cross", "tema_cross", "zlema_cross",
            "vwma_cross", "kama_price", "price_sma", "triple_ma", "golden_slope", "macd", "roc", "linreg_slope",
            "ichimoku", "adx_trend", "aroon", "vortex", "rsi_trend", "stoch_trend", "cci_trend", "ult_osc", "tsi",
            "awesome_osc", "elder_ray", "bop", "fisher", "donchian", "donchian_mid", "atr_channel", "keltner",
            "boll_ride", "linreg_chan", "range_expansion", "pivot_trend", "fractal_break",
            "boll_fade", "rsi_revert", "rsi_dip_hold", "rsi_bounce", "stoch_fade", "cci_fade", "zscore_revert",
            "rsi2_pullback", "ibs_revert", "streak_revert", "obv_trend", "force_index"]


def test_short_side_is_the_exact_mirror_of_the_long_side():
    """Turn the price path upside down and every decision must flip sign.

    Holds for rules built from price differences and averages. Rules that use
    a percentage of price or a start-up convention are not exact mirrors and
    are left out.
    """
    bars = random_walk(2500, seed=6)
    flipped = reflect(bars, float(bars["high"].max()) * 2.0)
    for name, params, label in settings():
        if name not in MIRRORED:
            continue
        s1, v1 = rules.compute(name, params, bars)
        s2, v2 = rules.compute(name, params, flipped)
        assert (v1 == v2).all(), f"{label}: warm-up differs on the mirrored path"
        differ = float((s2 != -s1).mean())
        assert differ < 0.002, f"{label}: {differ:.2%} of decisions are not mirrored"


def test_reversion_rules_buy_weakness_not_strength():
    up, down = _one_way(1.0), _one_way(-1.0)
    decl = census.load_declaration(DECLARATION)[0]
    for name in ("boll_fade", "rsi_revert", "rsi_dip_hold", "cci_fade", "zscore_revert", "streak_revert", "stoch_fade"):
        params = dict(decl["rules"][name][0])
        s_up, _ = rules.compute(name, params, up)
        s_dn, _ = rules.compute(name, params, down)
        assert not (s_up == 1).any(), f"{name}: bought a one-way rise"
        assert not (s_dn == -1).any(), f"{name}: sold a one-way fall"
    for name in ("rsi_revert", "rsi_dip_hold", "cci_fade", "streak_revert", "stoch_fade"):
        params = dict(decl["rules"][name][0])
        assert (rules.compute(name, params, down)[0] == 1).any(), f"{name}: never bought a fall"
        assert (rules.compute(name, params, up)[0] == -1).any(), f"{name}: never sold a rise"


def test_latch_and_hold():
    enter = np.array([0, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    exit_ = np.array([0, 0, 0, 1, 0, 0, 1, 0], dtype=bool)
    assert ind.latch(enter, exit_).tolist() == [False, True, True, False, False, True, False, False]
    trig = np.array([0, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    assert ind.hold_n(trig, 3).tolist() == [False, True, True, True, False, False, True, True]


def test_windowed_indicators_give_the_same_values_whatever_the_block_size(monkeypatch):
    """rolling_mad and bars_since_extreme work on blocks of rows sized by a
    memory budget; the block size must not change a single value."""
    rng = np.random.default_rng(3)
    x = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2_000)))
    x[[50, 700, 1_500]] = np.nan
    xt = np.round(x, 0)                      # ties for the extreme
    for n in (5, 64, 999):
        want = (ind.rolling_mad(x, n), ind.bars_since_extreme(xt, n, "max"), ind.bars_since_extreme(xt, n, "min"))
        for cells in (1, n + 1, 3 * n + 7):   # one row per block, one window, a few rows
            monkeypatch.setattr(ind, "_BLOCK_CELLS", cells)
            got = (ind.rolling_mad(x, n), ind.bars_since_extreme(xt, n, "max"), ind.bars_since_extreme(xt, n, "min"))
            for a, b in zip(want, got):
                assert np.array_equal(a, b, equal_nan=True)
    assert ind._rows_per_block(10**9) == 1


def test_indicators_match_plain_loops():
    g = np.random.default_rng(11)
    c = 50.0 + np.cumsum(g.normal(0, 1, 300))
    h = c + np.abs(g.normal(0, 0.5, 300))
    l = c - np.abs(g.normal(0, 0.5, 300))
    n = 14

    sma = np.array([np.nan if t < n - 1 else c[t - n + 1 : t + 1].mean() for t in range(300)])
    assert np.allclose(ind.sma(c, n), sma, equal_nan=True)

    a = 2.0 / (n + 1)
    e = [np.nan] * (n - 1) + [c[:n].mean()]          # seeded by the mean of the first n
    for x in c[n:]:
        e.append(a * x + (1 - a) * e[-1])
    assert np.allclose(ind.ema(c, n), np.array(e), equal_nan=True)

    w = np.arange(1, n + 1, dtype=float)
    wma = np.array([np.nan if t < n - 1 else (c[t - n + 1 : t + 1] * w).sum() / w.sum() for t in range(300)])
    assert np.allclose(ind.wma(c, n), wma, equal_nan=True)

    # Wilder RSI: the first averages are plain means of the first n changes
    d = np.diff(c)
    ag, al = np.maximum(d[:n], 0.0).mean(), np.maximum(-d[:n], 0.0).mean()
    rsi = [np.nan] * n + [100.0 - 100.0 / (1.0 + ag / al)]
    for x in d[n:]:
        ag = (ag * (n - 1) + max(x, 0.0)) / n
        al = (al * (n - 1) + max(-x, 0.0)) / n
        rsi.append(100.0 - 100.0 / (1.0 + ag / al))
    assert np.allclose(ind.rsi(c, n), np.array(rsi), equal_nan=True)

    tr = np.r_[h[0] - l[0], np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))]
    assert np.allclose(ind.true_range(h, l, c), tr)

    mad = np.array([np.nan if t < n - 1 else np.abs(c[t - n + 1 : t + 1] - c[t - n + 1 : t + 1].mean()).mean() for t in range(300)])
    assert np.allclose(ind.rolling_mad(c, n), mad, equal_nan=True)

    slope, end, sd = ind.linreg(c, n)
    for t in (n - 1, 100, 299):
        y = c[t - n + 1 : t + 1]
        b1, b0 = np.polyfit(np.arange(n), y, 1)
        assert np.isclose(slope[t], b1) and np.isclose(end[t], b0 + b1 * (n - 1))
        assert np.isclose(sd[t], np.sqrt(np.mean((y - (b0 + b1 * np.arange(n))) ** 2)), atol=1e-6)

    since = np.array([np.nan if t < n else n - int(np.flatnonzero(h[t - n : t + 1] == h[t - n : t + 1].max())[-1]) for t in range(300)])
    assert np.allclose(ind.bars_since_extreme(h, n, "max"), since, equal_nan=True)
