"""The rolling selector: a window's result equals the paper engine trading
that window from flat, nothing at t reads a later bar, and the selection
statistics find a planted persistent strategy and nothing in noise."""

from __future__ import annotations

import numpy as np
import pytest

from strategy import paper, rolling, rules
from strategy.census import account, accounting_arrays, side_target
from tests.test_paper import W5, make_bars

RATE = 0.0012


def paper_window(bars, state, i0, i1):
    """Trade bars i0..i1-1 from flat with the paper engine, then sell."""
    sl = paper.Sleeve("x", "time_5m", "T")
    for t in range(i0, i1):
        if t > i0:
            sl.on_open(int(bars["ts_open_ms"][t]), float(bars["open"][t]), RATE)
        else:
            sl.last_close = float(bars["close"][t - 1])
        sl.on_close(int(bars["ts_ms"][t]), float(bars["open"][t]), float(bars["close"][t]), int(state[t]))
    return sl.wealth * (1.0 - sl.held * RATE), len(sl.trips) + int(sl.trip is not None)


def test_a_window_equals_the_paper_engine_trading_it_from_flat():
    bars = make_bars(n=3000, seed=9)
    state, valid = rules.compute("sma_cross", {"fast": 5, "slow": 20}, bars)
    ts = bars["ts_ms"]
    gap, intra = accounting_arrays(bars["open"], bars["close"])
    net, held, _ = account(side_target(state, "long_flat"), gap, intra, np.full(ts.size, RATE))
    rng = np.random.default_rng(1)
    starts = rng.integers(50, 2500, 60)
    lengths = rng.integers(2, 400, 60)
    a = ts[starts - 1]                                  # a window (a, b] holds bars starts..starts+lengths-1
    b = ts[starts + lengths - 1]
    got = rolling.window_logret(ts, intra, held, net, RATE, a, b)
    for k in range(60):
        want, _ = paper_window(bars, state, int(starts[k]), int(starts[k] + lengths[k]))
        assert np.exp(got[k]) == pytest.approx(want, rel=1e-11)
    one_bar = rolling.window_logret(ts, intra, held, net, RATE, ts[[100]], ts[[101]])
    assert np.isnan(one_bar[0])                         # one bar: nothing can be traded


def test_what_a_selection_reads_at_t_does_not_change_when_later_bars_change():
    bars = make_bars(n=3000, seed=4)
    state, valid = rules.compute("donchian", {"entry": 20, "exit": 10}, bars)
    ts = bars["ts_ms"]
    t_ms = ts[[1200, 1500, 1800]]
    look, fwd = 600 * W5, 300 * W5
    full = rolling.sleeve_windows(bars, state, valid, [RATE / 2, RATE, RATE * 2], t_ms, look, fwd)
    cut = {k: v[:1801].copy() for k, v in bars.items()}
    rng = np.random.default_rng(0)
    later = {k: v.copy() for k, v in bars.items()}
    later["close"][1801:] *= 1.0 + rng.normal(0, 0.05, later["close"].size - 1801)
    for alt in (cut, later):
        s2, v2 = rules.compute("donchian", {"entry": 20, "exit": 10}, alt)
        other = rolling.sleeve_windows(alt, s2, v2, [RATE / 2, RATE, RATE * 2], t_ms, look, fwd)
        for key in ("elig", "kicked"):
            assert np.array_equal(full[key], other[key])
        assert np.allclose(np.array(full["lb"]), np.array(other["lb"]), equal_nan=True)
    assert full["kicked"].dtype == bool and full["elig"].all()
    # the middle cost level is the plain accounting
    gap, intra = accounting_arrays(bars["open"], bars["close"])
    net, held, _ = account(side_target(state, "long_flat"), gap, intra, np.full(ts.size, RATE))
    assert np.allclose(full["fw"][1], rolling.window_logret(ts, intra, held, net, RATE, t_ms, t_ms + fwd), equal_nan=True)


def made_up(n_strat=120, n_dates=210, planted=None, seed=5):
    rng = np.random.default_rng(seed)
    lb = rng.normal(0.0, 0.03, (n_strat, n_dates))
    fw = rng.normal(0.0, 0.03, (n_strat, n_dates))
    if planted is not None:
        lb[planted] += 0.08
        fw[planted] += 0.02
    cad = np.array(["time_5m", "time_1h", "time_4h"])[np.arange(n_strat) % 3]
    fam = np.array(["trend_ma", "reversion"])[(np.arange(n_strat) // 3) % 2]
    return {"ids": np.array([f"s{i}" for i in range(n_strat)]), "cadence": cad, "family": fam,
            "t_ms": np.arange(n_dates, dtype=np.int64) * 86_400_000, "lb": lb[:, None, :], "fw": fw[:, None, :],
            "ll": (lb + rng.normal(0.0, 0.03, lb.shape))[:, None, :],
            "elig": np.ones((n_strat, n_dates), dtype=bool), "kicked": (lb > 0.02).astype(float),
            "trades_fw": np.ones((n_strat, n_dates)), "bh_fw": np.zeros((1, n_dates))}


DECL = {"forward_days": 7, "cost_multipliers": [1], "benchmarks": {"random_draws": 100},
        "statistics": {"block_weeks": 4, "bootstrap_resamples": 500},
        "selections": [{"name": "top10", "kind": "top", "k": 10}, {"name": "top3", "kind": "top", "k": 3, "cadence": "each"},
                       {"name": "top10_long", "kind": "top_long", "k": 10},
                       {"name": "top2_per_tf", "kind": "top_per_tf", "k": 2}, {"name": "positive", "kind": "positive"},
                       {"name": "kicked", "kind": "kicked"}]}


def test_the_statistics_find_a_planted_strategy_and_nothing_in_noise():
    cohorts, summary, corr = rolling.analyse(DECL, made_up(planted=np.arange(0, 12)))
    row = summary.filter(summary["variant"] == "top10").row(0, named=True)
    assert row["vs_all_mean"] > 0.01 and row["vs_all_sign_p"] < 0.01 and row["vs_all_lo90"] > 0
    assert row["pct_tf_fam"] > 0.8 and row["weeks"] == 30
    assert corr.filter(corr["scope"] == "all")["rho"].mean() > 0.05
    assert set(summary["variant"]) == {"top10", "top10_long", "top3@5m", "top3@1h", "top3@4h", "top2_per_tf", "positive", "kicked"}
    assert len(row["phase_vs_all"]) == 7 and row["unseen_picks"] == 0 and np.isfinite(row["vs_long_mean"])
    assert cohorts.filter(cohorts["variant"] == "top2_per_tf")["n_sel"].max() == 6

    _, noise, corr0 = rolling.analyse(DECL, made_up(planted=None))
    row0 = noise.filter(noise["variant"] == "top10").row(0, named=True)
    assert abs(row0["vs_all_mean"]) < 0.01 and row0["vs_all_sign_p"] > 0.05 and 0.35 < row0["pct_tf_fam"] < 0.65
    assert abs(corr0.filter(corr0["scope"] == "all")["rho"].mean()) < 0.03


def test_ties_are_broken_at_random_and_the_forward_week_never_picks():
    rng = np.random.default_rng(3)
    score = np.zeros(50)                                    # fifty strategies that sat in cash: all tied at zero
    firsts = [rolling.top_k(score, np.ones(50, dtype=bool), 5, rng) for _ in range(200)]
    assert all(t for _, t in firsts) and len({int(i) for s, _ in firsts for i in s}) > 40
    M = made_up(n_strat=60, n_dates=70)
    M["fw"][:10, 0, :] = np.nan                             # ten strategies have no forward week at all
    M["lb"][:10, 0, :] += 1.0                               # and the best lookbacks, so they are picked
    cohorts, summary, _ = rolling.analyse({**DECL, "selections": [{"name": "top10", "kind": "top", "k": 10}]}, M)
    row = summary.row(0, named=True)
    assert row["unseen_picks"] == 10 * 70 and cohorts["sel"].abs().max() == 0.0      # picked, and counted as cash


def test_sleeves_bootstrap_and_sign_test():
    w, dd = rolling.sleeve_curve(np.full(21, 0.07), 7)
    assert w == pytest.approx(1.07 ** 3) and dd == 0.0
    w2, dd2 = rolling.sleeve_curve(np.r_[np.full(7, -0.5), np.full(14, 0.0)], 7)
    assert w2 == pytest.approx(0.5) and dd2 == pytest.approx(-0.5)
    rng = np.random.default_rng(0)
    mean, lo, p = rolling.block_bootstrap_mean(np.full(40, 0.01) + rng.normal(0, 0.001, 40), 4, 400, rng)
    assert mean == pytest.approx(0.01, abs=1e-3) and lo > 0 and p == 0.0
    assert rolling.sign_test(np.array([1.0, 1.0, 1.0, -1.0])) == (3, 4, pytest.approx(5 / 16))
    assert rolling.spearman(np.arange(10.0), np.arange(10.0) ** 3) == pytest.approx(1.0)
