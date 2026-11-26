"""Strategy spec v1: the form round-trips, a bare spec is the census rule,
gates read only closed bars, and hold and exits equal plain loops."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from strategy import feed, indicators as ind, rules
from strategy import spec as sp
from tests.test_paper import W5, make_bars

FULL = """
rule: sma_cross
params: {fast: 5, slow: 20}
cadence: time_5m
confirm: 2
gates:
  - {rule: price_sma, params: {n: 30}}
  - {rule: price_sma, params: {n: 10}, cadence: time_15m}
  - {rule: roc, params: {n: 12}, cadence: time_15m, instrument: MKT}
hold: {min_hold: 4, cooldown: 3}
exits:
  - {kind: time_stop, bars: 30}
  - {kind: trail_atr, n: 14, k: 2.5}
"""


def getter(series: dict):
    return lambda inst, cad: series.get((inst, cad))


def world(n: int = 900):
    a, m = make_bars(n=n, seed=3), make_bars(n=n, seed=8)
    return {("T", "time_5m"): a, ("T", "time_15m"): feed.aggregate(a, 3 * W5),
            ("MKT", "time_5m"): m, ("MKT", "time_15m"): feed.aggregate(m, 3 * W5)}


def test_spec_round_trips_and_names_itself():
    d = yaml.safe_load(FULL)
    s = sp.from_dict(d)
    assert sp.from_dict(s.to_dict()) == s and s.to_dict() == sp.from_dict(s.to_dict()).to_dict()
    assert s.id == ("sma_cross(5,20)|time_5m|confirm(2)|gate[price_sma(30)]|gate[price_sma(10)@15m]|"
                    "gate[MKT:roc(12)@15m]|min_hold(4)|cooldown(3)|exit[time_stop(30)]|exit[trail_atr(14,2.5)]")
    assert len(s.sha) == 64 and s.sha == sp.from_dict(d).sha
    assert sp.series_needed(s, "T") == [("T", "time_5m"), ("T", "time_15m"), ("MKT", "time_15m")]
    b = sp.bare("roc", {"n": 60}, "time_8h")
    assert b.id == "roc(60)|time_8h" and not b.layered and b.to_dict() == {"rule": "roc", "params": {"n": 60}, "cadence": "time_8h"}
    for bad in ({"rule": "nope", "params": {}, "cadence": "time_5m"},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_7m"},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "exits": [{"kind": "moon"}]},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "exits": [{"kind": "time_stop"}]},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "typo": 1},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "side": "long_short", "confirm": 2}):
        with pytest.raises((KeyError, ValueError)):
            sp.from_dict(bad)


def test_a_bare_spec_is_the_census_rule():
    w = world()
    for name, params in (("sma_cross", {"fast": 5, "slow": 20}), ("taker_ratio", {"n": 14}), ("donchian", {"entry": 20, "exit": 10})):
        for side in ("long_flat", "long_short"):
            st, va = sp.evaluate(sp.bare(name, params, "time_5m", side), "T", getter(w))
            rs, rv = rules.compute(name, params, w[("T", "time_5m")])
            assert np.array_equal(st, rs) and np.array_equal(va, rv)


def test_a_gate_reads_the_last_closed_bar_of_its_own_series():
    w = world()
    base = w[("T", "time_5m")]
    s = sp.from_dict({"rule": "dow_weekday", "params": {}, "cadence": "time_5m",
                      "gates": [{"rule": "roc", "params": {"n": 4}, "cadence": "time_15m"}]})
    st, va = sp.evaluate(s, "T", getter(w))
    g = w[("T", "time_15m")]
    gs, gv = rules.compute("roc", {"n": 4}, g)
    wd, _ = rules.compute("dow_weekday", {}, base)
    for t in range(base["ts_ms"].size):
        closed = np.flatnonzero(g["ts_ms"] <= base["ts_ms"][t])
        want = bool(closed.size and gv[closed[-1]] and gs[closed[-1]] > 0 and wd[t] > 0)
        assert bool(st[t] > 0) == want
    # a 5m bar that closes inside a 15m bucket must not see that bucket
    inside = np.flatnonzero(base["ts_ms"] % (3 * W5) != 0)
    t = int(inside[200])
    cut = {}
    for k, b in w.items():
        hi = t + 1 if k == ("T", "time_5m") else int(np.searchsorted(b["ts_ms"], base["ts_ms"][t], side="right"))
        cut[k] = {c: v[:hi] for c, v in b.items()}
    st_cut, _ = sp.evaluate(s, "T", getter(cut))
    assert st_cut[-1] == st[t]


def ref_hold(on, min_hold, cooldown):
    out = np.zeros(on.size, dtype=bool)
    in_pos, entered, free_at = False, -1, 0
    for t in range(on.size):
        if in_pos:
            if on[t] or (t - entered) < min_hold:
                out[t] = True
                continue
            in_pos, free_at = False, t + cooldown
        if on[t] and t >= free_at:
            in_pos, entered = True, t
            out[t] = True
    return out


def ref_exits(on, bars, exits):
    close = bars["close"]
    atrs = {e["n"]: ind.atr(bars["high"], bars["low"], close, e["n"]) for e in exits if e["kind"] == "trail_atr"}
    pos = np.zeros(on.size, dtype=bool)
    in_run = stopped = False
    start, hwm = 0, 0.0
    for t in range(on.size):
        if not on[t]:
            in_run = stopped = False
            continue
        if not in_run:
            in_run, stopped, start, hwm = True, False, t, close[t]
        hwm = max(hwm, close[t])
        for e in exits:
            k = e["kind"]
            if k == "time_stop":
                stopped |= (t - start) >= e["bars"]
            elif k == "trail_pct":
                stopped |= bool(close[t] <= hwm * (1.0 - e["pct"]))
            elif k == "trail_atr":
                a = atrs[e["n"]][t]
                stopped |= bool(np.isfinite(a) and close[t] < hwm - e["k"] * a)
            elif k == "stop_loss":
                stopped |= bool(close[t] <= close[start] * (1.0 - e["pct"]))
            elif k == "take_profit":
                stopped |= bool(close[t] >= close[start] * (1.0 + e["pct"]))
        pos[t] = not stopped
    return pos


def test_hold_and_exits_equal_plain_loops():
    bars = make_bars(n=1500, seed=21)
    rng = np.random.default_rng(4)
    for trial in range(30):
        on = np.repeat(rng.random(400) < rng.uniform(0.2, 0.7), rng.integers(1, 9, 400))[:1500]
        on = np.r_[on, np.zeros(1500 - on.size, dtype=bool)]
        mh, cd = int(rng.integers(0, 12)), int(rng.integers(0, 9))
        assert np.array_equal(sp.apply_hold(on, mh, cd), ref_hold(on, mh, cd)), (trial, mh, cd)
        menu = [{"kind": "time_stop", "bars": int(rng.integers(1, 20))}, {"kind": "trail_pct", "pct": 0.004},
                {"kind": "trail_atr", "n": 14, "k": 1.5}, {"kind": "stop_loss", "pct": 0.005},
                {"kind": "take_profit", "pct": 0.006}]
        exits = tuple(e for e, keep in zip(menu, rng.random(5) < 0.5) if keep)
        got, _ = sp.apply_exits(on, bars, exits)
        assert np.array_equal(got, ref_exits(on, bars, exits)), (trial, exits)


def test_a_layered_spec_never_reads_ahead_and_survives_a_short_history():
    w = world(n=1200)
    s = sp.from_dict(yaml.safe_load(FULL))
    base = w[("T", "time_5m")]
    full, valid = sp.evaluate(s, "T", getter(w))
    assert full.any() and valid.any()
    rng = np.random.default_rng(0)
    for t in rng.integers(400, 1199, 40):
        now = base["ts_ms"][t]

        def upto(inst, cad, keep=0):
            b = w[(inst, cad)]
            hi = int(np.searchsorted(b["ts_ms"], now, side="right"))
            return {c: v[(max(0, hi - keep) if keep else 0): hi] for c, v in b.items()}

        assert sp.reading(s, "T", upto) == full[t]                                  # later bars removed
        assert sp.reading(s, "T", lambda i, c: upto(i, c, 350)) == full[t]          # only the last 350 bars kept


def test_an_open_gate_only_waits_and_an_in_period_placebo_keeps_each_period_time_in():
    w = world(n=1200)
    base = w[("T", "time_5m")]
    gate = {"rule": "price_sma", "params": {"n": 40}, "cadence": "time_15m"}
    bare, bare_valid = sp.evaluate(sp.bare("sma_cross", {"fast": 5, "slow": 20}, "time_5m"), "T", getter(w))
    opened = sp.from_dict({"rule": "sma_cross", "params": {"fast": 5, "slow": 20}, "cadence": "time_5m", "gates": [{**gate, "open": True}]})
    st, va = sp.evaluate(opened, "T", getter(w))
    real, real_valid = sp.evaluate(sp.from_dict({**opened.to_dict(), "gates": [gate]}), "T", getter(w))
    assert np.array_equal(va, real_valid) and va.sum() < bare_valid.sum()          # same warm-up as the real gate
    assert np.array_equal(st[va], (bare[va] > 0).astype(np.int8)) and not st[~va].any()
    assert opened.analysis_only and opened.causal and opened.id.endswith("gate[price_sma(40)@15m~open]")

    g15 = w[("T", "time_15m")]
    mid = int(g15["ts_ms"][g15["ts_ms"].size // 2])
    periods = [[int(g15["ts_ms"][0]) - 1, mid], [mid, int(g15["ts_ms"][-1])]]
    placebo = sp.from_dict({"rule": "hold", "params": {}, "cadence": "time_15m",
                            "gates": [{"rule": "price_sma", "params": {"n": 40}, "roll": 0.5, "roll_within": periods}]})
    real15 = sp.from_dict({"rule": "hold", "params": {}, "cadence": "time_15m", "gates": [{"rule": "price_sma", "params": {"n": 40}}]})
    ps, pv = sp.evaluate(placebo, "T", getter(w))
    rs, rv = sp.evaluate(real15, "T", getter(w))
    assert np.array_equal(pv, rv) and not np.array_equal(ps, rs)                    # warm-up stays put, the path moves
    for a, b in periods:
        m = (g15["ts_ms"] > a) & (g15["ts_ms"] <= b)
        assert ps[m].sum() == rs[m].sum() and rs[m].sum() > 0                       # the same time in, period by period
    assert placebo.analysis_only and not placebo.causal and "~roll(0.5,in-period)" in placebo.id
    assert sp.from_dict(placebo.to_dict()) == placebo
    with pytest.raises(ValueError):
        from strategy import paper
        import tempfile, pathlib
        f = pathlib.Path(tempfile.mkdtemp()) / "b.yaml"
        f.write_text(yaml.safe_dump({"id": "x", "instruments": ["T"], "strategies": [opened.to_dict()]}), encoding="utf-8")
        paper.load_book(f)


def xs_world(n: int = 700, coins: int = 7):
    w = {(f"C{i}", "time_5m"): make_bars(n=n, seed=30 + i) for i in range(coins)}
    short = make_bars(n=n, seed=99)
    w[("LATE", "time_5m")] = {k: v[300:] for k, v in short.items()}            # a coin listed later
    return w, [f"C{i}" for i in range(coins)] + ["LATE"]


def test_xs_rank_equals_a_plain_ranking_and_never_reads_ahead():
    w, universe = xs_world()
    for positive in (False, True):
        s = sp.from_dict({"rule": "xs_rank", "params": {"n": 12, "k": 3, "positive": positive}, "cadence": "time_5m", "universe": universe})
        assert sp.from_dict(s.to_dict()) == s and s.family == "xsection" and s.id.startswith("xs_rank(12,3,")
        assert sp.series_needed(s, "C2")[0] == ("C2", "time_5m") and len(sp.series_needed(s, "C2")) == len(universe)
        for inst in ("C2", "LATE"):
            st, va = sp.evaluate(s, inst, getter(w))
            ts = w[(inst, "time_5m")]["ts_ms"]
            for t in range(0, ts.size, 7):
                rets = {}
                for u in universe:
                    b = w[(u, "time_5m")]
                    i = int(np.searchsorted(b["ts_ms"], ts[t], side="right")) - 1
                    if i >= 12:
                        rets[u] = b["close"][i] / b["close"][i - 12] - 1.0
                ok = inst in rets and len(rets) >= 5
                want = ok and (1 + sum(v > rets[inst] for v in rets.values())) <= 3 and (not positive or rets[inst] > 0)
                assert bool(va[t]) == ok and bool(st[t]) == bool(want), (inst, t)
            t = ts.size - 40                                                    # later bars removed, and a short history
            now = ts[t]

            def upto(i, c, keep=0):
                b = w[(i, c)]
                hi = int(np.searchsorted(b["ts_ms"], now, side="right"))
                return {col: v[(max(0, hi - keep) if keep else 0): hi] for col, v in b.items()}

            assert sp.reading(s, inst, upto) == st[t] and sp.reading(s, inst, lambda i, c: upto(i, c, 60)) == st[t]
    held = np.array([sp.evaluate(s, u, getter(w))[0][-1] for u in universe])
    assert held.sum() <= 3                                                      # never more than k coins at one close
    with pytest.raises(KeyError):
        sp.from_dict({"rule": "xs_rank", "params": {"n": 12, "k": 3}, "cadence": "time_5m"})          # no universe
    with pytest.raises(KeyError):
        sp.from_dict({"rule": "roc", "params": {"n": 12}, "cadence": "time_5m", "universe": universe})
