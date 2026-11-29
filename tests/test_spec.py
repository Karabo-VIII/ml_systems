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
                {"rule": "roc", "params": {"length": 5}, "cadence": "time_5m"},                                  # a misspelled setting
                {"rule": "rsi2_pullback", "params": {"trend": 200, "n": 2, "lo": 10, "exit_n": 5}, "cadence": "time_5m"},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "gates": [{"rule": "price_sma", "params": {"len": 9}}]},
                {"rule": "vote", "params": {"enter": 0.5, "exit": 0.5}, "cadence": "time_5m", "members": [{"rule": "roc", "params": {}}]},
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
    atrs = {e["n"]: ind.atr(bars["high"], bars["low"], close, e["n"]) for e in exits if "n" in e}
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
            elif k == "stop_atr":
                a = atrs[e["n"]][start]
                stopped |= bool(np.isfinite(a) and close[t] <= close[start] - e["k"] * a)
            elif k == "target_atr":
                a = atrs[e["n"]][start]
                stopped |= bool(np.isfinite(a) and close[t] >= close[start] + e["k"] * a)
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
                {"kind": "take_profit", "pct": 0.006}, {"kind": "stop_atr", "n": 10, "k": 1.0},
                {"kind": "target_atr", "n": 14, "k": 1.2}]
        exits = tuple(e for e, keep in zip(menu, rng.random(7) < 0.5) if keep)
        got, _ = sp.apply_exits(on, bars, exits)
        assert np.array_equal(got, ref_exits(on, bars, exits)), (trial, exits)


def ref_edge(on, ok, bars, exits, rearm):
    """Entry-only trades, one bar at a time: flat at an edge, enter; in a
    trade, only an exit or an invalid bar ends it."""
    close = bars["close"]
    atrs = {e["n"]: ind.atr(bars["high"], bars["low"], close, e["n"]) for e in exits if "n" in e}
    live = ok.copy()
    for a in atrs.values():
        live &= np.isfinite(a)
    pos = np.zeros(on.size, dtype=bool)
    in_trade, start, hwm = False, 0, 0.0
    for t in range(on.size):
        if in_trade:
            hwm = max(hwm, close[t])
            out = not live[t]
            for e in exits:
                k = e["kind"]
                if k == "time_stop":
                    out |= (t - start) >= e["bars"]
                elif k == "trail_pct":
                    out |= bool(close[t] <= hwm * (1.0 - e["pct"]))
                elif k == "trail_atr":
                    out |= bool(close[t] < hwm - e["k"] * atrs[e["n"]][t])
                elif k == "stop_loss":
                    out |= bool(close[t] <= close[start] * (1.0 - e["pct"]))
                elif k == "take_profit":
                    out |= bool(close[t] >= close[start] * (1.0 + e["pct"]))
                elif k == "stop_atr":
                    out |= bool(close[t] <= close[start] - e["k"] * atrs[e["n"]][start])
                elif k == "target_atr":
                    out |= bool(close[t] >= close[start] + e["k"] * atrs[e["n"]][start])
            if out:
                in_trade = False                      # and an edge on this bar is not taken
            else:
                pos[t] = True
            continue
        if t >= rearm and on[t] and not on[t - rearm:t].any() and live[t]:
            in_trade, start, hwm = True, t, close[t]
            pos[t] = True
    return pos


def test_edge_entry_equals_a_plain_loop():
    bars = make_bars(n=1500, seed=21)
    rng = np.random.default_rng(9)
    lengths = []
    for trial in range(40):
        on = np.repeat(rng.random(500) < rng.uniform(0.1, 0.6), rng.integers(1, 7, 500))[:1500]
        on = np.r_[on, np.zeros(1500 - on.size, dtype=bool)]
        ok = np.ones(1500, dtype=bool)
        ok[:30] = False
        ok[rng.integers(0, 1500, int(rng.integers(0, 6)))] = False          # a few invalid bars inside the history
        on = on & ok
        menu = [{"kind": "trail_pct", "pct": 0.004}, {"kind": "trail_atr", "n": 14, "k": 1.5}, {"kind": "stop_loss", "pct": 0.005},
                {"kind": "take_profit", "pct": 0.006}, {"kind": "stop_atr", "n": 10, "k": 1.0}, {"kind": "target_atr", "n": 14, "k": 1.2}]
        exits = ({"kind": "time_stop", "bars": int(rng.integers(1, 40))},) + tuple(e for e, keep in zip(menu, rng.random(6) < 0.4) if keep)
        rearm = int(rng.integers(1, 5))
        got, good = sp.apply_edge(on, ok, bars, exits, rearm)
        want = ref_edge(on, ok, bars, exits, rearm)
        assert np.array_equal(got, want), (trial, exits, rearm)
        runs = np.diff(np.flatnonzero(np.diff(np.r_[False, got, False].astype(np.int8))))[0::2]
        assert runs.size and runs.max() <= exits[0]["bars"]                 # no trade outlasts the time stop
        lengths.append(int(runs.max()))
    assert max(lengths) > 10
    # the trade outlives its condition: somewhere the position is on while the rule is off
    on = np.zeros(200, dtype=bool)
    on[[50, 51, 120]] = True
    got, _ = sp.apply_edge(on, np.ones(200, dtype=bool), make_bars(n=200, seed=2), ({"kind": "time_stop", "bars": 10},), 1)
    assert np.flatnonzero(got).tolist() == list(range(50, 60)) + list(range(120, 130))
    e = sp.edges(np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1], dtype=bool), 2)
    assert np.flatnonzero(e).tolist() == [6, 10]                            # bar 0 and bar 2 are not edges at rearm 2


EDGE = """
rule: sma_cross
params: {fast: 5, slow: 20}
cadence: time_5m
gates:
  - {rule: price_sma, params: {n: 10}, cadence: time_15m}
entry: {kind: edge, rearm: 2}
exits:
  - {kind: time_stop, bars: 24}
  - {kind: target_atr, n: 14, k: 3.0}
  - {kind: stop_atr, n: 14, k: 1.5}
"""


def test_an_edge_spec_names_itself_never_reads_ahead_and_a_short_history_agrees():
    d = yaml.safe_load(EDGE)
    s = sp.from_dict(d)
    assert sp.from_dict(s.to_dict()) == s and s.layered
    assert s.id == ("sma_cross(5,20)|time_5m|gate[price_sma(10)@15m]|entry[edge,rearm(2)]|exit[time_stop(24)]|"
                    "exit[target_atr(14,3)]|exit[stop_atr(14,1.5)]")
    plain = sp.from_dict({**d, "entry": "edge"})
    assert plain.to_dict()["entry"] == "edge" and "|entry[edge]|" in plain.id and plain.id != s.id
    for bad in ({**d, "exits": [{"kind": "stop_atr", "n": 14, "k": 1.5}]},              # no time stop
                {**d, "hold": {"min_hold": 3}},
                {**d, "entry": "sometimes"},
                {**d, "entry": {"kind": "state", "rearm": 2}},
                {**d, "entry": {"kind": "edge", "rearm": 0}},
                {**d, "side": "long_short"}):
        with pytest.raises((KeyError, ValueError)):
            sp.from_dict(bad)
    w = world(n=1500)
    base = w[("T", "time_5m")]
    full, valid = sp.evaluate(s, "T", getter(w))
    state_form, _ = sp.evaluate(sp.from_dict({k: v for k, v in d.items() if k not in ("entry", "exits")}), "T", getter(w))
    assert full.sum() > 50 and ((full > 0) & (state_form == 0)).any()                   # held after the condition went off
    rng = np.random.default_rng(0)
    differ = 0
    for t in rng.integers(500, 1499, 60):
        now = base["ts_ms"][t]

        def upto(inst, cad, keep=0):
            b = w[(inst, cad)]
            hi = int(np.searchsorted(b["ts_ms"], now, side="right"))
            return {c: v[(max(0, hi - keep) if keep else 0): hi] for c, v in b.items()}

        assert sp.reading(s, "T", upto) == full[t]                                      # later bars removed
        differ += int(sp.reading(s, "T", lambda i, c: upto(i, c, 400)) != full[t])      # only the last 400 bars kept
    assert differ == 0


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


MEMBERS = [{"rule": "sma_cross", "params": {"fast": 5, "slow": 20}}, {"rule": "roc", "params": {"n": 12}},
           {"rule": "price_sma", "params": {"n": 30}}, {"rule": "donchian", "params": {"entry": 20, "exit": 10}},
           {"rule": "rsi_trend", "params": {"n": 14, "hi": 55.0, "lo": 45.0}}]


def test_vote_equals_a_plain_loop_and_resets_on_an_invalid_bar():
    bars = make_bars(n=900, seed=5)
    w = {("T", "time_5m"): bars}
    singles = [rules.compute(m["rule"], m["params"], bars) for m in MEMBERS]
    count = sum((st > 0).astype(int) for st, _ in singles)
    all_valid = np.logical_and.reduce([va for _, va in singles])
    for enter, exit_ in ((0.6, 0.6), (0.6, 0.4), (0.8, 0.2), (1.0, 0.2)):
        s = sp.from_dict({"rule": "vote", "params": {"enter": enter, "exit": exit_}, "cadence": "time_5m", "members": MEMBERS})
        assert sp.from_dict(s.to_dict()) == s and s.family == "consensus" and s.id.startswith(f"vote({enter:g},{exit_:g})|time_5m|of[5:")
        st, va = sp.evaluate(s, "T", getter(w))
        assert np.array_equal(va, all_valid)
        on, want = False, np.zeros(900, dtype=bool)
        for t in range(900):
            if not all_valid[t]:
                on = False                                   # an invalid bar puts the vote back to off
            elif count[t] >= enter * 5 - 1e-9:
                on = True
            elif count[t] < exit_ * 5 - 1e-9:
                on = False
            want[t] = on
        assert np.array_equal(st > 0, want), (enter, exit_)
        assert want.any() and not want.all()
    wide = sp.evaluate(sp.from_dict({"rule": "vote", "params": {"enter": 0.8, "exit": 0.2}, "cadence": "time_5m", "members": MEMBERS}), "T", getter(w))[0]
    plain = sp.evaluate(sp.from_dict({"rule": "vote", "params": {"enter": 0.6, "exit": 0.6}, "cadence": "time_5m", "members": MEMBERS}), "T", getter(w))[0]
    assert np.abs(np.diff(wide)).sum() < np.abs(np.diff(plain)).sum()          # a wider band trades less
    # a hole in one member's inputs resets the state, whatever it was
    holed = {k: v.copy() for k, v in bars.items()}
    holed["close"][500] = np.nan
    st, va = sp.evaluate(sp.from_dict({"rule": "vote", "params": {"enter": 0.6, "exit": 0.2}, "cadence": "time_5m", "members": MEMBERS}),
                         "T", getter({("T", "time_5m"): holed}))
    assert not va[500] and st[500] == 0
    for bad in ({"rule": "vote", "params": {"enter": 0.6, "exit": 0.4}, "cadence": "time_5m"},                       # no members
                {"rule": "vote", "params": {"enter": 0.4, "exit": 0.6}, "cadence": "time_5m", "members": MEMBERS},   # exit above enter
                {"rule": "vote", "params": {"enter": 0.6, "exit": 0.4}, "cadence": "time_5m", "members": [{"rule": "nope", "params": {}}]},
                {"rule": "roc", "params": {"n": 5}, "cadence": "time_5m", "members": MEMBERS},
                {"rule": "vote", "params": {"enter": 0.6, "exit": 0.4}, "cadence": "time_5m", "members": MEMBERS, "side": "long_short"}):
        with pytest.raises((KeyError, ValueError)):
            sp.from_dict(bad)


def test_vote_never_reads_ahead_and_a_short_history_agrees_once_the_share_has_left_the_band():
    bars = make_bars(n=1500, seed=11)
    w = {("T", "time_5m"): bars}
    s = sp.from_dict({"rule": "vote", "params": {"enter": 0.6, "exit": 0.4}, "cadence": "time_5m", "members": MEMBERS})
    full, _ = sp.evaluate(s, "T", getter(w))
    rng = np.random.default_rng(1)
    for t in rng.integers(600, 1499, 40):
        cut = {k: v[: t + 1] for k, v in bars.items()}
        assert sp.reading(s, "T", getter({("T", "time_5m"): cut})) == full[t]            # later bars removed
        short = {k: v[t + 1 - 400: t + 1] for k, v in bars.items()}
        assert sp.reading(s, "T", getter({("T", "time_5m"): short})) == full[t]          # only the last 400 bars kept


def test_breadth_gate_equals_a_plain_count_and_never_reads_ahead():
    w, universe = xs_world()
    g = {"rule": "breadth", "params": {"n": 50, "share": 0.5}, "universe": universe}
    s = sp.from_dict({"rule": "hold", "params": {}, "cadence": "time_5m", "gates": [g]})
    assert sp.from_dict(s.to_dict()) == s and "gate[breadth(50,0.5)among[8:" in s.id
    assert sp.series_needed(s, "C2")[0] == ("C2", "time_5m") and len(sp.series_needed(s, "C2")) == len(universe)
    paths = {}
    for inst in ("C2", "LATE"):
        st, va = sp.evaluate(s, inst, getter(w))
        ts = w[(inst, "time_5m")]["ts_ms"]
        for t in range(0, ts.size, 5):
            up = known = 0
            for u in universe:
                b = w[(u, "time_5m")]
                i = int(np.searchsorted(b["ts_ms"], ts[t], side="right")) - 1
                if i >= 49:
                    known += 1
                    up += b["close"][i] > b["close"][i - 49: i + 1].mean()
            ok = known >= 5
            assert bool(va[t]) == ok and bool(st[t]) == bool(ok and up >= 0.5 * known - 1e-9), (inst, t)
        paths[inst] = dict(zip(ts.tolist(), st.tolist()))
        t = ts.size - 30                                                         # later bars removed, and a short history
        now = ts[t]

        def upto(i, c, keep=0):
            b = w[(i, c)]
            hi = int(np.searchsorted(b["ts_ms"], now, side="right"))
            return {col: v[(max(0, hi - keep) if keep else 0): hi] for col, v in b.items()}

        assert sp.reading(s, inst, upto) == st[t] and sp.reading(s, inst, lambda i, c: upto(i, c, 120)) == st[t]
    common = set(paths["C2"]) & set(paths["LATE"])                               # one path for every coin, where both have bars
    assert len(common) > 300 and all(paths["C2"][k] == paths["LATE"][k] for k in common)
    assert 0 < sum(paths["C2"].values()) < len(paths["C2"])
    for bad in ({**g, "universe": []}, {**g, "instrument": "C1"}, {"rule": "price_sma", "params": {"n": 5}, "universe": universe},
                {"rule": "breadth", "params": {"n": 50}, "universe": universe}):
        with pytest.raises(KeyError):
            sp.from_dict({"rule": "hold", "params": {}, "cadence": "time_5m", "gates": [bad]})


def test_a_kept_gate_stays_real_in_the_placebo_and_the_warm_base_and_the_common_placebo_path_is_one_path():
    from strategy import surface
    w, universe = xs_world(n=900)
    decl = {"side": "long_flat", "cadences": ["time_5m"], "periods": {"a": ["2020-01-01", "2020-01-02"]}}
    lay = {"base": [{"rule": "roc", "params": {"n": 12}, "cadence": "time_5m"}], "warm_base": True, "placebo_roll": 0.5,
           "variants": {"both": {"gates": [{"rule": "price_sma", "params": {"n": 30}, "keep": True},
                                           {"rule": "breadth", "params": {"n": 50, "share": 0.5}, "universe": universe}]},
                        "plain": {"gates": [{"rule": "price_sma", "params": {"n": 30}}]}}}
    rows = surface.layer_rows(decl, lay)
    by = {(r["variant"], r["role"]): r["spec"] for r in rows}
    assert [r["role"] for r in rows] == ["base", "variant", "placebo", "warm", "variant", "placebo", "warm"]
    kept_p, kept_w = by[("both", "placebo")].gates, by[("both", "warm")].gates
    assert not kept_p[0].roll and kept_p[1].roll == 0.5 and not kept_w[0].open and kept_w[1].open
    assert by[("plain", "placebo")].gates[0].roll == 0.5 and by[("plain", "warm")].gates[0].open
    assert by[("both", "variant")].gates == tuple(sp.from_dict(by[("both", "variant")].to_dict()).gates)
    # the warm base of the composite is the rule behind the kept gate alone, on the breadth gate's valid bars
    warm, wv = sp.evaluate(by[("both", "warm")], "C2", getter(w))
    alone, av = sp.evaluate(by[("plain", "variant")], "C2", getter(w))
    assert np.array_equal(warm[wv], alone[wv]) and wv.sum() < av.sum()
    # the rolled breadth path is one path for every coin with the same bars
    hold_p = sp.from_dict({"rule": "hold", "params": {}, "cadence": "time_5m",
                           "gates": [{"rule": "breadth", "params": {"n": 50, "share": 0.5}, "universe": universe, "roll": 0.5}]})
    a, _ = sp.evaluate(hold_p, "C1", getter(w))
    b, _ = sp.evaluate(hold_p, "C4", getter(w))
    assert np.array_equal(a, b) and 0 < a.sum() < a.size


def test_clock_specs_scale_every_length_by_the_ratio_of_the_bar_widths():
    from strategy import surface
    k = {"census": "config/strategy_static_2020.yaml", "skip_rules": ["coin_flip", "dow_weekday"],
         "pairs": {"time_15m": ["time_4h"], "time_1h": ["time_2h"]}, "slow": ["time_4h"], "twin_hold": True}
    rows = surface.clock_specs(k)
    pick = lambda form, fast, slow, rule: [r for r in rows if (r["form"], r["fast"], r["slow"], r["rule"]) == (form, fast, slow, rule)]
    slow = pick("slow", "time_4h", "time_4h", "sma_cross")
    assert {"fast": 10, "slow": 50} in [r["spec"]["params"] for r in slow]
    bare = [r for r in pick("bare", "time_15m", "time_4h", "sma_cross") if r["base_params"] == {"fast": 10, "slow": 50}][0]
    assert bare["ratio"] == 16 and bare["spec"] == {"rule": "sma_cross", "params": {"fast": 160, "slow": 800}, "cadence": "time_15m"}
    twin = [r for r in pick("twin", "time_15m", "time_4h", "sma_cross") if r["base_params"] == {"fast": 10, "slow": 50}][0]
    assert twin["spec"]["hold"] == {"min_hold": 16, "cooldown": 16} and twin["spec"]["params"] == bare["spec"]["params"]
    kelt = pick("bare", "time_1h", "time_2h", "keltner")[0]
    assert kelt["ratio"] == 2 and kelt["spec"]["params"] == {"n": 40, "k": 2.0}                 # a multiplier is not a length
    assert not [r for r in rows if r["rule"] in ("coin_flip", "dow_weekday")]
    for r in rows:
        sp.from_dict(r["spec"])
