"""The trip table: its trips are the surface runner's trips, its excursions
equal a plain loop, and its days compound to the scored wealth."""

from __future__ import annotations

import numpy as np

from strategy import indicators as ind
from strategy import spec as sp
from strategy import surface, trips
from strategy.census import account, make_asset, side_target
from tests.test_ledger import DAY, T0, _Uni, _bars

RATE = 0.0012


def test_excursions_equal_a_plain_loop():
    rng = np.random.default_rng(3)
    n = 3000
    high = 100.0 + rng.normal(0, 1, n).cumsum()
    low = high - rng.uniform(0.1, 2.0, n)
    cuts = np.sort(rng.choice(np.arange(1, n - 1), 400, replace=False))
    entries, exits = cuts[0::2], cuts[1::2]
    level = high[entries] + rng.uniform(-0.5, 3.0, entries.size)
    got = trips.excursions(entries, exits, high, low, level)
    for i, (e, x) in enumerate(zip(entries, exits)):
        h, lo = high[e:x], low[e:x]
        assert got["best"][i] == h.max() and got["worst"][i] == lo.min()
        assert got["bars_to_best"][i] == int(np.argmax(h)) and got["bars_to_worst"][i] == int(np.argmin(lo))
        hit = np.flatnonzero(h >= level[i])
        assert got["touch"][i] == (int(hit[0]) if hit.size else -1)
    assert (got["touch"] == -1).any() and (got["touch"] > 0).any()
    assert "touch" not in trips.excursions(entries, exits, high, low)


def _world():
    start = T0 + 365 * DAY
    coins = {c: _bars(24 * 120, 3_600_000, 70 + i, start=start) for i, c in enumerate(["A", "B", "C"])}
    for b in coins.values():                                        # real ranges, so a target can be touched inside a bar
        rng = np.random.default_rng(int(b["close"][0] * 1000) % 97)
        b["high"] = np.maximum(b["open"], b["close"]) * (1.0 + rng.uniform(0, 0.02, b["close"].size))
        b["low"] = np.minimum(b["open"], b["close"]) * (1.0 - rng.uniform(0, 0.02, b["close"].size))
    periods = {"first": (start, start + 60 * DAY), "second": (start + 60 * DAY, start + 100 * DAY)}   # the last 20 days are in no period
    return _Uni({(c, "time_1h"): b for c, b in coins.items()}), {"instruments": list(coins)}, periods


def test_trip_rows_are_the_surface_trips_and_days_compound_to_the_scored_wealth():
    uni, decl, periods = _world()
    specs = [sp.bare("sma_cross", {"fast": 10, "slow": 50}, "time_1h"),
             sp.from_dict({"rule": "sma_cross", "params": {"fast": 5, "slow": 20}, "cadence": "time_1h", "entry": "edge",
                           "exits": [{"kind": "time_stop", "bars": 24}, {"kind": "target_atr", "n": 22, "k": 1.5},
                                     {"kind": "stop_atr", "n": 22, "k": 3.0}]})]
    for spec in specs:
        tr, dy = trips.spec_rows(uni, decl, periods, spec, RATE)
        assert tr.height > 20 and set(tr["period"].unique()) == {"first", "second"}
        assert (tr["touch_bars"].null_count() == tr.height) == (spec.entry != sp.EDGE)
        for inst in decl["instruments"]:
            bars = uni.get(inst, "time_1h")
            ts = bars["ts_ms"]
            state, _ = sp.evaluate(spec, inst, uni.get)
            a = make_asset(inst, bars, np.full(ts.size, RATE))
            net, held, _ = account(side_target(state, spec.side), a.gap, a.intra, a.rate)
            mine = tr.filter(tr["instrument"] == inst)
            for p, m in surface.period_masks(ts, periods, 0).items():
                n, wins, s, _ = surface.trade_stats(net, held, m)
                rows = mine.filter(mine["period"] == p)
                assert rows.height == n and int((rows["net"] > 0).sum()) == wins and np.isclose(rows["net"].sum(), s)
                d = dy.filter((dy["instrument"] == inst) & (dy["day"] >= (periods[p][0]) // DAY) & (dy["day"] < periods[p][1] // DAY))
                assert np.isclose(np.prod(1.0 + d["ret"].to_numpy()), np.prod(1.0 + net[m]))
                assert d["bars"].sum() == int(m.sum()) and np.isclose((d["held"] * d["bars"]).sum(), (held[m] != 0).sum())
            # one trip by hand, from the bars
            r = mine.row(mine.height // 2, named=True)
            e = int(np.searchsorted(bars["ts_open_ms"], r["entry_ts"]))
            x = int(np.searchsorted(bars["ts_open_ms"], r["exit_ts"]))
            assert x - e == r["bars"] and held[e] == 1 and held[e - 1] == 0 and held[x] == 0 and held[x - 1] == 1
            assert r["decision_ts"] == ts[e - 1] and r["decision_close"] == bars["close"][e - 1] and r["last_close"] == bars["close"][x - 1]
            assert r["entry_price"] == bars["open"][e] and r["exit_price"] == bars["open"][x]
            assert np.isclose(r["gross"], bars["open"][x] / bars["open"][e] - 1.0)
            assert np.isclose(r["net"], np.prod(1.0 + net[e:x + 1]) - 1.0)
            assert np.isclose(r["best"], bars["high"][e:x].max() / bars["open"][e] - 1.0)
            assert np.isclose(r["worst"], bars["low"][e:x].min() / bars["open"][e] - 1.0)
            atr = ind.atr(bars["high"], bars["low"], bars["close"], trips.ATR_N)
            assert np.isclose(r["atr_frac"], atr[e - 1] / bars["close"][e - 1])
            if spec.entry == sp.EDGE:
                level = bars["close"][e - 1] + 1.5 * atr[e - 1]
                hit = np.flatnonzero(bars["high"][e:x] >= level)
                assert r["touch_bars"] == (int(hit[0]) if hit.size else -1)
        if spec.entry == sp.EDGE:
            assert tr["bars"].max() <= 24 and (tr["touch_bars"] >= 0).any() and (tr["touch_bars"] == -1).any()
    # no trip and no day outside the declared periods
    tr, dy = trips.spec_rows(uni, decl, periods, specs[0], RATE)
    last = max(b for _, b in periods.values())
    assert tr["entry_ts"].max() < last and dy["day"].max() < last // DAY


def test_the_spec_table_names_the_base_and_the_item_of_every_declared_spec():
    from strategy.census import load_declaration
    from pipeline.paths import repo_root
    decl, _ = load_declaration(repo_root() / "config" / "static_exits_v1.yaml")
    specs = surface.specs_of(decl)
    t = trips.spec_table(decl, specs)
    assert t.height == len(specs) == 4416 and t["spec"].n_unique() == t.height
    assert sorted(t["item"].unique()) == sorted(["own", "time12", "time48", "trail3", "trail5", "pct5", "tp3_sl1.5", "tp1.5_sl3"])
    per_base = t.group_by("base").len()
    assert per_base.height == 552 and (per_base["len"] == 8).all()
    own = t.filter(t["item"] == "own")
    assert (own["spec"] == own["base"]).all() and int((own["family"] == "control").sum()) == 14 * 6
    one = t.filter(t["spec"] == "keltner(20,2)|time_4h|entry[edge]|exit[time_stop(48)]|exit[target_atr(22,3)]|exit[stop_atr(22,1.5)]").row(0, named=True)
    assert one["base"] == "keltner(20,2)|time_4h" and one["item"] == "tp3_sl1.5" and one["family"] == "breakout"
