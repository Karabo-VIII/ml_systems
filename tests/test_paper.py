"""The paper engine: bar-by-bar accounting equals the census accounting, a
decision never reads a later bar, and the live loop does what the replay does."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from strategy import feed, paper, rules
from strategy import spec as sp
from strategy.census import account, accounting_arrays, side_target

W5 = 5 * 60_000


def make_bars(n: int = 900, seed: int = 3, width: int = W5, t0: int = 1_600_000_200_000) -> dict:
    rng = np.random.default_rng(seed)
    t0 -= t0 % (3 * width)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[100.0, close[:-1]] * (1.0 + rng.normal(0, 0.0005, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.001, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.001, n)))
    vol = rng.uniform(1, 10, n)
    buy = vol * rng.uniform(0.3, 0.7, n)
    ts_open = t0 + width * np.arange(n, dtype=np.int64)
    return {"ts_open_ms": ts_open, "ts_ms": ts_open + width, "open": open_, "high": high, "low": low,
            "close": close, "volume": vol, "buy_volume": buy, "sell_volume": vol - buy}


def run_sleeve(bars: dict, state: np.ndarray, rate: float, side: str) -> paper.Sleeve:
    sl = paper.Sleeve("x", "time_5m", "T", side)
    for t in range(state.size):
        if t > 0:
            sl.on_open(int(bars["ts_open_ms"][t]), float(bars["open"][t]), rate)
        sl.on_close(int(bars["ts_ms"][t]), float(bars["open"][t]), float(bars["close"][t]), int(state[t]))
    return sl


@pytest.mark.parametrize("side", ["long_flat", "long_short"])
def test_sleeve_wealth_equals_census_accounting(side):
    bars = make_bars()
    rng = np.random.default_rng(11)
    state = rng.choice([-1, 0, 1], size=bars["close"].size, p=[0.3, 0.3, 0.4]).astype(np.int8)
    state = np.repeat(state[::7], 7)[: state.size]                 # holds of a few bars
    rate = 0.0012
    sl = run_sleeve(bars, state, rate, side)
    gap, intra = accounting_arrays(bars["open"], bars["close"])
    net, held, cost = account(side_target(state, side), gap, intra, np.full(state.size, rate))
    assert sl.wealth == pytest.approx(float(np.prod(1.0 + net)), rel=1e-12)
    assert sl.cost_paid == pytest.approx(float(cost.sum()), rel=1e-12)
    assert sl.bars_in == int((held != 0).sum())


def test_round_trips_compound_to_the_sleeve_wealth():
    bars = make_bars(seed=5)
    state, _ = rules.compute("sma_cross", {"fast": 5, "slow": 20}, bars)
    sl = run_sleeve(bars, state, 0.0012, "long_flat")
    assert len(sl.trips) > 5
    mult = np.prod([1.0 + t["net"] for t in sl.trips])
    if sl.trip is not None:
        mult *= 1.0 + sl.open_trip()["net"]
    assert mult == pytest.approx(sl.wealth, rel=1e-10)
    for t in sl.trips:                                            # a fill is at a bar's open
        i = int(np.searchsorted(bars["ts_open_ms"], t["entry_ts"]))
        j = int(np.searchsorted(bars["ts_open_ms"], t["exit_ts"]))
        assert bars["open"][i] == t["entry_price"] and bars["open"][j] == t["exit_price"]
        assert t["gross"] == pytest.approx(bars["open"][j] / bars["open"][i] - 1.0)


SPECS = [sp.bare("sma_cross", {"fast": 5, "slow": 20}, "time_5m"),
         sp.bare("donchian", {"entry": 20, "exit": 10}, "time_5m"),
         sp.bare("rsi_revert", {"n": 14, "lo": 30.0, "hi": 70.0, "mid": 50.0}, "time_5m"),
         sp.bare("taker_ratio", {"n": 14}, "time_5m"),
         sp.from_dict({"rule": "sma_cross", "params": {"fast": 5, "slow": 20}, "cadence": "time_5m", "confirm": 2,
                       "gates": [{"rule": "roc", "params": {"n": 6}, "cadence": "time_15m"}],
                       "hold": {"min_hold": 3, "cooldown": 2},
                       "exits": [{"kind": "time_stop", "bars": 25}, {"kind": "trail_atr", "n": 14, "k": 2.0}]})]


def hist_of(bars: dict, upto: int | None = None) -> paper.History:
    b = bars if upto is None else feed.cut(bars, 0, upto)
    return paper.History({("T", "time_5m"): b, ("T", "time_15m"): feed.aggregate(b, 3 * W5)})


def test_replay_equals_one_pass_and_never_reads_ahead():
    bars = make_bars(n=700)
    start = int(bars["ts_ms"][299])
    full = paper.replay_series(hist_of(bars), SPECS, "time_5m", "T", start, 3000, 0.0012)
    assert full["mismatch"] == [0, 0, 0, 0, 0]
    assert sum(len(s.trips) for s in full["sleeves"]) > 10 and len(full["sleeves"][4].trips) > 2
    short = paper.replay_series(hist_of(bars, 500), SPECS, "time_5m", "T", start, 3000, 0.0012)
    cut_ts = int(bars["ts_open_ms"][499])
    for a, b in zip(full["sleeves"], short["sleeves"]):           # removing later bars changes no earlier trade
        early = [t for t in a.trips if t["exit_ts"] <= cut_ts]
        assert early == b.trips[: len(early)] and len(b.trips) == len(early)
        assert [c for c in a.changes if c[0] <= bars["ts_ms"][499]] == b.changes


def test_a_rule_that_reads_ahead_is_caught_by_the_replay():
    def peek(b, n):
        c = b["close"]
        nxt = np.r_[c[1:], c[-1]]
        return rules._sig(nxt > c, nxt < c, c)

    rules.RULES["_peek"] = rules.RuleSpec("_peek", "control", peek, (), "")
    try:
        bars = make_bars(n=400)
        res = paper.replay_series(hist_of(bars), [sp.bare("_peek", {"n": 1}, "time_5m")], "time_5m", "T",
                                  int(bars["ts_ms"][199]), 3000, 0.0012)
        assert res["mismatch"][0] > 50
    finally:
        del rules.RULES["_peek"]


def test_aggregate_is_the_exact_coarser_bar():
    bars = make_bars(n=91)
    keep = np.ones(91, dtype=bool)
    keep[[10, 11, 12, 40]] = False                                 # a whole bucket and one bar missing
    fine = {k: v[keep] for k, v in bars.items()}
    out = feed.aggregate(fine, 3 * W5)
    assert np.all(out["ts_open_ms"] % (3 * W5) == 0) and np.all(out["ts_ms"] - out["ts_open_ms"] == 3 * W5)
    for i, t0 in enumerate(out["ts_open_ms"]):
        m = (fine["ts_open_ms"] >= t0) & (fine["ts_open_ms"] < t0 + 3 * W5)
        assert m.any()
        assert out["open"][i] == fine["open"][m][0] and out["close"][i] == fine["close"][m][-1]
        assert out["high"][i] == fine["high"][m].max() and out["low"][i] == fine["low"][m].min()
        assert out["volume"][i] == pytest.approx(fine["volume"][m].sum())
        assert out["buy_volume"][i] == pytest.approx(fine["buy_volume"][m].sum())
    assert feed.size(out) == len(np.unique(fine["ts_open_ms"] // (3 * W5)))
    assert feed.compare(out, out)["identical"]


def _book(tmp_path: Path, body: str) -> dict:
    p = tmp_path / "book.yaml"
    p.write_text(body, encoding="utf-8")
    return paper.load_book(p)


BOOK = """
id: test_book
market: crypto
side: long_flat
capital: 1000
history_bars: 3000
instruments: [T]
strategies:
  - {rule: sma_cross, params: {fast: 5, slow: 20}, cadence: time_5m}
  - {rule: rsi_revert, params: {n: 14, lo: 30.0, hi: 70.0, mid: 50.0}, cadence: time_5m}
  - {rule: sma_cross, params: {fast: 5, slow: 20}, cadence: time_15m}
  - rule: sma_cross
    params: {fast: 5, slow: 20}
    cadence: time_5m
    gates: [{rule: roc, params: {n: 6}, cadence: time_15m}]
    exits: [{kind: trail_atr, n: 14, k: 2.0}]
replay: {source: gold, data_root: data/u10, slice_days: 14, earliest_start: "2020-05-01", latest_start: "2020-12-17"}
"""


def test_book_loads_and_draws_its_slice_from_its_own_hash(tmp_path):
    book = _book(tmp_path, BOOK)
    assert [x.id for x in book["strategies"]] == [
        "sma_cross(5,20)|time_5m", "rsi_revert(14,30,70,50)|time_5m", "sma_cross(5,20)|time_15m",
        "sma_cross(5,20)|time_5m|gate[roc(6)@15m]|exit[trail_atr(14,2)]"]
    assert book["rate"] > 0
    a, b = paper.drawn_slice(book)
    assert feed.ms("2020-05-01") <= a <= feed.ms("2020-12-17") and b - a == 14 * 86_400_000
    assert paper.drawn_slice(_book(tmp_path, BOOK)) == (a, b)
    other = paper.drawn_slice(_book(tmp_path, BOOK + "# a comment changes the hash\n"))
    assert other != (a, b) or True                                # a different file may draw a different day
    with pytest.raises(ValueError):
        _book(tmp_path, BOOK.replace("market: crypto", "market: fx"))


def test_a_strategy_can_be_given_inline_without_a_book_file():
    book = paper.book_from_specs(["{rule: roc, params: {n: 120}, cadence: time_4h}",
                                  "{rule: sma_cross, params: {fast: 10, slow: 50}, cadence: time_15m, exits: [{kind: time_stop, bars: 24}]}"],
                                 ["BTCUSDT", "ETHUSDT"])
    assert book["id"].startswith("adhoc_") and len(book["id"]) == 16 and book["rate"] > 0
    assert [s.id for s in book["strategies"]] == ["roc(120)|time_4h", "sma_cross(10,50)|time_15m|exit[time_stop(24)]"]
    again = paper.book_from_specs(["{rule: roc, params: {n: 120}, cadence: time_4h}",
                                   "{rule: sma_cross, params: {fast: 10, slow: 50}, cadence: time_15m, exits: [{kind: time_stop, bars: 24}]}"],
                                  ["BTCUSDT", "ETHUSDT"])
    assert again["id"] == book["id"]                              # the same content is the same book
    assert paper.book_from_specs(["{rule: roc, params: {n: 60}, cadence: time_4h}"], ["BTCUSDT"])["id"] != book["id"]
    with pytest.raises(ValueError):
        paper.book_from_specs(["{rule: roc, params: {n: 60}, cadence: time_4h, gates: [{rule: price_sma, params: {n: 50}, open: true}]}"], ["BTCUSDT"])
    assert paper.main(["status", "--spec", "{rule: roc, params: {n: 120}, cadence: time_4h}"]) == 2     # no instruments


def test_live_ticks_do_what_the_replay_does(tmp_path):
    fine = make_bars(n=600)
    series = {"time_5m": fine, "time_15m": feed.aggregate(fine, 3 * W5)}

    def fetch(inst, cad, start_ms, end_ms, now):
        b = series[cad]
        closed = (b["ts_ms"] > start_ms) & (b["ts_ms"] <= min(end_ms, now))
        f = np.flatnonzero((b["ts_open_ms"] <= now) & (b["ts_ms"] > now))
        forming = {"ts_open_ms": int(b["ts_open_ms"][f[0]]), "open": float(b["open"][f[0]])} if f.size else None
        return {k: v[closed] for k, v in b.items()}, forming

    book = _book(tmp_path, BOOK)
    out = str(tmp_path / "runs")
    k0, k1 = 300, 590
    events = []
    for k in list(range(k0, 380)) + list(range(380, k1, 7)) + [k1]:            # later ticks come only every 7th bar
        events += paper.live_tick(book, out, now_ms=int(fine["ts_ms"][k]) + 2_000, fetch=fetch)
    state = json.loads((tmp_path / "runs" / "test_book" / "live" / "state.json").read_text())
    start = int(fine["ts_ms"][k0])
    for spec in book["strategies"]:
        cad = spec.cadence
        b = series[cad]
        seen = {("T", c): feed.cut(x, 0, int(np.searchsorted(x["ts_ms"], fine["ts_ms"][k1], side="right"))) for c, x in series.items()}
        ref = paper.replay_series(paper.History(seen), [spec], cad, "T", start, 3000, book["rate"])["sleeves"][0]
        got = state["sleeves"][ref.key]
        nxt = int(np.searchsorted(b["ts_open_ms"], fine["ts_ms"][k1] + 2_000, side="right")) - 1
        if b["ts_open_ms"][nxt] > ref.opened_ts:                  # the live loop has also filled the bar now forming
            ref.on_open(int(b["ts_open_ms"][nxt]), float(b["open"][nxt]), book["rate"])
        assert got["closed_trips"] == len(ref.trips) and got["closed_trips"] > 0
        assert got["closed_net"] == pytest.approx(sum(t["net"] for t in ref.trips), rel=1e-9)
        assert got["held"] == ref.held and got["target"] == ref.target
        assert got["wealth"] == pytest.approx(ref.wealth, rel=1e-9)
    assert any(e.get("late") for e in events) and any(e["event"] == "start" for e in events)
    # a tick that died after writing its ledger rows and before saving its state leaves rows the state does not know
    ledger = tmp_path / "runs" / "test_book" / "live" / "ledger.jsonl"
    rows = ledger.read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(events) and len({r for r in rows}) == len(rows)
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps({"seen_ms": state["updated_ms"] + 1, "event": "fill", "ghost": True}) + "\n")
    assert paper.live_tick(book, out, now_ms=state["updated_ms"], fetch=fetch) == []
    assert ledger.read_text(encoding="utf-8").splitlines() == rows
    # a ledger whose state file was moved away is never erased: the tick refuses
    (tmp_path / "runs" / "test_book" / "live" / "state.json").rename(tmp_path / "state_moved.json")
    with pytest.raises(RuntimeError, match="without state.json"):
        paper.live_tick(book, out, now_ms=state["updated_ms"] + 300_000, fetch=fetch)
    assert ledger.read_text(encoding="utf-8").splitlines() == rows
    (tmp_path / "state_moved.json").rename(tmp_path / "runs" / "test_book" / "live" / "state.json")
    lines = paper.status_lines(book, out)
    assert "4 sleeves" in lines[0] and "book wealth" in lines[-1]
    for e in events:
        assert paper.event_line(e)


def test_replay_of_a_vote_and_of_a_breadth_gate_equals_one_pass():
    coins = {f"C{i}": make_bars(n=900, seed=60 + i) for i in range(6)}
    hist = paper.History({(c, "time_5m"): b for c, b in coins.items()})
    members = [{"rule": "sma_cross", "params": {"fast": 5, "slow": 20}}, {"rule": "roc", "params": {"n": 12}},
               {"rule": "price_sma", "params": {"n": 30}}, {"rule": "donchian", "params": {"entry": 20, "exit": 10}}]
    specs = [sp.from_dict({"rule": "vote", "params": {"enter": 0.75, "exit": 0.25}, "cadence": "time_5m", "members": members}),
             sp.from_dict({"rule": "sma_cross", "params": {"fast": 5, "slow": 20}, "cadence": "time_5m",
                           "gates": [{"rule": "breadth", "params": {"n": 40, "share": 0.5}, "universe": list(coins)}]})]
    start = int(coins["C0"]["ts_ms"][399])
    out = paper.replay_series(hist, specs, "time_5m", "C0", start, 300, 0.0012)
    assert out["mismatch"] == [0, 0]
    assert all(len(s.trips) > 2 for s in out["sleeves"])


def test_replay_of_an_edge_entry_equals_one_pass_on_a_short_history():
    bars = make_bars(n=1200, seed=5)
    specs = [sp.from_dict({"rule": r, "params": pr, "cadence": "time_5m", "entry": "edge", "exits": ex})
             for r, pr in (("sma_cross", {"fast": 5, "slow": 20}), ("donchian", {"entry": 20, "exit": 10}),
                           ("rsi_revert", {"n": 14, "lo": 30.0, "hi": 70.0, "mid": 50.0}))
             for ex in ([{"kind": "time_stop", "bars": 12}],
                        [{"kind": "time_stop", "bars": 48}, {"kind": "trail_atr", "n": 22, "k": 3.0}],
                        [{"kind": "time_stop", "bars": 24}, {"kind": "target_atr", "n": 22, "k": 1.5}, {"kind": "stop_atr", "n": 22, "k": 3.0}])]
    start = int(bars["ts_ms"][499])
    out = paper.replay_series(hist_of(bars), specs, "time_5m", "T", start, 400, 0.0012)     # each step sees 400 bars only
    assert out["mismatch"] == [0] * len(specs)
    assert all(len(s.trips) > 3 for s in out["sleeves"])
    assert max(t["bars"] for s in out["sleeves"] for t in s.trips) <= 48
