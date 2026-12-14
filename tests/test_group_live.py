"""Live paper trading of the frozen groups: ticked bar by bar, with missed ticks
replayed, it gives the month returns of ``groups.walk`` on the same live-style
decisions; its settings must match the frozen fingerprint; a state of another
book is refused; and its plan moves a simulated account to the paper positions."""

from __future__ import annotations

import copy
import hashlib
import json
from decimal import Decimal

import numpy as np
import pytest

from strategy import feed, group_live, groups, orders

DAY = 86_400_000
T0 = 1_577_836_800_000                      # 2020-01-01
GID = "1d-trend_osc-mid"                    # 14 settings: quick


def make_bars(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    open_ = np.r_[100.0, close[:-1]] * (1.0 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.01, n)))
    vol = rng.uniform(1, 10, n)
    buy = vol * rng.uniform(0.3, 0.7, n)
    ts_open = T0 + DAY * np.arange(n, dtype=np.int64)
    return {"ts_open_ms": ts_open, "ts_ms": ts_open + DAY, "open": open_, "high": high, "low": low, "close": close,
            "volume": vol, "buy_volume": buy, "sell_volume": vol - buy}


DATA = {"AAAUSDT": make_bars(520, 1), "BBBUSDT": make_bars(520, 2)}


def fetch(inst, cad, lo, hi, now):
    b = DATA[inst]
    keep = (b["ts_ms"] > lo) & (b["ts_ms"] <= min(hi, now))
    k = np.flatnonzero((b["ts_open_ms"] <= now) & (b["ts_ms"] > now))
    forming = {"ts_open_ms": int(b["ts_open_ms"][k[0]]), "open": float(b["open"][k[0]])} if k.size else None
    return {c: v[keep] for c, v in b.items()}, forming


@pytest.fixture(scope="module")
def book():
    b = group_live.make_book(GID, 25, 2021, 10_000.0)
    b = {k: v for k, v in b.items() if k not in ("sha256", "members")} | {"coins": list(DATA), "id": "test-book"}
    sha = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
    return b | {"sha256": sha, "members": group_live.group_members(GID, group_live.frozen())[1]}


def run_ticks(book, out, days):
    for i in days:
        group_live.tick(book, out, int(DATA["AAAUSDT"]["ts_open_ms"][i]) + 3_600_000, fetch)


def walk_months(book, first, last):
    """groups.walk on the same decisions: each read on the last history_bars bars."""
    keep = groups.history_bars(book["cadence"])
    coins = []
    for sym in book["coins"]:
        b = DATA[sym]
        idx, sh = groups.stepped(book["members"], b, first, last, keep)
        share = np.zeros(b["ts_ms"].size)
        share[idx] = sh
        coins.append({"ts": b["ts_ms"], "open": b["open"], "close": b["close"], "share": share})
    ts = DATA["AAAUSDT"]["ts_ms"]
    starts = sorted({group_live.next_month(int(t)) for t in ts[first:last + 1]})
    bounds = [int(ts[first])] + [m for m in starts if m <= ts[last]]
    return groups.walk(coins, bounds, book["rate"], book["capital"], book["min_notional"], True)["portfolio"]


@pytest.mark.parametrize("gap", [False, True])
def test_live_ticks_give_the_month_returns_of_the_walk(book, tmp_path, monkeypatch, gap):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    days = [d for d in range(300, 481) if not (gap and 350 <= d < 362)]
    run_ticks(book, "runs/groups", days)
    state = json.loads((tmp_path / "runs/groups/test-book/live/state.json").read_text(encoding="utf-8"))
    live = np.array([m["return"] for m in state["months"]])
    ref = walk_months(book, 299, 479)
    assert live.size == ref.size >= 5
    assert np.max(np.abs(live - ref)) < 1e-12
    assert sum(1 for _ in open(tmp_path / "runs/groups/test-book/live/ledger.jsonl")) > live.size


def test_settings_must_match_the_frozen_fingerprint():
    fz = copy.deepcopy(group_live.frozen())
    g = next(x for x in fz["groups"] if x["id"] == GID)
    g["settings_sha"] = "0" * 16
    with pytest.raises(RuntimeError, match="differ from the frozen"):
        group_live.group_members(GID, fz)
    with pytest.raises(KeyError):
        group_live.group_members("1d-nothing-long", fz)


def test_a_state_of_another_book_is_refused(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    run_ticks(book, "runs/groups", [300])
    other = dict(book, sha256="x" * 64)
    with pytest.raises(RuntimeError, match="another book"):
        run_ticks(other, "runs/groups", [301])


def test_plan_moves_a_dry_account_to_the_paper_positions(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    run_ticks(book, "runs/groups", range(300, 340))
    d = tmp_path / "runs/groups/test-book/live"
    state = orders.read_state(d / "state.json")
    i = 339
    prices = {s: float(DATA[s]["open"][i]) for s in book["coins"]}
    filters = {s: orders.SymbolFilter(s, s[:-4], "USDT", Decimal("0.0001"), Decimal("0.0001"), Decimal("5"), Decimal("0.01"))
               for s in book["coins"]}
    now = int(DATA["AAAUSDT"]["ts_open_ms"][i]) + 3_600_000
    journal = orders.Journal(d / orders.JOURNAL_NAME)
    acct = orders.DryRun(d / orders.DRY_ACCOUNT_NAME, journal, 0.001, funding={"USDT": 10_000})
    guards = orders.Guards(10_000.0, DAY / 1000 + 120, d / orders.KILL_NAME)
    p = group_live.plan(book, state, 10_000.0, acct, filters, prices, now, guards, journal, 0.001)
    want = group_live.targets(book, state, 10_000.0, prices)
    assert {o.symbol for o in p.orders} == {s for s, t in want.items() if t.quantity * prices[s] >= 5}
    acct.execute(p.orders)
    for s, t in want.items():
        held = float(acct.balances().get(s[:-4], 0))
        assert held == pytest.approx(t.quantity, rel=2e-3, abs=2e-4)
    assert group_live.plan(book, state, 10_000.0, acct, filters, prices, now, guards, journal, 0.001).orders == []
    with pytest.raises(orders.Refused, match="stale"):
        group_live.plan(book, state, 10_000.0, acct, filters, prices, now + 3 * DAY, guards, journal, 0.001)
    with pytest.raises(orders.Refused, match="over the book's limit"):
        group_live.plan(book, state, 20_000.0, acct, filters, prices, now, guards, journal, 0.001)


def test_a_tick_with_no_new_bar_does_nothing(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    calls = []

    def counting(*a):
        calls.append(a)
        return fetch(*a)

    t = int(DATA["AAAUSDT"]["ts_open_ms"][300])
    group_live.tick(book, "runs/groups", t + 3_600_000, counting)
    n = len(calls)
    assert group_live.tick(book, "runs/groups", t + 7_200_000, counting) == [] and len(calls) == n
    assert group_live.tick(book, "runs/groups", t + DAY + 3_600_000, counting) and len(calls) > n


# --------------------------------------------------------------------------
# a design traded through an executor
# --------------------------------------------------------------------------

DESIGN = {"id": "t", "group": GID, "top": 2, "paper_capital_usdt": 10_000.0, "live": {"allowed": False},
          "capital": {"limit_usdt": 10_000, "min_usdt": 2_500, "recommended_usdt": 10_000}}
FILTERS = {s: orders.SymbolFilter(s, s[:-4], "USDT", Decimal("0.0001"), Decimal("0.0001"), Decimal("5"), Decimal("0.01")) for s in DATA}


def market_at(i):
    return lambda coins: (FILTERS, {s: float(DATA[s]["open"][i]) for s in coins})


def at(i):
    return int(DATA["AAAUSDT"]["ts_open_ms"][i]) + 3_600_000


def test_trading_keeps_a_dry_account_on_the_paper_positions(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    traded = 0
    for i in range(300, 360):
        rec = group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
        traded += len(rec["orders"])
        assert not rec.get("differences")
        state = json.loads((tmp_path / "runs/groups/test-book/live/state.json").read_text(encoding="utf-8"))
        want = group_live.targets(book, state, 5_000.0, market_at(i)(book["coins"])[1])
        for s, t in want.items():                                      # half the paper book: within a lot step and the fee
            assert float(ex.balances().get(s[:-4], 0)) == pytest.approx(t.quantity, rel=3e-3, abs=2e-3)
    assert traded > 10
    assert group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(359) + 60_000, fetch, market_at(359)) == {"events": 0, "orders": []}
    (tmp_path / "runs/groups/test-book/live" / orders.KILL_NAME).write_text("stop", encoding="utf-8")
    rec = group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(360), fetch, market_at(360))
    assert rec["mode"] == "kill" and all(o["side"] == "SELL" for o in rec["orders"])
    assert all(float(ex.balances().get(s[:-4], 0)) < 0.001 for s in book["coins"])


def test_trading_stops_when_the_account_and_the_journal_disagree(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    for i in range(300, 305):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
    held = next(s for s in book["coins"] if ex.balances().get(s[:-4], 0) > 0)
    ex._balances[held[:-4]] += Decimal("5")                             # a coin appears that no order bought
    with pytest.raises(orders.Refused, match="disagree"):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(305), fetch, market_at(305))


def test_preflight_names_every_failure(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    prices = market_at(300)(book["coins"])[1]
    now = at(300)

    def verdicts(capital, ex, venue_ms=now):
        return {n: v for n, v, _ in group_live.preflight(book, DESIGN, capital, "dry", ex, FILTERS, prices, now, venue_ms, "runs/groups")}

    ok = verdicts(10_000.0, group_live.make_executor("dry", book, DESIGN, 10_000.0, "runs/groups"))
    assert "FAIL" not in ok.values() and ok["coin list"] == "WARN"                # the book's list is 2021, the clock 2020
    rows = {n: (v, t) for n, v, t in group_live.preflight(book, DESIGN, 10_000.0, "dry", group_live.make_executor(
        "dry", book, DESIGN, 10_000.0, "runs/groups"), FILTERS, prices, now, now - 6_000, "runs/groups")}
    assert rows["kill switch"][0] == "PASS" and rows["kill switch"][1].startswith("off")   # a PASS says why it passed
    assert rows["capital size"] == ("PASS", "at or above the recommended 10,000")
    assert rows["clock"][0] == "WARN" and "6000 ms ahead" in rows["clock"][1]
    live_like = {n: v for n, v, _ in group_live.preflight(book, DESIGN, 10_000.0, "testnet", group_live.make_executor(
        "dry", book, DESIGN, 10_000.0, "runs/groups"), FILTERS, prices, now, now - 6_000, "runs/groups")}
    assert live_like["clock"] == "FAIL"                                         # signed requests need the clock in step
    (tmp_path / "runs/groups/test-book/live").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs/groups/test-book/live" / orders.KILL_NAME).write_text("stop", encoding="utf-8")
    assert verdicts(10_000.0, group_live.make_executor("dry", book, DESIGN, 10_000.0, "runs/groups"))["kill switch"] == "WARN"
    (tmp_path / "runs/groups/test-book/live" / orders.KILL_NAME).unlink()
    v = verdicts(20_000.0, group_live.make_executor("dry", book, DESIGN, 20_000.0, "runs/groups"))
    assert v["capital limit"] == "FAIL"
    v = verdicts(1_000.0, group_live.make_executor("dry", book, DESIGN, 1_000.0, "runs/groups"))
    assert v["capital minimum"] == "FAIL"
    v = verdicts(5_000.0, group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups"))
    assert v["capital size"] == "WARN" and v["cash"] == "PASS"
    v = verdicts(10_000.0, orders.Refused("no keys"))
    assert v["executor"] == "FAIL"
    ex = group_live.make_executor("dry", book, DESIGN, 10_000.0, "runs/groups")
    ex._balances["AAA"] = Decimal("3")
    assert verdicts(10_000.0, ex)["reconcile"] == "FAIL"
    with pytest.raises(orders.Refused, match="allow"):
        group_live.make_executor("live", book, DESIGN, 10_000.0, "runs/groups")


def test_the_loop_wakes_on_time_after_the_machine_sleeps():
    """A sleep of the machine moves the wall clock without the process seeing it pass; the wait must notice at once."""
    clock = {"t": 0}
    naps, asks = [], []

    def nap(s):
        naps.append(s)
        clock["t"] += int(s * 1000)
        if len(naps) == 2:
            clock["t"] += 5 * 3_600_000                     # the laptop slept five hours during this step

    target = 5 * 3_600_000 + 90_000                          # due 30 s after the machine wakes
    group_live.wait_until(target, now=lambda: clock["t"], nap=nap, awake=lambda: asks.append(1))
    assert naps == [30.0, 30.0, 30.0] and len(asks) == 3      # one long sleep would have run 5 h past the target
    assert clock["t"] == target
    clock["t"] = 10**9
    group_live.wait_until(10**9 - 1, now=lambda: clock["t"], nap=nap, awake=None)   # already past: no wait
    assert len(naps) == 3


def test_the_next_pass_follows_the_venue_clock_or_the_local_one(monkeypatch):
    w = 8 * 3_600_000
    monkeypatch.setattr(group_live.feed, "binance_now_ms", lambda: 3 * w + 1_000)    # venue 1 s past a boundary
    assert group_live.next_pass_ms(w, now=lambda: 3 * w - 5_000) == 3 * w - 5_000 + (w - 1_000) + 5_000

    def down():
        raise OSError("no network")

    monkeypatch.setattr(group_live.feed, "binance_now_ms", down)
    assert group_live.next_pass_ms(w, now=lambda: 3 * w + 2_000) == 4 * w + 5_000
