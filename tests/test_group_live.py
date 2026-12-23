"""Live paper trading of the frozen groups: ticked bar by bar, with missed ticks
replayed, it gives the month returns of ``groups.walk`` on the same live-style
decisions; its settings must match the frozen fingerprint; a state of another
book is refused; and its plan moves a simulated account to the paper positions."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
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
    b = {k: v for k, v in b.items() if k not in ("sha256", "members")} | {"coins": ["AAAUSDT", "BBBUSDT"], "id": "test-book"}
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
    assert live_like["clock"] == "WARN"                                         # orders are signed on the venue's clock
    far = {n: v for n, v, _ in group_live.preflight(book, DESIGN, 10_000.0, "testnet", group_live.make_executor(
        "dry", book, DESIGN, 10_000.0, "runs/groups"), FILTERS, prices, now, now - 61_000, "runs/groups")}
    assert far["clock"] == "FAIL"                                               # a minute off: something else is wrong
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


# --------------------------------------------------------------------------
# recovery: every way a pass can stop, and what the next pass does about it
# --------------------------------------------------------------------------

DATA["CCCUSDT"] = make_bars(520, 3)
FILTERS["CCCUSDT"] = orders.SymbolFilter("CCCUSDT", "CCC", "USDT", Decimal("0.0001"), Decimal("0.0001"), Decimal("5"), Decimal("0.01"))
QUIET = dict(send=lambda *a: None, say=lambda *a: None, retries=0)


def sub_book(book, coins, bid):
    b = {k: v for k, v in book.items() if k not in ("sha256", "members")} | {"coins": list(coins), "id": bid}
    return b | {"sha256": hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest(), "members": book["members"]}


def holdings(ex, coins):
    return {s: ex.balances().get(s[:-4], Decimal(0)) for s in coins}


def test_orders_a_stopped_pass_never_sent_go_out_at_the_next_pass(book, tmp_path, monkeypatch):
    """The process stops after the paper step and before its orders: the next pass, in the same bar, sends them."""
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    for i in range(300, 330):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
    real = orders.DryRun.execute

    def dies(self, o):
        raise KeyboardInterrupt("the machine lost power")

    monkeypatch.setattr(orders.DryRun, "execute", dies)
    i = next(k for k in range(330, 400) if _wants_orders(book, k, tmp_path))
    with pytest.raises(KeyboardInterrupt):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
    monkeypatch.setattr(orders.DryRun, "execute", real)
    ex2 = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")       # a new process
    rec = group_live.trade_once(book, DESIGN, 5_000.0, ex2, "runs/groups", at(i) + 60_000, fetch, market_at(i))
    assert rec["events"] == 0 and rec["orders"]                                        # no new bar, the owed orders go out
    state = orders.read_state(tmp_path / "runs/groups/test-book/live/state.json")
    for s, t in group_live.targets(book, state, 5_000.0, market_at(i)(book["coins"])[1]).items():
        assert float(ex2.balances().get(s[:-4], 0)) == pytest.approx(t.quantity, rel=3e-3, abs=2e-3)


def _wants_orders(book, i, root):
    """Does the paper book change a position at the open of bar i? (Read off a throwaway copy.)"""
    import shutil
    src = root / "runs/groups/test-book"
    tmp = root / "probe"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp / "runs/groups/test-book")
    ev = group_live.tick(book, str(tmp / "runs/groups"), at(i), fetch)
    return any(e["event"] == "order" for e in ev)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_crashes_end_where_a_clean_run_ends(book, tmp_path, monkeypatch, seed):
    """Crash a pass at random points (after the paper step, between an order's journal row and the account write,
    before the reconciliation), restart with a new executor a minute later: account and paper book end exactly as a
    run that never crashed."""
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    days = range(300, 360)

    def clean(root):
        monkeypatch.setattr(group_live, "repo_root", lambda: root)
        ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
        for i in days:
            group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
        return ex

    ref = clean(tmp_path / "clean")
    root = tmp_path / "crashy"
    monkeypatch.setattr(group_live, "repo_root", lambda: root)
    rng = np.random.default_rng(seed)
    crashes = 0
    real_save, real_plan, real_rec = orders.DryRun.save, group_live.plan, orders.reconcile
    for i in days:
        where = rng.choice(["none", "none", "after_tick", "mid_orders", "before_reconcile"])
        calls = {"n": 0}

        def save_dies(self):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("crash between the journal row and the account write")
            return real_save(self)

        def plan_dies(*a, **k):
            raise KeyboardInterrupt("crash after the paper step")

        def rec_dies(*a, **k):
            raise KeyboardInterrupt("crash before the reconciliation")

        if where == "mid_orders":
            monkeypatch.setattr(orders.DryRun, "save", save_dies)
        elif where == "after_tick":
            monkeypatch.setattr(group_live, "plan", plan_dies)
        elif where == "before_reconcile":
            monkeypatch.setattr(orders, "reconcile", rec_dies)
        ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
        try:
            group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
        except KeyboardInterrupt:
            crashes += 1
        monkeypatch.setattr(orders.DryRun, "save", real_save)
        monkeypatch.setattr(group_live, "plan", real_plan)
        monkeypatch.setattr(orders, "reconcile", real_rec)
        ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")      # the restart
        rec = group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i) + 60_000, fetch, market_at(i))
        assert not rec.get("differences")
    assert crashes >= 10
    assert ex.balances() == ref.balances()
    a = json.loads((root / "runs/groups/test-book/live/state.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "clean/runs/groups/test-book/live/state.json").read_text(encoding="utf-8"))
    assert a["pf"] == b["pf"] and a["months"] == b["months"] and a["last_ts"] == b["last_ts"]


def test_a_torn_journal_line_from_a_crash_does_not_stop_the_book(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    for i in range(300, 320):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
    with open(ex.journal.path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"client_order_id": "mls-B-half')                     # power lost mid-write: no order went out
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    for i in range(320, 330):
        assert not group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i)).get("differences")
    assert all(json.loads(ln) for ln in ex.journal.path.read_text(encoding="utf-8").splitlines()[-3:])


def test_one_pass_at_a_time_even_across_processes(tmp_path):
    """A second pass while one holds the design's lock does nothing (4); the lock goes with the process that held it,
    however it ended."""
    import subprocess
    import sys
    import time as _t
    out = str(tmp_path / "runs")
    code = ("import sys, time; from strategy import group_live as g\n"
            "with g.design_lock({'id': 't'}, sys.argv[1]):\n    print('held', flush=True); time.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, out], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        rc = group_live.design_pass(DESIGN, "dry", 5_000.0, out, **QUIET)
        assert rc == 4
    finally:                                                           # killed, not closed (the whole tree: a venv's
        if sys.platform == "win32":                                    # python.exe starts the interpreter as a child)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        proc.wait()
    for _ in range(50):                                                # the system lets go of a dead process's lock
        try:
            with group_live.design_lock({"id": "t"}, out):
                break
        except group_live.Busy:
            _t.sleep(0.1)
    else:
        raise AssertionError("the lock outlived the process that held it")


def test_a_coin_the_venue_pauses_is_held_and_the_rest_trade(book, tmp_path, monkeypatch):
    """BBB prints no bar from a day on: the book is not refused; BBB is held while the others trade; once it has
    printed no bar for STOP_WIDTHS bars the paper book sells it and so does the account (it still has a price)."""
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    cut = int(DATA["BBBUSDT"]["ts_ms"][330])

    def paused(inst, cad, lo, hi, now):
        if inst != "BBBUSDT":
            return fetch(inst, cad, lo, hi, now)
        bars, _ = fetch(inst, cad, lo, min(hi, cut), min(now, cut))
        return bars, None

    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    notes = []
    for i in range(300, 345):
        rec = group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), paused, market_at(i))
        notes += rec.get("notes", [])
    assert any("BBBUSDT" in n and "held as they are" in n for n in notes)
    state = orders.read_state(tmp_path / "runs/groups/test-book/live/state.json")
    assert state["pf"]["alive"] == [True, False]
    assert float(ex.balances().get("BBB", 0)) * float(DATA["BBBUSDT"]["close"][330]) < 1.0      # sold; dust under a lot step left


def test_a_coin_gone_from_the_venue_is_held_not_a_refusal(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    ex = group_live.make_executor("dry", book, DESIGN, 5_000.0, "runs/groups")
    for i in range(300, 330):
        group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(i), fetch, market_at(i))
    before = ex.balances().get("BBB", Decimal(0))
    gone = lambda coins: ({s: f for s, f in FILTERS.items() if s != "BBBUSDT"}, {s: float(DATA[s]["open"][331]) for s in coins if s != "BBBUSDT"})
    rec = group_live.trade_once(book, DESIGN, 5_000.0, ex, "runs/groups", at(331), fetch, gone)
    assert any("no price for BBBUSDT" in n for n in rec["notes"]) and ex.balances().get("BBB", Decimal(0)) == before
    v = {n: x for n, x, _ in group_live.preflight(book, DESIGN, 5_000.0, "dry", ex, *gone(book["coins"]), at(331), at(331), "runs/groups")}
    assert v["venue rules"] == "WARN" and v["prices"] == "WARN" and "FAIL" not in v.values()


def test_the_capital_is_fixed_at_the_first_pass(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    assert group_live.book_capital(book, 5_000.0, "runs/groups") == (5_000.0, "")
    group_live.fix_capital(book, 5_000.0, "runs/groups")
    cap, note = group_live.book_capital(book, 8_000.0, "runs/groups")
    assert cap == 5_000.0 and "ignored" in note
    assert group_live.book_capital(book, 8_000.0, "runs/groups", resize=True) == (8_000.0, "")


def test_design_pass_records_a_heartbeat_and_alerts_once(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(group_live, "design_book", lambda design, year, fz=None, out=None: book)
    sent = []
    kw = dict(fz={"coins": {"lists": {}}}, send=lambda t, x: sent.append(x), say=lambda *a: None, retries=0)
    for i in range(300, 305):
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", year=2020, now_ms=at(i), fetch=fetch,
                                      market=market_at(i), venue_ms=at(i), **kw) == 0
    d = tmp_path / "runs/groups/designs/t"
    hb = json.loads((d / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "ok" and hb["book"] == "test-book"
    assert group_live.health(DESIGN, "runs/groups", now_ms=hb["ms"] + 1000, cadence="time_1d") == []
    assert "no pass for" in group_live.health(DESIGN, "runs/groups", now_ms=hb["ms"] + 2 * DAY, cadence="time_1d")[0]
    acct = json.loads((d / "dry_account.json").read_text(encoding="utf-8"))
    acct["balances"]["AAA"] = str(Decimal(acct["balances"].get("AAA", "0")) + 7)       # a coin no order bought
    (d / "dry_account.json").write_text(json.dumps(acct), encoding="utf-8")
    for i in (305, 306):
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", year=2020, now_ms=at(i), fetch=fetch,
                                      market=market_at(i), venue_ms=at(i), **kw) == 3
    hb = json.loads((d / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "refused" and "reconcile" in hb["detail"]
    assert len(sent) == 1 and "refused" in sent[0]                     # said once, not at every pass
    assert any("refused" in p for p in group_live.health(DESIGN, "runs/groups", now_ms=hb["ms"], cadence="time_1d"))
    assert group_live.alert(DESIGN, "runs/groups", "trading refused: x", now_ms=hb["ms"] + 7 * 3_600_000, send=lambda t, x: sent.append(x))
    assert len(sent) == 2                                              # and again after ALERT_REPEAT_S


def test_a_failed_pass_is_tried_again_and_recorded(book, tmp_path, monkeypatch):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(group_live, "design_book", lambda design, year, fz=None, out=None: book)
    tries = {"n": 0}

    def flaky(coins):
        tries["n"] += 1
        if tries["n"] <= 2:
            raise OSError("no network")
        return market_at(300)(coins)

    naps = []
    rc = group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", year=2020, now_ms=at(300), fetch=fetch, market=flaky,
                                venue_ms=at(300), fz={"coins": {"lists": {}}}, retries=2, nap=naps.append,
                                send=lambda *a: None, say=lambda *a: None)
    assert rc == 0 and naps == [60.0, 60.0]
    tries["n"] = -10
    rc = group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", year=2020, now_ms=at(301), fetch=fetch, market=flaky,
                                venue_ms=at(301), fz={"coins": {"lists": {}}}, retries=1, nap=naps.append,
                                send=lambda *a: None, say=lambda *a: None)
    assert rc == 1
    hb = json.loads((tmp_path / "runs/groups/designs/t/heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "failed" and "no network" in hb["detail"]


# --------------------------------------------------------------------------
# the year's end on one account
# --------------------------------------------------------------------------

Y2021 = 1_609_459_200_000


def _years(book):
    old = sub_book(book, ["AAAUSDT", "BBBUSDT"], "t-2020")
    new = sub_book(book, ["BBBUSDT", "CCCUSDT"], "t-2021")

    def by_year(design, year, fz=None, out=None):
        if year not in (2020, 2021):
            raise FileNotFoundError(f"no coin list for {year}")       # as coin_list says for a year that never ran
        return {2020: old, 2021: new}[year]

    return by_year


def _year_end(book, tmp_path, monkeypatch, crash_in_sale: bool):
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(group_live, "design_book", _years(book))
    fz = {"coins": {"lists": {2020: [], 2021: []}}}
    t0 = int(np.searchsorted(DATA["AAAUSDT"]["ts_open_ms"], Y2021)) - 40
    kw = dict(fetch=fetch, fz=fz, send=lambda *a: None, say=lambda *a: None, retries=0)
    for i in range(t0, t0 + 40):                                       # the last 40 days of 2020
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", now_ms=at(i), market=market_at(i), venue_ms=at(i), **kw) == 0
    i = t0 + 40                                                        # 1 January, 01:00
    if crash_in_sale:
        real, calls = orders.DryRun.save, {"n": 0}

        def dies(self):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("crash in the middle of the year-end sale")
            return real(self)

        monkeypatch.setattr(orders.DryRun, "save", dies)
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", now_ms=at(i), market=market_at(i), venue_ms=at(i), **kw) == 1
        monkeypatch.setattr(orders.DryRun, "save", real)
        assert not (tmp_path / "runs/groups/t-2020/live/closed.json").exists()
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", now_ms=at(i) + 60_000, market=market_at(i),
                                      venue_ms=at(i) + 60_000, **kw) == 0
    else:
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", now_ms=at(i), market=market_at(i), venue_ms=at(i), **kw) == 0
    for k in range(i + 1, i + 20):
        assert group_live.design_pass(DESIGN, "dry", 5_000.0, "runs/groups", now_ms=at(k), market=market_at(k), venue_ms=at(k), **kw) == 0
    return tmp_path


@pytest.mark.parametrize("crash", [False, True])
def test_the_year_end_sells_the_old_book_and_starts_the_new_on_one_account(book, tmp_path, monkeypatch, crash):
    root = _year_end(book, tmp_path, monkeypatch, crash)
    closed = json.loads((root / "runs/groups/t-2020/live/closed.json").read_text(encoding="utf-8"))
    assert closed["next_book"] == "t-2021" and closed["new_capital"] <= min(5_000.0, closed["free_usdt"])
    assert all(v * 1000 < 5 for v in closed["dust"].values())          # only dust under the venue minimum is left
    run = json.loads((root / "runs/groups/t-2021/live/run.json").read_text(encoding="utf-8"))
    assert run["capital"] == closed["new_capital"] and run["rolled_from"] == "t-2020"
    acct = json.loads((root / "runs/groups/designs/t/dry_account.json").read_text(encoding="utf-8"))
    assert float(acct["balances"].get("AAA", 0)) * float(DATA["AAAUSDT"]["close"][-1]) < 5     # the old coin is gone
    j = orders.Journal(root / "runs/groups/t-2021/live/orders_journal_dry.jsonl")
    bought = {r["base"] for r in j.rows() if r.get("status") == "filled" and r["side"] == "BUY"}
    assert bought                                                      # the new book trades
    hb = json.loads((root / "runs/groups/designs/t/heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "ok" and hb["book"] == "t-2021"


def test_a_crash_in_the_year_end_sale_ends_like_no_crash(book, tmp_path, monkeypatch):
    a = _year_end(book, tmp_path / "a", monkeypatch, False)
    b = _year_end(book, tmp_path / "b", monkeypatch, True)
    acct = lambda r: json.loads((r / "runs/groups/designs/t/dry_account.json").read_text(encoding="utf-8"))["balances"]
    assert acct(a) == acct(b)


# --------------------------------------------------------------------------
# the scheduler's definition
# --------------------------------------------------------------------------

def test_the_scheduled_tasks_run_each_bar_never_twice_and_catch_up():
    import xml.etree.ElementTree as ET
    design = group_live.load_design("config/design_d1.yaml")
    tasks = group_live.schedule_tasks(design, "dry", 10_000.0, "runs/prod", python=r"C:\py\pythonw.exe", user="PC\\me")
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    (pname, pxml), (hname, hxml) = tasks
    assert pname == "mlsys\\d1 dry pass" and hname == "mlsys\\d1 dry health"
    p = ET.fromstring(pxml.split("\n", 1)[1])
    assert p.find(".//t:Repetition/t:Interval", ns).text == "PT8H"
    assert p.find(".//t:TimeTrigger/t:StartBoundary", ns).text.endswith("T00:00:30Z")
    assert p.find(".//t:LogonTrigger/t:UserId", ns).text == "PC\\me"           # any user's logon needs an administrator
    assert p.find(".//t:Principal/t:UserId", ns).text == "PC\\me"
    s = {e.tag.split("}")[1]: e.text for e in p.find("t:Settings", ns)}
    assert s["MultipleInstancesPolicy"] == "IgnoreNew" and s["StartWhenAvailable"] == "true" and s["WakeToRun"] == "true"
    assert s["DisallowStartIfOnBatteries"] == "false"
    args = p.find(".//t:Arguments", ns).text
    assert "trade" in args and "--executor dry" in args and "--capital 10000" in args and "--log" in args and "--year" not in args
    h = ET.fromstring(hxml.split("\n", 1)[1])
    assert h.find(".//t:Repetition/t:Interval", ns).text == "PT1H" and "health" in h.find(".//t:Arguments", ns).text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Task Scheduler")
def test_windows_accepts_the_scheduled_tasks_without_an_administrator(tmp_path):
    """Register both definitions, as this (non-elevated) user, under throwaway names, then delete them: a definition
    Windows refuses only shows up at registration."""
    import uuid
    design = group_live.load_design("config/design_d1.yaml")
    tag = uuid.uuid4().hex[:8]
    made = []
    try:
        for i, (name, xml) in enumerate(group_live.schedule_tasks(design, "dry", 10_000.0, "runs/prod")):
            f = tmp_path / f"t{i}.xml"
            f.write_text(xml.replace("<Enabled>true</Enabled>\n    <Hidden>", "<Enabled>false</Enabled>\n    <Hidden>"),
                         encoding="utf-16")                         # registered disabled: it must never fire
            tn = f"mlsys\\pytest {tag} {i}"
            r = subprocess.run(["schtasks", "/create", "/tn", tn, "/xml", str(f), "/f"], capture_output=True, text=True)
            assert r.returncode == 0, (name, r.stdout, r.stderr)
            made.append(tn)
            q = subprocess.run(["schtasks", "/query", "/tn", tn, "/fo", "list"], capture_output=True, text=True)
            assert "Disabled" in q.stdout
    finally:
        for tn in made:
            subprocess.run(["schtasks", "/delete", "/tn", tn, "/f"], capture_output=True, text=True)


def test_a_sold_out_coin_left_at_minus_1e_17_does_not_stop_the_book(book, tmp_path, monkeypatch):
    """Float rounding leaves a fully sold paper position a hair under zero; the plan must read it as zero, not as a
    short (which the order layer refuses, stopping the book)."""
    monkeypatch.setattr(group_live, "repo_root", lambda: tmp_path)
    run_ticks(book, "runs/groups", range(300, 310))
    d = tmp_path / "runs/groups/test-book/live"
    state = orders.read_state(d / "state.json")
    state["pf"]["units"][1] = -1e-17
    prices = market_at(309)(book["coins"])[1]
    t = group_live.targets(book, state, 5_000.0, prices)
    assert t["BBBUSDT"].quantity == 0.0
    j = orders.Journal(d / "j.jsonl")
    acct = orders.DryRun(d / "a.json", j, 0.001, funding={"USDT": 5_000})
    group_live.plan(book, state, 5_000.0, acct, FILTERS, prices, at(309), orders.Guards(10_000.0, DAY / 1000 + 120, d / "k"), j, 0.001)
