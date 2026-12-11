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
