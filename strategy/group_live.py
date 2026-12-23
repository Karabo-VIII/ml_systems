"""Live paper trading of the frozen trend rule groups.

    python -m strategy.group_live list                                    # the frozen groups
    python -m strategy.group_live rank --year 2026                        # that year's coin list, by the frozen rule
    python -m strategy.group_live live --group 8h-trend_ma-long --top 25 --year 2026 --capital 10000 [--loop]
    python -m strategy.group_live status --group 8h-trend_ma-long --top 25 --year 2026
    python -m strategy.group_live plan --group 8h-trend_ma-long --top 25 --year 2026 --capital 10000 [--executor dry]

    # a design (config/design_d1.yaml): checks, then trading through an executor
    python -m strategy.group_live preflight --design config/design_d1.yaml --capital 10000 --executor dry
    python -m strategy.group_live trade --design config/design_d1.yaml --capital 10000 --executor dry|testnet|live [--loop]
    python -m strategy.group_live design-status --design config/design_d1.yaml

The groups, their settings and the account are those of
``config/strategy_groups_frozen.yaml``: a group's settings are rebuilt by
``strategy.groups`` and must match the frozen fingerprint, or nothing runs.

A *book* is one group on the first 25 or 50 coins of a year's list, with a
paper capital. Every tick does what ``strategy.groups.walk`` does in a
backtest, on the bars that have closed since the last tick:

    at a month start        the coins still trading are set back to equal
                            capital (charged: each is resized at its next open)
    at the open of a bar    the coin's position moves to the share decided at
                            the close before it, if that share changed
    at the close of a bar   the share is read from the last ``history_bars``
                            closed bars (strategy.groups.reading)

The first tick reads the share at the last closed bar and fills it at the
open of the bar now forming. Bars missed while the loop was not running are
replayed in order, each read on the ``history_bars`` bars up to it (after
an outage of more than ``REPLAY_BARS`` bars the earliest replayed reads have
less history than that). The closed bars of a coin and bar size are kept once
for all books, under ``runs/groups/_shared/bars/``. A coin
with no bar for three bar widths is sold at its last close.

``live --loop`` asks Windows not to sleep while it runs: a sleeping machine
misses bars, which the next tick replays and flags late.

``trade`` runs a design (``config/design_d1.yaml``): ``preflight`` checks,
then at each step the paper tick, the orders that move the chosen account
(dry, test network, or live through ``strategy.venue_live``, which needs the
design's ``live.allowed``, an arming variable and keys) to the paper
positions scaled to ``--capital``, and a reconciliation of the account
against the order journal; any disagreement stops trading.

``live``, ``status`` and ``plan`` send nothing. ``plan`` turns the paper positions into the
market orders a real account of the given capital would need, through the
venue rules, guards and journal of ``strategy.orders``; ``--executor dry``
fills them into a simulated account. Files, under ``runs/`` and never tracked:

    runs/groups/<book>/live/state.json        the paper account, replaced atomically
    runs/groups/<book>/live/ledger.jsonl      orders, month marks and stops, appended
    runs/groups/_shared/bars/                 closed bars kept between ticks, shared by the books
    runs/groups/<book>/live/orders_*          the plan's journal, dry account and kill switch
    runs/groups/lists/<year>.json             the year's coin list from ``rank``
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from pipeline.paths import repo_root
from strategy import feed, groups, orders, paper

FROZEN = "config/strategy_groups_frozen.yaml"
OUT = "runs/groups"
STOP_WIDTHS = 3
REPLAY_BARS = 96           # closed bars kept beyond a decision's history, for replaying missed ticks
EXCLUDED_BASES = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "USDSB", "DAI", "SUSD", "UST", "USTC", "FDUSD", "EUR", "GBP",
                  "AUD", "BKRW", "IDRT", "BIDR", "PAXG", "AEUR", "EURI", "USD1", "XUSD", "BFUSD", "USDE"}


# --------------------------------------------------------------------------
# the frozen groups and the book
# --------------------------------------------------------------------------

def frozen(path: str = FROZEN) -> dict:
    return yaml.safe_load((repo_root() / path).read_text(encoding="utf-8"))


def fingerprint(mem: list[dict]) -> str:
    labels = sorted(f"{m['rule']}({json.dumps(m['params'], sort_keys=True)})" for m in mem)
    return hashlib.sha256("\n".join(labels).encode()).hexdigest()[:16]


def group_members(gid: str, fz: dict) -> tuple[dict, list[dict]]:
    """The frozen group and its settings, rebuilt and checked against the fingerprint."""
    by = {g["id"]: g for g in fz["groups"]}
    if gid not in by:
        raise KeyError(f"{gid} is not a frozen group; `python -m strategy.group_live list` shows them")
    g = by[gid]
    mem = groups.members(groups.group_settings(g["cadence"]), g["family"], g["lookback"])
    if fingerprint(mem) != g["settings_sha"] or len(mem) != g["settings"]:
        raise RuntimeError(f"{gid}: the settings rebuilt now differ from the frozen ones; nothing runs")
    return g, mem


def coin_list(year: int, fz: dict, out: str = OUT) -> list[str]:
    """A year's list: the frozen one for 2020-2023, else the one ``rank`` wrote."""
    lists = fz["coins"]["lists"]
    if year in lists:
        return list(lists[year])
    path = repo_root() / out / "lists" / f"{year}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no coin list for {year}: run `python -m strategy.group_live rank --year {year}` first")
    return list(json.loads(path.read_text(encoding="utf-8"))["coins"])


def make_book(gid: str, top: int, year: int, capital: float, fz: dict | None = None, out: str = OUT) -> dict:
    fz = fz or frozen()
    g, mem = group_members(gid, fz)
    if top not in (25, 50):
        raise ValueError("top is 25 or 50")
    coins = coin_list(year, fz, out)[:top]
    acc = fz["account"]
    book = {"id": f"{gid}-top{top}-{year}", "group": gid, "cadence": g["cadence"], "family": g["family"], "lookback": g["lookback"],
            "settings_sha": g["settings_sha"], "top": top, "year": year, "coins": coins, "capital": float(capital),
            "rate": float(acc["rate"]), "min_notional": float(acc["min_notional_usdt"])}
    book["sha256"] = hashlib.sha256(json.dumps(book, sort_keys=True).encode()).hexdigest()
    book["members"] = mem
    return book


# --------------------------------------------------------------------------
# the account state
# --------------------------------------------------------------------------

_ARRAYS = ("cash", "units", "price", "share", "traded", "force", "alive", "orders", "cost", "blocked", "turnover")


def _dump(pf: groups.Portfolio) -> dict:
    out = {}
    for k in _ARRAYS:
        v = getattr(pf, k)
        out[k] = [None if (isinstance(x, float) and math.isnan(x)) else x for x in v.tolist()]
    return out


def _load(doc: dict, book: dict) -> groups.Portfolio:
    pf = groups.Portfolio(len(book["coins"]), book["capital"], book["rate"], book["min_notional"], True)
    for k in _ARRAYS:
        cur = getattr(pf, k)
        setattr(pf, k, np.array([np.nan if x is None else x for x in doc[k]], dtype=cur.dtype))
    return pf


def month_start(ts_ms: int) -> int:
    d = time.gmtime(ts_ms / 1000)
    return feed.ms(f"{d.tm_year}-{d.tm_mon:02d}-01")


def next_month(ts_ms: int) -> int:
    d = time.gmtime(ts_ms / 1000)
    y, m = (d.tm_year + 1, 1) if d.tm_mon == 12 else (d.tm_year, d.tm_mon + 1)
    return feed.ms(f"{y}-{m:02d}-01")


def live_dir(book: dict, out: str = OUT) -> Path:
    return repo_root() / out / book["id"] / "live"


def _cut_last(bars: feed.Bars, t: int, keep: int) -> feed.Bars:
    return feed.cut(bars, max(0, t + 1 - keep), t + 1)


def due(saved: dict, width: int, now: int) -> bool:
    """Is there anything to do: a bar closed since the last tick on a coin still trading, or a coin to stop?"""
    return any(alive and t is not None and now >= t + width for alive, t in zip(saved["pf"]["alive"], saved["last_ts"]))


def tick(book: dict, out: str = OUT, now_ms: int | None = None, fetch=feed.binance) -> list[dict]:
    """Take in every bar closed since the last tick, as ``groups.walk`` would; returns the events."""
    d = live_dir(book, out)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "state.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if saved is not None and saved["book_sha256"] != book["sha256"]:
        raise RuntimeError(f"{path} belongs to another book; move the live folder away to start again")
    now = feed.binance_now_ms() if now_ms is None else int(now_ms)
    cad, width, keep = book["cadence"], feed.WIDTH_MS[book["cadence"]], groups.history_bars(book["cadence"])
    mem, coins, n = book["members"], book["coins"], len(book["coins"])
    events: list[dict] = []
    if saved is not None and not due(saved, width, now):
        return events

    last_ts = saved["last_ts"] if saved else [None] * n
    series = {}
    for j, sym in enumerate(coins):
        if saved is not None and not saved["pf"]["alive"][j]:
            continue
        series[j] = paper.live_bars(repo_root() / out / "_shared", sym, cad, keep + REPLAY_BARS, now, fetch)

    if saved is None:                                           # first tick: decide at the last close, fill at the forming open
        pf = groups.Portfolio(n, book["capital"], book["rate"], book["min_notional"], True)
        share, price = np.zeros(n), np.full(n, np.nan)
        for j, (bars, _) in series.items():
            k = feed.size(bars)
            if k:
                share[j] = groups.reading(mem, _cut_last(bars, k - 1, keep))
                price[j] = float(bars["close"][-1])
                last_ts[j] = int(bars["ts_ms"][-1])
        pf.set_share(share, price)
        for j in range(n):
            if last_ts[j] is None:
                pf.stop(j)
                events.append({"event": "stop", "coin": coins[j], "why": "no closed bar at the start"})
        state = {"book_sha256": book["sha256"], "book_id": book["id"], "started_utc": feed.iso(now), "last_ts": last_ts,
                 "opened_ts": [None] * n, "period_start": month_start(now), "period_wealth": pf.wealth().tolist(),
                 "period_equity": pf.equity(), "months": []}
        events.append({"event": "start", "equity": pf.equity(), "shares": {coins[j]: share[j] for j in range(n)}})
    else:
        pf, state = _load(saved["pf"], book), saved

    def mark(at: int) -> None:
        w = pf.wealth()
        ret = pf.equity() / state["period_equity"] - 1.0
        start_w = np.array(state["period_wealth"])
        coin_ret = {coins[j]: (w[j] / start_w[j] - 1.0) for j in range(n) if start_w[j] > 0}
        row = {"month_from": feed.iso(state["period_start"])[:10], "return": ret, "equity": pf.equity(), "coins": coin_ret}
        state["months"].append(row)
        events.append({"event": "month", **row})
        pf.rebalance()
        state.update(period_start=at, period_wealth=np.where(pf.alive, pf.wealth(), 0.0).tolist(), period_equity=pf.equity())

    def send(price: np.ndarray, stamp: int) -> None:
        before = pf.orders.copy(), pf.units.copy()
        pf.open_(price)
        for j in np.flatnonzero(pf.orders != before[0]):
            events.append({"event": "order", "coin": coins[j], "bar_open": feed.iso(stamp), "price": float(price[j]),
                           "value": float((pf.units[j] - before[1][j]) * price[j]), "share": float(pf.share[j]),
                           "late": now - stamp > width})

    # every bar closed since the last tick, in time order across the coins
    rows: dict[int, dict[int, int]] = {}
    for j, (bars, _) in series.items():
        lt = last_ts[j]
        for t in np.flatnonzero(bars["ts_ms"] > (lt if lt is not None else now)):
            rows.setdefault(int(bars["ts_ms"][t]), {})[j] = int(t)
    for g in sorted(rows):
        while g > next_month(state["period_start"]):
            mark(next_month(state["period_start"]))
        O, C, S = np.full(n, np.nan), np.full(n, np.nan), pf.share.copy()
        for j, t in rows[g].items():
            bars = series[j][0]
            if state["opened_ts"][j] is None or int(bars["ts_open_ms"][t]) > state["opened_ts"][j]:
                O[j] = float(bars["open"][t])
                state["opened_ts"][j] = int(bars["ts_open_ms"][t])
            C[j] = float(bars["close"][t])
            S[j] = groups.reading(mem, _cut_last(bars, t, keep))
            last_ts[j] = g
        send(O, g - width)
        pf.close(C, S)
    # the bar now forming: a month start before it, then its open
    O = np.full(n, np.nan)
    opening = [f["ts_open_ms"] for _, f in series.values() if f]
    if opening:
        while min(opening) >= next_month(state["period_start"]):
            mark(next_month(state["period_start"]))
    for j, (_, f) in series.items():
        if f and (state["opened_ts"][j] is None or f["ts_open_ms"] > state["opened_ts"][j]):
            O[j] = f["open"]
            state["opened_ts"][j] = int(f["ts_open_ms"])
    if np.isfinite(O).any():
        send(O, max(opening))
    for j in range(n):                                          # a coin that has stopped printing bars
        if pf.alive[j] and last_ts[j] is not None and now - (last_ts[j] + width) > STOP_WIDTHS * width and not (series.get(j) or (0, None))[1]:
            pf.stop(j)
            events.append({"event": "stop", "coin": coins[j], "last_close": feed.iso(last_ts[j])})

    state.update(pf=_dump(pf), last_ts=last_ts, updated_ms=now, updated_utc=feed.iso(now), equity=pf.equity())
    with open(d / "ledger.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        for e in events:
            fh.write(json.dumps({"seen_utc": feed.iso(now), **e}, default=float) + "\n")
    paper._atomic_json(path, state)
    return events


# --------------------------------------------------------------------------
# status and the order plan
# --------------------------------------------------------------------------

def status_lines(book: dict, out: str = OUT) -> list[str]:
    path = live_dir(book, out) / "state.json"
    if not path.is_file():
        return [f"no live state for {book['id']}: run `live` first"]
    s = json.loads(path.read_text(encoding="utf-8"))
    pf = _load(s["pf"], book)
    lines = [f"book {book['id']}: {len(book['members'])} settings, {len(book['coins'])} coins, capital {book['capital']:,.2f}; "
             f"started {s['started_utc']} UTC, last tick {s['updated_utc']} UTC",
             f"equity {pf.equity():,.2f} ({100 * (pf.equity() / book['capital'] - 1):+.2f}%), this month "
             f"{100 * (pf.equity() / s['period_equity'] - 1):+.2f}%, orders {int(pf.orders.sum())}, fees {pf.cost.sum():,.2f}",
             f"{'coin':10s} {'share':>6s} {'held':>12s} {'cash':>10s} {'last close':>12s}"]
    for j, sym in enumerate(book["coins"]):
        held = pf.units[j] * pf.price[j] if pf.units[j] else 0.0
        lines.append(f"{sym:10s} {pf.share[j]:6.2f} {held:12.2f} {pf.cash[j]:10.2f} {pf.price[j]:12.6g}"
                     + ("" if pf.alive[j] else "  stopped"))
    lines += [f"month from {m['month_from']}: {100 * m['return']:+.2f}%" for m in s["months"]]
    return lines


def targets(book: dict, state: dict, capital: float, prices: dict[str, float], skip=()) -> dict[str, orders.Target]:
    """Per coin, the paper position scaled to ``capital``: the quantity a real account would hold. Coins in ``skip``
    get no target (the plan leaves them as they are)."""
    pf = _load(state["pf"], book)
    scale = float(capital) / book["capital"]
    out = {}
    for j, sym in enumerate(book["coins"]):
        if sym in skip:
            continue
        p = prices.get(sym)
        if p is None or not (math.isfinite(p) and p > 0):
            raise ValueError(f"no usable price for {sym}")
        qty = max(float(pf.units[j]), 0.0) * scale if pf.alive[j] else 0.0   # long only: a sold-out coin can sit at -1e-17
        out[sym] = orders.Target(symbol=sym, notional=qty * p, quantity=qty, price=float(p), sleeves=1,
                                 sleeves_in=int(qty > 0), decision_ts=int(state["last_ts"][j] or 0))
    return out


def check_fresh(book: dict, state: dict, now_ms: int, max_age_s: float) -> list[str]:
    """Refuse a book whose last tick is stale. Return the coins still trading on paper that have not taken in a bar
    that closed more than ``max_age_s`` ago: a coin the venue has paused; the plan holds it as it is, and the paper
    book sells it once it has printed no bar for ``STOP_WIDTHS`` bars."""
    age = (now_ms - int(state["updated_ms"])) / 1000.0
    if age > max_age_s:
        raise orders.Refused(f"the book's last tick is {age:.0f}s old (limit {max_age_s:.0f}s): no order on stale bars")
    width = feed.WIDTH_MS[book["cadence"]]
    return [book["coins"][j] for j, t in enumerate(state["last_ts"])
            if state["pf"]["alive"][j] and t is not None and now_ms - (t + width) > max_age_s * 1000]


def plan(book: dict, state: dict, capital: float, account, filters, prices: dict[str, float], now_ms: int,
         guards: orders.Guards, journal: orders.Journal | None = None, fee_rate: float = 0.0, closing: bool = False) -> orders.Plan:
    """The orders that move the account to the paper positions scaled to ``capital``. With the kill-switch file, or
    ``closing`` (the book's year is over), the plan is to sell everything the book holds."""
    journaled = journal.ids() if journal is not None else set()
    if closing or orders.kill_switch_on(guards.kill_file):
        minute = int(now_ms) - int(now_ms) % 60_000
        tg = {s: orders.Target(s, 0.0, 0.0, float(prices.get(s, float("nan"))), 0, 0, minute) for s in book["coins"]}
        p = orders.build_plan(book["id"], tg, account, filters, prices, journaled, fee_rate=fee_rate, tag="kill", mode="kill")
        p.notes.insert(0, f"KILL SWITCH {guards.kill_file} is present: the plan is to sell everything the book holds"
                       if not closing else "the book's year is over: the plan is to sell everything it holds")
        return p
    orders.check_capital(float(capital), float(guards.capital_limit))
    if state["book_sha256"] != book["sha256"]:
        raise orders.Refused("the live state belongs to another book")
    late = check_fresh(book, state, now_ms, guards.max_state_age_s)
    unpriced = [s for s in book["coins"] if s not in late and not (math.isfinite(prices.get(s) or float("nan")) and prices[s] > 0)]
    p = orders.build_plan(book["id"], targets(book, state, capital, prices, set(late) | set(unpriced)), account, filters, prices,
                          journaled, fee_rate=fee_rate)
    if late:
        p.notes.append(f"{len(late)} coins have no bar that closed in the last {guards.max_state_age_s:.0f}s ({', '.join(late)}): "
                       "held as they are, no order")
    if unpriced:
        p.notes.append(f"no price for {', '.join(unpriced)}: held as they are, no order")
    return p


def venue_market(coins: list[str]) -> tuple[dict, dict]:
    """Venue rules and last prices of ``coins``. One request each; if a coin has left the venue (which makes the whole
    request fail), rules are asked coin by coin and prices taken from the venue's full list, so the coin simply has
    none and the plan holds it."""
    try:
        filters = orders.fetch_filters(coins)
    except Exception:
        filters = {}
        for s in coins:
            try:
                filters.update(orders.fetch_filters([s]))
            except Exception:                                   # gone from the venue: no rules, no order
                pass
    try:
        prices = orders.fetch_prices(coins)
    except Exception:
        every = {r["symbol"]: float(r["price"]) for r in orders._get_json(f"{orders.PUBLIC_API}/ticker/price")}
        prices = {s: every[s] for s in coins if s in every}
    return filters, prices


# --------------------------------------------------------------------------
# the coin list of a year, by the frozen rule
# --------------------------------------------------------------------------

def _keep_symbol(sym: str) -> bool:
    if not sym.endswith("USDT") or not sym.isascii():
        return False
    base = sym[:-4]
    return base not in EXCLUDED_BASES and not re.search(r"(UP|DOWN|BULL|BEAR)$", base)


def rank(year: int, get=None) -> dict:
    """The first 50 USDT pairs trading now, ranked by the quote volume of Q4 of the year before, whose first 1h
    bar is at least 128 days before the year's first Monday (the frozen rule, on the pairs one can still trade)."""
    get = get or feed._get_json
    info = orders._get_json(f"{orders.PUBLIC_API}/exchangeInfo?permissions=SPOT")
    syms = sorted(s["symbol"] for s in info["symbols"] if s.get("status") == "TRADING" and _keep_symbol(s["symbol"]))
    lo, hi = feed.ms(f"{year - 1}-10-01"), feed.ms(f"{year}-01-01")
    vol = {}
    for s in syms:
        rows = get(f"{feed.BINANCE_REST}?symbol={s}&interval=1d&startTime={lo}&endTime={hi - 1}&limit=100")
        if rows:
            vol[s] = sum(float(r[7]) for r in rows)
    order = sorted((s for s in vol if vol[s] > 0), key=lambda s: -vol[s])
    first_monday = groups.year_slots(year)[0]
    cutoff = first_monday - 128 * groups.DAY_MS
    coins, skipped = [], []
    for s in order:
        if len(coins) == 50:
            break
        first = get(f"{feed.BINANCE_REST}?symbol={s}&interval=1h&startTime=0&limit=1")
        f0 = int(first[0][0]) if first else None
        (coins if f0 is not None and f0 <= cutoff else skipped).append(s if f0 is not None and f0 <= cutoff else [s, f0])
    return {"year": year, "rule": "Q4 quote volume of the year before, pairs trading now, 128-day history", "made_utc": feed.iso(int(time.time() * 1000)),
            "coins": coins, "skipped": skipped, "volume_musd": {s: round(vol[s] / 1e6, 1) for s in coins}}


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

VENUE_FEE = 0.001          # Binance spot taker fee at the base tier; the backtest's 12 bp adds 2 bp of slippage
EXECUTORS = ("dry", "testnet", "live")
CLOCK_LIMIT_MS = 1000      # past this the local clock is reported; orders are signed on the venue's clock
CLOCK_FAIL_MS = 60_000     # past this something else is wrong with the machine's time: no trading
RUN_NAME = "run.json"      # the capital a book trades with, fixed at its first pass
CLOSED_NAME = "closed.json"


# --------------------------------------------------------------------------
# a design: the book it trades, preflight checks, and one trading step
# --------------------------------------------------------------------------

def load_design(path: str) -> dict:
    d = yaml.safe_load((repo_root() / path).read_text(encoding="utf-8"))
    for k in ("id", "group", "top", "paper_capital_usdt", "capital", "live"):
        if k not in d:
            raise KeyError(f"{path}: the design has no {k!r}")
    return {**d, "path": str(path)}


def design_book(design: dict, year: int, fz: dict | None = None, out: str = OUT) -> dict:
    return make_book(design["group"], int(design["top"]), year, float(design["paper_capital_usdt"]), fz, out)


def design_dir(design: dict, out: str = OUT) -> Path:
    """What a design keeps across its yearly books: the lock, the pass record, alerts, the simulated account."""
    return repo_root() / out / "designs" / design["id"]


def make_executor(name: str, book: dict, design: dict, capital: float, out: str = OUT, clock=None):
    """The account the orders go to. Each book keeps its own journal per executor next to its paper state; the
    account is the design's, shared by its yearly books as a real account is (a dry account made before this was
    shared stays in the book's folder)."""
    d = live_dir(book, out)
    journal = orders.Journal(d / f"orders_journal_{name}.jsonl")
    if name == "dry":
        own = d / "orders_dry_account.json"
        path = own if own.is_file() else design_dir(design, out) / "dry_account.json"
        return orders.DryRun(path, journal, VENUE_FEE, funding={"USDT": float(capital)})
    clock = clock or orders.VenueClock()
    if name == "testnet":
        return orders.SpotTestnet(journal, clock=clock)
    if name == "live":
        from strategy import venue_live                     # the only module that can reach the production endpoint
        return venue_live.SpotLive(journal, book["id"], design["live"].get("allowed"), clock=clock)
    raise ValueError(f"executor is one of {EXECUTORS}")


def book_capital(book: dict, capital: float, out: str = OUT, resize: bool = False) -> tuple[float, str]:
    """The capital a book trades with: fixed in its run record at its first pass, so every later pass scales its orders
    the same way whatever ``--capital`` says; ``resize`` writes a new figure."""
    path = live_dir(book, out) / RUN_NAME
    if path.is_file() and not resize:
        doc = json.loads(path.read_text(encoding="utf-8"))
        kept = float(doc["capital"])
        return kept, ("" if kept == float(capital) else
                      f"the book trades with {kept:,.2f} fixed at its start (--capital {float(capital):,.2f} ignored; --resize changes it)")
    return float(capital), ""


def fix_capital(book: dict, capital: float, out: str = OUT, **extra) -> None:
    path = live_dir(book, out) / RUN_NAME
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if doc.get("capital") != float(capital):
        orders._atomic_json(path, {**doc, **extra, "capital": float(capital), "fixed_utc": feed.iso(orders._now_ms())})


def preflight(book: dict, design: dict, capital: float, executor: str, ex, filters: dict, prices: dict,
              local_ms: int, venue_ms: int, out: str = OUT) -> list[tuple[str, str, str]]:
    """Every check a run makes before its first order: (check, PASS | WARN | FAIL, detail).
    ``ex`` is the executor, or the exception that stopped it from being made."""
    out_: list[tuple[str, str, str]] = []
    add = lambda name, ok, detail, bad="FAIL": out_.append((name, "PASS" if ok else bad, detail))
    cap = design["capital"]
    add("design", True, f"{design['id']}: {book['group']}, {len(book['members'])} settings matching the frozen fingerprint, "
                        f"top {book['top']} of {book['year']}")
    year_now = time.gmtime(local_ms / 1000).tm_year
    add("coin list", book["year"] == year_now, f"list of {book['year']}, this is {year_now}" +
        ("" if book["year"] == year_now else f": run `rank --year {year_now}` and start a new book"), "WARN")
    add("capital limit", capital <= float(cap["limit_usdt"]), f"{capital:,.0f} against the design's limit {float(cap['limit_usdt']):,.0f}")
    add("capital minimum", capital >= float(cap["min_usdt"]), f"{capital:,.0f}, minimum {float(cap['min_usdt']):,.0f} "
        f"({capital / book['top']:,.0f} a coin)")
    if capital >= float(cap["min_usdt"]):
        rec = float(cap["recommended_usdt"])
        add("capital size", capital >= rec, f"at or above the recommended {rec:,.0f}" if capital >= rec else
            f"under {rec:,.0f} small orders wait for the minimum and the book lags its backtest", "WARN")
    missing = [s for s in book["coins"] if s not in filters]
    halted = [s for s in book["coins"] if s in filters and filters[s].status != "TRADING"]
    other = [s for s in book["coins"] if s in filters and filters[s].quote != "USDT"]
    add("venue rules", not (missing or halted), "all coins trading" if not (missing or halted) else
        f"no rules {missing}, not trading {halted}: held as they are until they trade again; the paper book sells a coin "
        f"that prints no bar for {STOP_WIDTHS} bars", "WARN")
    add("quote", not other, "every coin quoted in USDT" if not other else f"other quote {other}")
    noprice = [s for s in book["coins"] if not (prices.get(s) or 0) > 0]
    add("prices", not noprice, "a price for every coin" if not noprice else f"no price for {noprice}: held, no order", "WARN")
    mins = [float(f.min_notional) for f in filters.values()] or [0.0]
    add("order minimum", max(mins) <= 10.0, f"largest venue minimum {max(mins):g} USDT; the books hold back orders under 10", "WARN")
    lead = int(local_ms) - int(venue_ms)
    add("clock", abs(lead) <= CLOCK_LIMIT_MS, f"local clock {abs(lead)} ms {'ahead of' if lead > 0 else 'behind'} the venue's"
        + ("" if abs(lead) <= CLOCK_LIMIT_MS else "; orders are signed on the venue's clock, but sync the system clock"),
        "FAIL" if abs(lead) > CLOCK_FAIL_MS else "WARN")
    d = live_dir(book, out)
    width = feed.WIDTH_MS[book["cadence"]]
    if (d / "state.json").is_file():
        st = json.loads((d / "state.json").read_text(encoding="utf-8"))
        age = (local_ms - int(st["updated_ms"])) / 1000.0
        add("paper state", age <= width / 1000.0 + 120, f"last tick {age:,.0f}s ago (a tick takes in missed bars before any order)", "WARN")
    else:
        add("paper state", True, "none yet: the first tick decides at the last close and fills at the forming open")
    killed = orders.kill_switch_on(d / orders.KILL_NAME)
    add("kill switch", not killed, f"{orders.KILL_NAME} is present: the plan sells everything" if killed else
        f"off (write {orders.KILL_NAME} in the book's live folder to sell everything)", "WARN")
    if isinstance(ex, Exception):
        add("executor", False, f"{executor}: {ex}")
        return out_
    add("executor", True, f"{executor} ({ex.name})")
    open_ = orders.unresolved(ex.journal, book["id"])
    add("open orders", not open_, "every order sent has a known outcome" if not open_ else
        f"{len(open_)} sent with no known outcome ({open_[0]['client_order_id']}): looked up at the venue before the plan", "WARN")
    try:
        bal = ex.balances()
    except Exception as exc:                                    # the account cannot be read: no order
        add("account", False, f"balances could not be read: {type(exc).__name__}: {exc}")
        return out_
    rows = ex.journal.rows()
    if not open_:
        diffs = orders.reconcile(orders.expected_holdings(rows, book["id"]), bal, {s: filters[s] for s in book["coins"] if s in filters}, prices)
        add("reconcile", not diffs, "the account holds what the journal says" if not diffs else
            "; ".join(f"{x.asset} journal {orders._plain(x.expected)} account {orders._plain(x.actual)}" for x in diffs))
    if not any("executed_qty" in r and r.get("status") != "carried" for r in rows):
        free = float(bal.get("USDT", 0))
        add("cash", free >= capital, f"{free:,.2f} USDT free for a new book of {capital:,.0f}")
    if executor == "testnet":
        add("test network coins", False, "the test network lists only some coins; orders on the others are rejected", "WARN")
    if executor == "live":
        r = ex.restrictions()
        add("key: withdrawals", r.get("enableWithdrawals") is False, "withdrawals must be disabled on the trading key")
        add("key: spot trading", r.get("enableSpotAndMarginTrading") is True, "spot trading must be enabled")
        add("key: IP whitelist", r.get("ipRestrict") is True, "restrict the key to this machine's IP", "WARN")
        add("account can trade", ex.can_trade(), "canTrade")
        fee = ex.commission(book["coins"][0]).get("taker", 1.0)
        add("fee", fee <= VENUE_FEE, f"taker {fee * 1e4:g} bp (the backtest charged 10 bp + 2 bp slippage)", "WARN")
        burn = ex.bnb_burn()
        add("BNB fees", not (burn and "BNBUSDT" in book["coins"]), "fees paid in BNB while the book holds BNB: its BNB cannot reconcile")
    return out_


def trade_once(book: dict, design: dict, capital: float, ex, out: str = OUT, now_ms: int | None = None,
               fetch=feed.binance, market=None, tolerance: float = 1.0, closing: bool = False) -> dict:
    """One step: settle any order whose outcome is unknown, the paper tick, the orders that move the account to the
    paper positions scaled to ``capital`` (everything sold when ``closing`` or the kill switch is on), and a
    reconciliation. The plan is made at every step, not only after a new bar, so orders a stopped process never sent
    go out at the next step. A disagreement stops trading (Refused)."""
    resolved = orders.resolve_unknown(ex, book["id"])
    events = tick(book, out, now_ms, fetch)
    d = live_dir(book, out)
    state = orders.read_state(d / "state.json")
    filters, prices = market(book["coins"]) if market else venue_market(book["coins"])
    now = orders._now_ms() if now_ms is None else int(now_ms)
    guards = orders.Guards(float(design["capital"]["limit_usdt"]), feed.WIDTH_MS[book["cadence"]] / 1000.0 + 120.0, d / orders.KILL_NAME)
    p = plan(book, state, capital, ex, filters, prices, now, guards, ex.journal, VENUE_FEE, closing)
    fills = ex.execute(p.orders)
    diffs = orders.reconcile(orders.expected_holdings(ex.journal.rows(), book["id"]), ex.balances(),
                             {s: f for s, f in filters.items() if s in book["coins"]}, prices, tolerance)
    if not (events or p.orders or diffs or resolved or p.mode == "kill"):
        return {"events": 0, "orders": []}
    rec = {"utc": feed.iso(now), "executor": ex.name, "capital": capital, "mode": p.mode, "events": len(events),
           "orders": [{k: r.get(k) for k in ("symbol", "side", "quantity", "est_notional", "status", "executed_qty", "quote_qty")} for r in fills],
           "residuals": len(p.residuals), "notes": p.notes, "resolved": [(r["client_order_id"], r["status"]) for r in resolved],
           "differences": [(x.asset, str(x.expected), str(x.actual)) for x in diffs]}
    with open(d / f"trade_{ex.name}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    if diffs:
        raise orders.Refused(f"the account and the journal disagree on {[x.asset for x in diffs]}: trading stops")
    return rec


# --------------------------------------------------------------------------
# the year's end: the old book sells out, the new one starts on what is left
# --------------------------------------------------------------------------

def rollover(design: dict, year: int, capital: float, executor: str, out: str = OUT, now_ms: int | None = None,
             fetch=feed.binance, market=None, fz: dict | None = None, ranker=None) -> dict | None:
    """At the first pass of a year: if the design's book of the year before is still open on this account, sell
    everything it holds (a market order per coin, ids per minute so a sale cut short is planned again at the next
    pass), check that only dust under the venue minimum is left, close it, make sure the new year's coin list exists,
    carry the dust the new book trades into its journal, and fix the new book's capital at no more than the free
    USDT. Returns what it did, or None when there is no open book of the year before. Raises if the sale is not
    complete: the next pass tries again, and the new book does not start before."""
    fz = fz or frozen()
    try:
        old = design_book(design, year - 1, fz, out)
    except FileNotFoundError:                                   # no list for the year before: nothing ran then
        return None
    od = live_dir(old, out)
    if not (od / "state.json").is_file() or (od / CLOSED_NAME).is_file():
        return None
    old_capital, _ = book_capital(old, capital, out)
    ex_old = make_executor(executor, old, design, old_capital, out)
    rec = trade_once(old, design, old_capital, ex_old, out, now_ms, fetch, market, closing=True)
    filters, prices = market(old["coins"]) if market else venue_market(old["coins"])
    bal = ex_old.balances()
    expected = orders.expected_holdings(ex_old.journal.rows(), old["id"])
    left = {}
    for s in old["coins"]:
        f = filters.get(s)
        base = f.base if f else s[:-4]
        held = float(min(expected.get(base, 0), bal.get(base, 0)))      # the book's part, never coins held besides it
        if held <= 0:
            continue
        price = prices.get(s)
        if f is not None and f.status == "TRADING" and price and held * price >= float(f.min_notional):
            raise RuntimeError(f"the {old['id']} sale is not complete: {held:g} {base} worth {held * price:,.2f} USDT is still held")
        left[base] = held
    if ranker is not None or year not in fz["coins"]["lists"]:
        path = repo_root() / out / "lists" / f"{year}.json"
        if not path.is_file():
            doc = (ranker or rank)(year)
            paper._atomic_json(path, doc)
    new = design_book(design, year, fz, out)
    free = float(ex_old.balances().get("USDT", 0))
    new_capital = float(min(float(capital), math.floor(free * 0.995)))
    ex_new = make_executor(executor, new, design, new_capital, out)
    seen = ex_new.journal.ids()
    carried = {}
    for s in new["coins"]:
        base = s[:-4]
        if left.get(base, 0) > 0:
            cid = f"carry-{hashlib.sha256((old['id'] + '|' + base).encode()).hexdigest()[:24]}"
            if cid not in seen:
                ex_new.journal.append({"client_order_id": cid, "book": new["id"], "symbol": s, "side": "BUY", "base": base,
                                       "quote": "USDT", "executed_qty": orders._plain(orders._dec(left[base])), "quote_qty": "0",
                                       "fees": {}, "status": "carried", "executor": ex_new.name, "journaled_ms": orders._now_ms(),
                                       "note": f"dust left by {old['id']}, under the venue minimum"})
            carried[base] = left[base]
    fix_capital(new, new_capital, out, rolled_from=old["id"])
    doc = {"closed_utc": feed.iso(orders._now_ms() if now_ms is None else int(now_ms)), "next_book": new["id"],
           "orders": len(rec.get("orders", [])), "dust": left, "carried": carried, "free_usdt": free, "new_capital": new_capital}
    orders._atomic_json(od / CLOSED_NAME, doc)
    return doc


# --------------------------------------------------------------------------
# a pass: one lock, one heartbeat, alerts
# --------------------------------------------------------------------------

class Busy(RuntimeError):
    """Another pass of this design holds its lock."""


@contextlib.contextmanager
def design_lock(design: dict, out: str = OUT):
    """One pass of a design at a time. An operating-system lock on a file: released by the system when the process
    ends, however it ends, so a crash leaves no stale lock."""
    path = design_dir(design, out) / "pass.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    try:
        fh.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise Busy(f"another pass of {design['id']} is running ({path})") from exc
    try:
        yield path
    finally:
        try:
            fh.seek(0)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fh.close()


def record_pass(design: dict, out: str, status: str, detail: str, **extra) -> dict:
    """The heartbeat of the design (its last pass) and the record of every pass."""
    d = design_dir(design, out)
    row = {"utc": feed.iso(orders._now_ms()), "ms": orders._now_ms(), "status": status, "detail": detail, "pid": os.getpid(), **extra}
    orders._atomic_json(d / "heartbeat.json", row)
    with open(d / "passes.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
    return row


def notify(title: str, text: str) -> bool:
    """A Windows notification on this machine (elsewhere, or if it fails, nothing). The words go through the
    environment, never into the script."""
    if sys.platform != "win32":
        return False
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        "$n = $t.GetElementsByTagName('text');"
        "$n.Item(0).AppendChild($t.CreateTextNode($env:MLSYS_NOTE_TITLE)) > $null;"
        "$n.Item(1).AppendChild($t.CreateTextNode($env:MLSYS_NOTE_TEXT)) > $null;"
        "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($t))")
    env = {**os.environ, "MLSYS_NOTE_TITLE": title[:120], "MLSYS_NOTE_TEXT": text[:400]}
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], env=env, timeout=60,
                           capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    except Exception:
        return False


ALERT_REPEAT_S = 6 * 3600


def alert(design: dict, out: str, problem: str, now_ms: int | None = None, send=notify) -> bool:
    """Record a problem and say it on this machine; the same problem is said again at most every ``ALERT_REPEAT_S``."""
    d = design_dir(design, out)
    d.mkdir(parents=True, exist_ok=True)
    now = orders._now_ms() if now_ms is None else int(now_ms)
    with open(d / "alerts.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"utc": feed.iso(now), "problem": problem}) + "\n")
    path = d / "alerted.json"
    sent = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    key = re.sub(r"\d", "#", problem)[:200]                     # the same problem with other numbers is the same problem
    if now - int(sent.get(key, 0)) < ALERT_REPEAT_S * 1000:
        return False
    sent[key] = now
    orders._atomic_json(path, sent)
    send(f"mlsys {design['id']}", problem)
    return True


HEALTH_GRACE_S = 45 * 60


def health(design: dict, out: str = OUT, now_ms: int | None = None, cadence: str | None = None) -> list[str]:
    """The problems of a design's trading, empty when it is healthy: no pass yet, no pass for longer than a bar and
    ``HEALTH_GRACE_S``, the last pass not ok, the kill switch on."""
    now = orders._now_ms() if now_ms is None else int(now_ms)
    cad = cadence or groups_cadence(design)
    width_s = feed.WIDTH_MS[cad] / 1000.0
    path = design_dir(design, out) / "heartbeat.json"
    if not path.is_file():
        return [f"{design['id']}: no pass has run yet"]
    hb = json.loads(path.read_text(encoding="utf-8"))
    out_ = []
    age = (now - int(hb["ms"])) / 1000.0
    if age > width_s + HEALTH_GRACE_S:
        out_.append(f"{design['id']}: no pass for {age / 3600:.1f} h (last {hb['utc']}, status {hb['status']})")
    if hb["status"] != "ok":
        out_.append(f"{design['id']}: the last pass ({hb['utc']}) was {hb['status']}: {hb['detail']}"[:400])
    book = hb.get("book")
    if book and (repo_root() / out / book / "live" / orders.KILL_NAME).is_file():
        out_.append(f"{design['id']}: the kill switch of {book} is on")
    return out_


def groups_cadence(design: dict) -> str:
    return next(g["cadence"] for g in frozen()["groups"] if g["id"] == design["group"])


def keep_awake() -> bool:
    """Ask Windows not to sleep while this process runs (closing a laptop lid still sleeps it).
    A sleep means missed bars, replayed late at the next tick. Elsewhere this does nothing."""
    if sys.platform != "win32":
        return False
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


WAIT_STEP_S = 30.0


def next_pass_ms(width: int, now=None) -> int:
    """Local time of the next pass: 5 s after the next bar boundary on the venue's clock. If the venue clock cannot be
    read, the local clock is used (a pass that comes early finds no new bar and does nothing)."""
    local = orders._now_ms() if now is None else int(now())
    try:
        venue = feed.binance_now_ms()
    except Exception:
        venue = local
    return local + (width - venue % width) + 5_000


def wait_until(target_ms: int, now=None, nap=time.sleep, step_s: float = WAIT_STEP_S, awake=keep_awake) -> None:
    """Wait for a wall-clock time in short steps. One long sleep on Windows does not count time the machine spends
    asleep, so after a sleep the loop would wake hours late; short steps read the wall clock again after a wake.
    Each step asks again that the machine stay awake."""
    now = now or orders._now_ms
    while (left := target_ms - int(now())) > 0:
        if awake:
            awake()
        nap(min(step_s, left / 1000.0))


def _book_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--group", required=True, nargs="+")
    p.add_argument("--top", type=int, default=25, choices=[25, 50])
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--out", default=OUT)


def _pass_body(design: dict, executor: str, capital: float, out: str, year: int | None, resize: bool, now_ms, fetch,
               market, venue_ms, fz: dict, say, ctx: dict) -> int:
    now = orders._now_ms() if now_ms is None else int(now_ms)
    yr = year if year is not None else time.gmtime(now / 1000).tm_year
    if year is None:                                            # the year by the clock: close last year's book first
        roll = rollover(design, yr, capital, executor, out, now_ms, fetch, market, fz)
        if roll:
            say(f"rolled over: closed the book of {yr - 1} ({roll['orders']} orders), {roll['free_usdt']:,.2f} USDT free, "
                f"the book of {yr} starts with {roll['new_capital']:,.2f}; dust carried {roll['carried']}")
    book = design_book(design, yr, fz, out)
    ctx["book"] = book["id"]
    cap, note = book_capital(book, capital, out, resize)
    if note:
        say(note)
    try:
        ex = make_executor(executor, book, design, cap, out)
    except Exception as exc:                                    # reported as a failed check
        ex = exc
    filters, prices = market(book["coins"]) if market else venue_market(book["coins"])
    vms = int(venue_ms) if venue_ms is not None else feed.binance_now_ms()
    checks = preflight(book, design, cap, executor, ex, filters, prices, now, vms, out)
    say(f"{feed.iso(now)} design {design['id']}, book {book['id']}: {executor}, capital {cap:,.2f} USDT")
    for name, verdict, detail in checks:
        if verdict != "PASS":
            say(f"  {verdict:4s}  {name:20s} {detail}")
    fails = [(n, d) for n, v, d in checks if v == "FAIL"]
    if fails:
        raise orders.Refused(f"{len(fails)} preflight checks failed: " + "; ".join(f"{n}: {d}" for n, d in fails))
    fix_capital(book, cap, out, executor=executor)
    rec = trade_once(book, design, cap, ex, out, now_ms, fetch, market)
    n = len(rec["orders"])
    detail = (f"{rec['events']} paper events, {n} orders ({sum(o['status'] in ('filled', 'FILLED') for o in rec['orders'])} filled), "
              f"{rec.get('residuals', 0)} residuals" + (f"; {'; '.join(rec['notes'])}" if rec.get("notes") else ""))
    say(f"{feed.iso(now)} {rec.get('mode', 'normal')}: {detail}")
    record_pass(design, out, "ok", detail, book=book["id"], executor=executor, orders=n, events=rec["events"])
    return 0


def design_pass(design: dict, executor: str, capital: float, out: str = OUT, year: int | None = None, resize: bool = False,
                now_ms: int | None = None, fetch=feed.binance, market=None, venue_ms: int | None = None, fz: dict | None = None,
                retries: int = 2, retry_wait_s: float = 60.0, nap=time.sleep, send=notify, say=print) -> int:
    """One pass of a traded design, as the scheduler runs it: under the design's lock, close last year's book if the
    year has turned (unless ``year`` is given), preflight, one trading step, and the heartbeat. A fault that is not a
    guard's refusal is tried again after ``retry_wait_s`` (an order with no known outcome is then looked up), up to
    ``retries`` times. Returns 0 ok, 1 failed (the next pass tries again), 3 refused (a guard said no; it is said
    on this machine), 4 another pass holds the lock."""
    fz = fz or frozen()
    ctx: dict = {}
    try:
        with design_lock(design, out):
            for attempt in range(retries + 1):
                try:
                    return _pass_body(design, executor, capital, out, year, resize, now_ms, fetch, market, venue_ms, fz, say, ctx)
                except orders.Refused as exc:
                    say(f"{feed.iso(orders._now_ms())} REFUSED: {exc}")
                    record_pass(design, out, "refused", str(exc), book=ctx.get("book"), executor=executor)
                    alert(design, out, f"trading refused: {exc}", send=send)
                    return 3
                except Exception as exc:
                    what = f"{type(exc).__name__}: {exc}"
                    if attempt < retries:
                        say(f"{feed.iso(orders._now_ms())} pass failed ({what}); again in {retry_wait_s:g}s")
                        nap(retry_wait_s)
                        continue
                    say(f"{feed.iso(orders._now_ms())} pass failed ({what}); the next pass tries again")
                    record_pass(design, out, "failed", what, book=ctx.get("book"), executor=executor)
                    alert(design, out, f"pass failed: {what}", send=send)
                    return 1
    except Busy as exc:
        say(f"{feed.iso(orders._now_ms())} {exc}; this pass does nothing")
        return 4
    return 1


def task_user() -> str:
    """The account the scheduled tasks belong to, as DOMAIN\\name."""
    import getpass
    name = os.environ.get("USERNAME") or getpass.getuser()
    dom = os.environ.get("USERDOMAIN")
    return f"{dom}\\{name}" if dom else name


def task_xml(description: str, python: str, args: list[str], root: str, start_utc: str, every: str, logon: bool,
             user: str) -> str:
    """A Windows Task Scheduler definition: run ``python args`` in ``root`` every ``every`` (ISO 8601 duration) from
    ``start_utc``, and at ``user``'s logon; a start missed while the machine was off or asleep runs as soon as it can;
    never two at once; it may wake the machine; it runs on battery; only while the user is logged on (no password
    stored). The logon trigger names the user: one without a user means any user's logon, which only an administrator
    may register ("Access is denied")."""
    from xml.sax.saxutils import escape
    argline = " ".join(f'"{x}"' if " " in x else x for x in args)
    u = escape(user)
    logon_xml = f"\n    <LogonTrigger><Enabled>true</Enabled><UserId>{u}</UserId></LogonTrigger>" if logon else ""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>{escape(description)}</Description></RegistrationInfo>
  <Triggers>
    <TimeTrigger>
      <Repetition><Interval>{every}</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>
      <StartBoundary>{start_utc}</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>{logon_xml}
  </Triggers>
  <Principals><Principal id="Author"><UserId>{u}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd><RestartOnIdle>false</RestartOnIdle></IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>true</WakeToRun>
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(python)}</Command>
      <Arguments>{escape(argline)}</Arguments>
      <WorkingDirectory>{escape(root)}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def schedule_tasks(design: dict, executor: str, capital: float, out: str = OUT, python: str | None = None,
                   user: str | None = None) -> list[tuple[str, str]]:
    """The two scheduled tasks of a traded design: (task name, definition). The pass runs 30 s after each bar close
    and at logon; the health check runs every hour and says on this machine what is wrong."""
    root = str(repo_root())
    user = user or task_user()
    exe = python or str(Path(sys.executable).with_name("pythonw.exe"))
    cad = groups_cadence(design)
    width_h = feed.WIDTH_MS[cad] // 3_600_000
    logs = design_dir(design, out)
    common = ["--design", design["path"], "--out", out]
    tname = f"mlsys\\{design['id']} {executor} pass"
    trade = ["-m", "strategy.group_live", "trade", *common, "--capital", f"{capital:g}", "--executor", executor,
             "--log", str(logs / f"{executor}_passes.log")]
    hname = f"mlsys\\{design['id']} {executor} health"
    hcheck = ["-m", "strategy.group_live", "health", *common, "--log", str(logs / "health.log")]
    return [(tname, task_xml(f"mlsys: one {executor} pass of design {design['id']} after each {cad[5:]} close (strategy/group_live.py)",
                             exe, trade, root, "2026-01-01T00:00:30Z", f"PT{width_h}H", True, user)),
            (hname, task_xml(f"mlsys: health of design {design['id']}: a Windows notification when its passes stop or fail",
                             exe, hcheck, root, "2026-01-01T00:20:00Z", "PT1H", False, user))]


def _log_to(path: str | None) -> None:
    """Send everything printed to a file (the scheduler runs the pass without a console)."""
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a", encoding="utf-8", buffering=1, newline="\n")
    sys.stdout = sys.stderr = fh


def _design_cmd(a, fz: dict) -> int:
    design = load_design(a.design)
    _log_to(getattr(a, "log", None))
    if a.cmd == "design-status":
        book = design_book(design, a.year or time.gmtime().tm_year, fz, a.out)
        print("\n".join(status_lines(book, a.out)))
        hb = design_dir(design, a.out) / "heartbeat.json"
        print(f"last pass: {hb.read_text(encoding='utf-8').strip() if hb.is_file() else 'none'}")
        return 0
    if a.cmd == "health":
        problems = health(design, a.out)
        print(f"{feed.iso(orders._now_ms())} health of {design['id']}: " + ("ok" if not problems else "; ".join(problems)), flush=True)
        for pr in problems:
            alert(design, a.out, pr)
        return 1 if problems else 0
    if a.cmd == "kill":
        book = design_book(design, a.year or time.gmtime().tm_year, fz, a.out)
        path = live_dir(book, a.out) / orders.KILL_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"utc": feed.iso(orders._now_ms()), "by": "kill command"}) + "\n", encoding="utf-8")
        print(f"kill switch written: {path}\nthe next pass sells everything {book['id']} holds; to run one now: "
              f"schtasks /run /tn \"mlsys\\{design['id']} <executor> pass\"; delete the file to trade again")
        return 0
    if a.cmd == "schedule":
        tasks = schedule_tasks(design, a.executor, a.capital, a.out, a.python)
        d = design_dir(design, a.out) / "tasks"
        d.mkdir(parents=True, exist_ok=True)
        for name, xml in tasks:
            path = d / (name.split("\\")[-1].replace(" ", "_") + ".xml")
            path.write_text(xml, encoding="utf-16")
            print(f"{name}: {path}")
            if a.register:
                r = subprocess.run(["schtasks", "/create", "/tn", name, "/xml", str(path), "/f"], capture_output=True, text=True)
                print(f"  registered: {(r.stdout or r.stderr).strip()}")
                if r.returncode:
                    return r.returncode
        if not a.register:
            print("not registered: pass --register")
        return 0
    if a.cmd == "preflight":
        book = design_book(design, a.year or time.gmtime().tm_year, fz, a.out)
        cap, note = book_capital(book, a.capital, a.out, False)
        if note:
            print(note)
        try:
            ex = make_executor(a.executor, book, design, cap, a.out)
        except Exception as exc:
            ex = exc
        filters, prices = venue_market(book["coins"])
        checks = preflight(book, design, cap, a.executor, ex, filters, prices, orders._now_ms(), feed.binance_now_ms(), a.out)
        print(f"design {design['id']}, book {book['id']}: {a.executor}, capital {cap:,.2f} USDT ({cap / book['top']:,.0f} a coin), "
              f"{len(book['members'])} settings, {book['cadence']}")
        for name, verdict, detail in checks:
            print(f"  {verdict:4s}  {name:20s} {detail}")
        fails = [c for c in checks if c[1] == "FAIL"]
        print(f"REFUSED: {len(fails)} checks failed; nothing traded" if fails else "preflight passed; nothing sent")
        return 3 if fails else 0
    if a.loop:
        keep_awake()
    width = feed.WIDTH_MS[groups_cadence(design)]
    while True:
        rc = design_pass(design, a.executor, a.capital, a.out, a.year, a.resize, fz=fz, say=lambda m: print(m, flush=True))
        if not a.loop or rc == 3:
            return rc
        wait_until(next_pass_ms(width))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strategy.group_live", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the frozen groups")
    r = sub.add_parser("rank", help="a year's coin list by the frozen rule; writes runs/groups/lists/<year>.json")
    r.add_argument("--year", type=int, required=True)
    r.add_argument("--out", default=OUT)
    lv = sub.add_parser("live", help="one tick (or a loop) of paper trading; sends nothing")
    _book_args(lv)
    lv.add_argument("--loop", action="store_true")
    st = sub.add_parser("status", help="the paper account")
    _book_args(st)
    pn = sub.add_parser("plan", help="the orders a real account would need now; sends nothing")
    _book_args(pn)
    pn.add_argument("--executor", choices=["dry"])
    pn.add_argument("--max-age", type=float)
    for name, text in (("preflight", "every check a trading run makes before its first order; sends nothing"),
                       ("trade", "one pass of a design (or --loop): close last year's book if the year has turned, preflight, "
                                 "paper tick, orders to the chosen account, reconciliation, heartbeat"),
                       ("design-status", "a design book's paper account and its last pass"),
                       ("health", "the design's passes: ok, or what is wrong (said on this machine); exit 1 when not ok"),
                       ("kill", "write the kill switch of the design's book: its next pass sells everything"),
                       ("schedule", "the Windows scheduled tasks of a design: its pass after each bar close, and the hourly health check")):
        dp = sub.add_parser(name, help=text)
        dp.add_argument("--design", default="config/design_d1.yaml")
        dp.add_argument("--year", type=int, default=None, help="the book's year; by default the year of the clock "
                        "(and a trade pass then closes the book of the year before first)")
        dp.add_argument("--out", default=OUT)
        if name in ("preflight", "trade", "schedule"):
            dp.add_argument("--capital", type=float, required=True, help="USDT a new book trades with; orders are the paper positions "
                            "scaled to it; fixed at the book's first pass")
            dp.add_argument("--executor", choices=EXECUTORS, required=True)
        if name == "trade":
            dp.add_argument("--loop", action="store_true")
            dp.add_argument("--resize", action="store_true", help="trade with --capital from now on, not the capital fixed at the start")
        if name in ("trade", "health"):
            dp.add_argument("--log", help="append everything printed to this file")
        if name == "schedule":
            dp.add_argument("--python", help="the interpreter the tasks run (default: pythonw.exe beside this one)")
            dp.add_argument("--register", action="store_true", help="register the tasks with schtasks (otherwise only written)")
    a = ap.parse_args(argv)
    fz = frozen()
    if a.cmd in ("preflight", "trade", "design-status", "health", "kill", "schedule"):
        return _design_cmd(a, fz)
    if a.cmd == "list":
        for g in fz["groups"]:
            print(f"{g['id']:24s} {g['settings']:4d} settings  {'top 25 and 50' if g['passes_top25'] else 'top 50 only'}")
        return 0
    if a.cmd == "rank":
        doc = rank(a.year)
        path = repo_root() / a.out / "lists" / f"{a.year}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        paper._atomic_json(path, doc)
        print(f"{a.year}: {len(doc['coins'])} coins written to {path}; skipped for short history: {[s for s, _ in doc['skipped']]}")
        print("top 25:", " ".join(s[:-4] for s in doc["coins"][:25]))
        return 0
    books = [make_book(g, a.top, a.year, a.capital, fz, a.out) for g in a.group]
    if a.cmd == "status":
        for b in books:
            print("\n".join(status_lines(b, a.out)))
        return 0
    if a.cmd == "plan":
        rc = 0
        for b in books:
            d = live_dir(b, a.out)
            if not (d / "state.json").is_file():
                print(f"no live state for {b['id']}: run `live` first", file=sys.stderr)
                rc = 2
                continue
            state = orders.read_state(d / "state.json")
            filters, prices = orders.fetch_filters(b["coins"]), orders.fetch_prices(b["coins"])
            journal = orders.Journal(d / orders.JOURNAL_NAME)
            account = orders.DryRun(d / orders.DRY_ACCOUNT_NAME, journal, b["rate"] - 0.0002, funding={"USDT": a.capital})
            max_age = a.max_age if a.max_age is not None else feed.WIDTH_MS[b["cadence"]] / 1000.0 + 120.0
            try:
                p = plan(b, state, a.capital, account, filters, prices, orders._now_ms(),
                         orders.Guards(b["capital"], max_age, d / orders.KILL_NAME), journal, b["rate"] - 0.0002)
            except orders.Refused as exc:
                print(f"{b['id']}: REFUSED: {exc}", file=sys.stderr)
                rc = 3
                continue
            print(f"book {b['id']}")
            print("\n".join(orders.plan_lines(p)))
            if a.executor == "dry":
                fills = account.execute(p.orders)
                print(f"dry run: {sum(x['status'] == 'filled' for x in fills)} of {len(fills)} orders filled into {account.path}")
            else:
                print("nothing sent, nothing written: pass --executor dry to fill these into the simulated account")
        return rc
    if a.loop:
        keep_awake()
    while True:
        for b in books:
            try:
                for e in tick(b, a.out):
                    print(f"{b['id']}: {json.dumps(e, default=float)[:300]}", flush=True)
            except Exception as exc:                            # one book's fault does not stop the others
                print(f"{b['id']}: tick failed, {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if not a.loop:
            return 0
        wait_until(next_pass_ms(min(feed.WIDTH_MS[b["cadence"]] for b in books)))


if __name__ == "__main__":
    sys.exit(main())
