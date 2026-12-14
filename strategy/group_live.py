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
import hashlib
import json
import math
import re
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


def targets(book: dict, state: dict, capital: float, prices: dict[str, float]) -> dict[str, orders.Target]:
    """Per coin, the paper position scaled to ``capital``: the quantity a real account would hold."""
    pf = _load(state["pf"], book)
    scale = float(capital) / book["capital"]
    out = {}
    for j, sym in enumerate(book["coins"]):
        p = prices.get(sym)
        if p is None or not (math.isfinite(p) and p > 0):
            raise ValueError(f"no usable price for {sym}")
        qty = float(pf.units[j]) * scale if pf.alive[j] else 0.0
        out[sym] = orders.Target(symbol=sym, notional=qty * p, quantity=qty, price=float(p), sleeves=1,
                                 sleeves_in=int(qty > 0), decision_ts=int(state["last_ts"][j] or 0))
    return out


def check_fresh(book: dict, state: dict, now_ms: int, max_age_s: float) -> None:
    age = (now_ms - int(state["updated_ms"])) / 1000.0
    if age > max_age_s:
        raise orders.Refused(f"the book's last tick is {age:.0f}s old (limit {max_age_s:.0f}s): no order on stale bars")
    width = feed.WIDTH_MS[book["cadence"]]
    late = [book["coins"][j] for j, t in enumerate(state["last_ts"])
            if state["pf"]["alive"][j] and t is not None and now_ms - (t + width) > max_age_s * 1000]
    if late:
        raise orders.Refused(f"{len(late)} coins have not taken in a bar that closed more than {max_age_s:.0f}s ago "
                             f"(first: {late[0]}): no order on stale bars")


def plan(book: dict, state: dict, capital: float, account, filters, prices: dict[str, float], now_ms: int,
         guards: orders.Guards, journal: orders.Journal | None = None, fee_rate: float = 0.0) -> orders.Plan:
    journaled = journal.ids() if journal is not None else set()
    if orders.kill_switch_on(guards.kill_file):
        minute = int(now_ms) - int(now_ms) % 60_000
        tg = {s: orders.Target(s, 0.0, 0.0, float(prices.get(s, float("nan"))), 0, 0, minute) for s in book["coins"]}
        p = orders.build_plan(book["id"], tg, account, filters, prices, journaled, fee_rate=fee_rate, tag="kill", mode="kill")
        p.notes.insert(0, f"KILL SWITCH {guards.kill_file} is present: the plan is to sell everything the book holds")
        return p
    orders.check_capital(float(capital), float(guards.capital_limit))
    if state["book_sha256"] != book["sha256"]:
        raise orders.Refused("the live state belongs to another book")
    check_fresh(book, state, now_ms, guards.max_state_age_s)
    return orders.build_plan(book["id"], targets(book, state, capital, prices), account, filters, prices, journaled, fee_rate=fee_rate)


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
CLOCK_LIMIT_MS = 1000      # signed requests fail when the local clock is far from the venue's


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


def make_executor(name: str, book: dict, design: dict, capital: float, out: str = OUT):
    """The account the orders go to; each executor keeps its own journal next to the paper state."""
    d = live_dir(book, out)
    journal = orders.Journal(d / f"orders_journal_{name}.jsonl")
    if name == "dry":
        return orders.DryRun(d / "orders_dry_account.json", journal, VENUE_FEE, funding={"USDT": float(capital)})
    if name == "testnet":
        return orders.SpotTestnet(journal)
    if name == "live":
        from strategy import venue_live                     # the only module that can reach the production endpoint
        return venue_live.SpotLive(journal, book["id"], design["live"].get("allowed"))
    raise ValueError(f"executor is one of {EXECUTORS}")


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
    add("venue rules", not (missing or halted or other), "all coins trading in USDT" if not (missing or halted or other) else
        f"no rules {missing}, not trading {halted}, other quote {other}")
    noprice = [s for s in book["coins"] if not (prices.get(s) or 0) > 0]
    add("prices", not noprice, "a price for every coin" if not noprice else f"no price for {noprice}")
    mins = [float(f.min_notional) for f in filters.values()] or [0.0]
    add("order minimum", max(mins) <= 10.0, f"largest venue minimum {max(mins):g} USDT; the books hold back orders under 10", "WARN")
    lead = int(local_ms) - int(venue_ms)
    add("clock", abs(lead) <= CLOCK_LIMIT_MS, f"local clock {abs(lead)} ms {'ahead of' if lead > 0 else 'behind'} the venue's"
        + ("" if abs(lead) <= CLOCK_LIMIT_MS else " (signed requests are refused; sync the system clock)"),
        "FAIL" if executor != "dry" else "WARN")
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
    try:
        bal = ex.balances()
    except Exception as exc:                                    # the account cannot be read: no order
        add("account", False, f"balances could not be read: {type(exc).__name__}: {exc}")
        return out_
    rows = ex.journal.rows()
    diffs = orders.reconcile(orders.expected_holdings(rows, book["id"]), bal, {s: filters[s] for s in book["coins"] if s in filters}, prices)
    add("reconcile", not diffs, "the account holds what the journal says" if not diffs else
        "; ".join(f"{x.asset} journal {orders._plain(x.expected)} account {orders._plain(x.actual)}" for x in diffs))
    if not any("executed_qty" in r for r in rows):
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
               fetch=feed.binance, market=None, tolerance: float = 1.0) -> dict:
    """One step: the paper tick, then (if it took in a bar, or the kill switch is on) the orders that move the account to
    the paper positions scaled to ``capital``, then a reconciliation. A disagreement stops trading (Refused)."""
    events = tick(book, out, now_ms, fetch)
    d = live_dir(book, out)
    kill = orders.kill_switch_on(d / orders.KILL_NAME)
    if not events and not kill:
        return {"events": 0, "orders": []}
    state = orders.read_state(d / "state.json")
    filters, prices = market(book["coins"]) if market else (orders.fetch_filters(book["coins"]), orders.fetch_prices(book["coins"]))
    now = orders._now_ms() if now_ms is None else int(now_ms)
    guards = orders.Guards(float(design["capital"]["limit_usdt"]), feed.WIDTH_MS[book["cadence"]] / 1000.0 + 120.0, d / orders.KILL_NAME)
    p = plan(book, state, capital, ex, filters, prices, now, guards, ex.journal, VENUE_FEE)
    fills = ex.execute(p.orders)
    diffs = orders.reconcile(orders.expected_holdings(ex.journal.rows(), book["id"]), ex.balances(), filters, prices, tolerance)
    rec = {"utc": feed.iso(now), "executor": ex.name, "capital": capital, "mode": p.mode, "events": len(events),
           "orders": [{k: r.get(k) for k in ("symbol", "side", "quantity", "est_notional", "status", "executed_qty", "quote_qty")} for r in fills],
           "residuals": len(p.residuals), "notes": p.notes, "differences": [(x.asset, str(x.expected), str(x.actual)) for x in diffs]}
    with open(d / f"trade_{ex.name}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    if diffs:
        raise orders.Refused(f"the account and the journal disagree on {[x.asset for x in diffs]}: trading stops")
    return rec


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


def _preflight_now(book: dict, design: dict, a, out: str):
    try:
        ex = make_executor(a.executor, book, design, a.capital, out)
    except Exception as exc:                                    # reported as a failed check, not raised
        ex = exc
    filters, prices = orders.fetch_filters(book["coins"]), orders.fetch_prices(book["coins"])
    checks = preflight(book, design, a.capital, a.executor, ex, filters, prices, orders._now_ms(), feed.binance_now_ms(), out)
    for name, verdict, detail in checks:
        print(f"  {verdict:4s}  {name:20s} {detail}")
    return ex, [c for c in checks if c[1] == "FAIL"]


def _design_cmd(a, fz: dict) -> int:
    design = load_design(a.design)
    book = design_book(design, a.year, fz, a.out)
    if a.cmd == "design-status":
        print("\n".join(status_lines(book, a.out)))
        return 0
    print(f"design {design['id']}, book {book['id']}: {a.executor}, capital {a.capital:,.0f} USDT "
          f"({a.capital / book['top']:,.0f} a coin), {len(book['members'])} settings, {book['cadence']}")
    ex, fails = _preflight_now(book, design, a, a.out)
    if fails:
        print(f"REFUSED: {len(fails)} checks failed; nothing traded", file=sys.stderr)
        return 3
    if a.cmd == "preflight":
        print("preflight passed; nothing sent")
        return 0
    if a.loop:
        keep_awake()
    width = feed.WIDTH_MS[book["cadence"]]
    while True:
        try:
            rec = trade_once(book, design, a.capital, ex, a.out)
        except orders.Refused as exc:                           # a guard said no: stop, loudly
            print(f"{feed.iso(orders._now_ms())} REFUSED: {exc}", file=sys.stderr, flush=True)
            return 3
        except Exception as exc:                                # a fetch or venue fault: try again at the next pass
            print(f"{feed.iso(orders._now_ms())} step failed, {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            rec = None
        if rec and rec.get("events"):
            n = len(rec["orders"])
            print(f"{rec['utc']} {rec['mode']}: {rec['events']} paper events, {n} orders "
                  f"({sum(o['status'] in ('filled', 'FILLED') for o in rec['orders'])} filled), {rec['residuals']} residuals", flush=True)
        if not a.loop:
            return 0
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
                       ("trade", "trade a design: paper tick, orders to the chosen account, reconciliation"),
                       ("design-status", "a design book's paper account")):
        dp = sub.add_parser(name, help=text)
        dp.add_argument("--design", default="config/design_d1.yaml")
        dp.add_argument("--year", type=int, default=time.gmtime().tm_year)
        dp.add_argument("--out", default=OUT)
        if name != "design-status":
            dp.add_argument("--capital", type=float, required=True, help="USDT the run trades with; orders are the paper positions scaled to it")
            dp.add_argument("--executor", choices=EXECUTORS, required=True)
        if name == "trade":
            dp.add_argument("--loop", action="store_true")
    a = ap.parse_args(argv)
    fz = frozen()
    if a.cmd in ("preflight", "trade", "design-status"):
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
