"""Order plans: from a live paper book to the orders a real account would need.

    python -m strategy.orders plan --book config/paper_book_live_demo.yaml --capital 1000
    python -m strategy.orders plan --book <book> --capital 1000 --executor dry
    python -m strategy.orders filters --symbols BTCUSDT ETHUSDT

The paper engine (strategy/paper.py) keeps one position per sleeve and never
sends an order. This module answers one question: if this book ran with X of
the quote currency right now, exactly which orders would go out. The steps:

    net targets   each sleeve is allotted capital / n_sleeves and its notional
                  follows its paper wealth; a coin's target is the sum over
                  its sleeves of allotment x wealth x target position
    venue rules   Binance spot lot step, minimum quantity and minimum notional;
                  a quantity is rounded down to the step, never up
    the plan      market orders for target minus holdings: sells before buys,
                  never more than is held, never more quote than is free
    guards        a capital limit, no order on stale bars, a kill-switch file,
                  and a journal so a restart cannot plan the same order twice

``plan`` sends nothing. With ``--executor dry`` it fills the orders into a
simulated account kept in a JSON file next to the paper state. ``SpotTestnet``
talks to Binance's spot TEST network only and is a class with no command: it
is to be wired by the owner. No code here can reach a production trading
endpoint: prices and venue rules come from the market-data host, which has
none, and the only signed requests go to the hard-coded test network address.

Files, all under ``runs/`` and never tracked:

    runs/orders/exchange_info.json                        venue rules, cached a day
    runs/paper/<book id>/live/orders_journal.jsonl        every order handed to an executor
    runs/paper/<book id>/live/orders_dry_account.json     the simulated account
    runs/paper/<book id>/live/orders_kill.json            if present: sell everything
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Callable, Protocol

from pipeline.fetch_crypto import http_get
from pipeline.paths import repo_root
from strategy import feed

PUBLIC_API = "https://data-api.binance.vision/api/v3"    # market data only: this host has no trading endpoint
TESTNET_URL = "https://testnet.binance.vision"           # the spot test network; the only place a signed request goes
FILTER_CACHE = "runs/orders/exchange_info.json"
JOURNAL_NAME = "orders_journal.jsonl"
DRY_ACCOUNT_NAME = "orders_dry_account.json"
KILL_NAME = "orders_kill.json"
KEY_ENV, SECRET_ENV = "BINANCE_TESTNET_KEY", "BINANCE_TESTNET_SECRET"
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,36}$")
_ZERO = Decimal(0)


class Refused(RuntimeError):
    """A guard said no. The message says which one and why."""


# --------------------------------------------------------------------------
# numbers
# --------------------------------------------------------------------------

def _dec(x) -> Decimal:
    """A Decimal from a venue string, an int, or a float by its shortest repr."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


def _plain(q: Decimal) -> str:
    """A Decimal as the venue wants it: no exponent, no trailing zeros."""
    s = format(q, "f")
    return (s.rstrip("0").rstrip(".") or "0") if "." in s else s


def round_down(quantity, step) -> Decimal:
    """``quantity`` rounded DOWN to a whole number of ``step``, in Decimal so a
    0.1 step does not drift. A step of zero means the venue sets none."""
    q, s = _dec(quantity), _dec(step)
    if q <= 0:
        return _ZERO
    if s <= 0:
        return q
    return (q // s) * s


# --------------------------------------------------------------------------
# venue rules
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SymbolFilter:
    """The spot trading rules of one symbol that a market order must meet."""

    symbol: str
    base: str
    quote: str
    step: Decimal            # LOT_SIZE stepSize
    min_qty: Decimal         # LOT_SIZE minQty
    min_notional: Decimal    # NOTIONAL or MIN_NOTIONAL minNotional
    tick: Decimal            # PRICE_FILTER tickSize
    status: str = "TRADING"


def parse_filters(exchange_info: dict) -> dict[str, SymbolFilter]:
    """Symbol rules from a Binance spot ``exchangeInfo`` answer."""
    out: dict[str, SymbolFilter] = {}
    for s in exchange_info["symbols"]:
        by = {f["filterType"]: f for f in s["filters"]}
        if "LOT_SIZE" not in by:
            raise ValueError(f"{s['symbol']}: exchangeInfo has no LOT_SIZE filter")
        notional = by.get("NOTIONAL") or by.get("MIN_NOTIONAL") or {}
        out[s["symbol"]] = SymbolFilter(
            symbol=s["symbol"], base=s["baseAsset"], quote=s["quoteAsset"],
            step=Decimal(by["LOT_SIZE"]["stepSize"]), min_qty=Decimal(by["LOT_SIZE"]["minQty"]),
            min_notional=Decimal(notional.get("minNotional", "0")),
            tick=Decimal(by.get("PRICE_FILTER", {}).get("tickSize", "0")),
            status=s.get("status", "TRADING"))
    return out


def clears_min_notional(quantity, price, f: SymbolFilter) -> bool:
    """Is ``quantity`` at ``price`` worth at least the symbol's minimum notional?
    The minimum is applied to every order, market orders included."""
    return _dec(quantity) * _dec(price) >= f.min_notional


def _blocked(qty: Decimal, price: Decimal, f: SymbolFilter) -> str | None:
    """Why the venue would not take this quantity, or None if it would."""
    if f.status != "TRADING":
        return f"the symbol is not trading (status {f.status})"
    if qty <= 0:
        return f"under the lot step {_plain(f.step)}"
    if qty < f.min_qty:
        return f"under the minimum quantity {_plain(f.min_qty)}"
    if not clears_min_notional(qty, price, f):
        return f"under the minimum notional {_plain(f.min_notional)} {f.quote}"
    return None


def _get_json(url: str):
    """One public, unauthenticated GET to the market-data host."""
    if not url.startswith(PUBLIC_API + "/"):
        raise Refused(f"refusing to fetch {url}: public data comes from {PUBLIC_API} only")
    status, body, err = http_get(url, timeout=60)
    if status != 200:
        raise RuntimeError(f"{url} -> HTTP {status or err}")
    return json.loads(body)


def _symbols_param(symbols: list[str]) -> str:
    return urllib.parse.quote(json.dumps(sorted(symbols), separators=(",", ":")))


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fetch_filters(symbols: list[str], cache: Path | None = None, max_age_s: float = 86_400.0,
                  refresh: bool = False, get: Callable | None = None, now_ms: int | None = None) -> dict[str, SymbolFilter]:
    """Venue rules of ``symbols`` from the public ``exchangeInfo`` endpoint,
    through a cache file. A symbol is asked for again once its cached answer
    is older than ``max_age_s``, or when ``refresh`` is set."""
    cache = Path(cache) if cache else repo_root() / FILTER_CACHE
    get = get or _get_json
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    doc: dict = {"symbols": {}}
    if cache.is_file():
        doc = json.loads(cache.read_text(encoding="utf-8"))
    wanted = sorted(set(symbols))
    old = [s for s in wanted if refresh or s not in doc["symbols"]
           or now - doc["symbols"][s]["fetched_ms"] > max_age_s * 1000]
    if old:
        got = {s["symbol"]: s for s in get(f"{PUBLIC_API}/exchangeInfo?symbols={_symbols_param(old)}")["symbols"]}
        missing = [s for s in old if s not in got]
        if missing:
            raise RuntimeError(f"exchangeInfo did not answer for {missing}")
        for s in old:
            doc["symbols"][s] = {"fetched_ms": now, "info": {k: got[s][k] for k in ("symbol", "status", "baseAsset", "quoteAsset", "filters")}}
        _atomic_json(cache, doc)
    return parse_filters({"symbols": [doc["symbols"][s]["info"] for s in wanted]})


def fetch_prices(symbols: list[str], get: Callable | None = None) -> dict[str, float]:
    """Last traded prices from the public ``ticker/price`` endpoint."""
    get = get or _get_json
    rows = get(f"{PUBLIC_API}/ticker/price?symbols={_symbols_param(list(set(symbols)))}")
    return {r["symbol"]: float(r["price"]) for r in rows}


# --------------------------------------------------------------------------
# net targets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Target:
    """What the book wants of one coin for the bar now open."""

    symbol: str
    notional: float          # in the quote currency; negative only if the sleeves net short
    quantity: float          # notional / price
    price: float
    sleeves: int             # sleeves of the book on this coin
    sleeves_in: int          # of which not in cash
    decision_ts: int         # close stamp of the latest bar any of them decided on


def read_state(path: Path, wait_s: float = 5.0) -> dict:
    """The live state of a paper book, read without disturbing the loop that
    writes it. The loop replaces ``state.json`` through ``state.json.tmp``, and
    on Windows a replace fails while a reader has the file open. So this waits
    for the temp file to go, then reads in one short call."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    deadline = time.time() + wait_s
    while tmp.exists() and time.time() < deadline:
        time.sleep(0.05)
    return json.loads(path.read_bytes())


def _symbol_of(sleeve_key: str) -> str:
    return sleeve_key.rsplit("|", 1)[-1]


def net_targets(state: dict, capital: float, prices: dict[str, float]) -> dict[str, Target]:
    """One net target per coin from a paper book's live state.

    Each sleeve of the state is allotted ``capital / n_sleeves`` at the start
    and its notional follows its paper wealth. The position a sleeve wants for
    the bar now open is its ``target``: once the paper engine has filled a
    decision the position held equals it, and before that fill it is what the
    sleeve is about to hold. Sleeves on one coin are summed, so two that trade
    against each other leave the coin's target where it was.
    """
    sleeves = state.get("sleeves") or {}
    if not sleeves:
        raise ValueError("the state holds no sleeve")
    allotment = float(capital) / len(sleeves)
    parts: dict[str, list] = {}
    for key, s in sleeves.items():
        wealth, position = float(s["wealth"]), float(s["target"])
        if not (math.isfinite(wealth) and wealth >= 0 and math.isfinite(position)):
            raise ValueError(f"sleeve {key}: wealth {wealth} and target {position} must be finite numbers")
        parts.setdefault(_symbol_of(key), []).append((allotment * wealth * position, position != 0.0, int(s["last_ts"])))
    out: dict[str, Target] = {}
    for symbol in sorted(parts):
        price = prices.get(symbol)
        if price is None or not (math.isfinite(price) and price > 0):
            raise ValueError(f"no usable price for {symbol}")
        notional = math.fsum(p[0] for p in parts[symbol])
        out[symbol] = Target(symbol=symbol, notional=notional, quantity=notional / price, price=float(price),
                             sleeves=len(parts[symbol]), sleeves_in=sum(p[1] for p in parts[symbol]),
                             decision_ts=max(p[2] for p in parts[symbol]))
    return out


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------

class Account(Protocol):
    """Where the holdings are read from."""

    def balances(self) -> dict[str, Decimal]:
        """Free quantity per asset."""
        ...


@dataclass(frozen=True)
class Order:
    """One market order of a plan."""

    symbol: str
    side: str                # BUY or SELL
    quantity: Decimal        # base quantity, a whole number of lot steps
    est_price: float
    est_notional: float
    client_order_id: str
    reason: str
    base: str
    quote: str
    book_id: str
    decision_ts: int


@dataclass(frozen=True)
class Residual:
    """A part of the gap between target and holdings that no order covers."""

    symbol: str
    side: str
    quantity: Decimal
    notional: float
    reason: str


@dataclass
class Plan:
    book_id: str
    mode: str                          # "normal", or "kill" when the kill-switch file is present
    quote: str
    quote_free: Decimal
    targets: dict[str, Target]
    held: dict[str, Decimal]           # base quantity the account holds, per symbol
    orders: list[Order]                # sells first
    residuals: list[Residual]
    notes: list[str]


class Executor(Protocol):
    """Where a plan's orders go. Each returns one journal row per order."""

    def execute(self, orders: list[Order]) -> list[dict]:
        ...


def client_order_id(book_id: str, decision_ts: int, symbol: str, side: str, tag: str = "") -> str:
    """A fixed id for (book, decision bar, symbol, side), so the same decision
    gives the same id after a restart. 34 characters of ``[A-Za-z0-9_-]``,
    inside Binance's limit of 36."""
    if side not in ("BUY", "SELL"):
        raise ValueError("side must be BUY or SELL")
    key = "|".join([str(book_id), str(int(decision_ts)), symbol, side] + ([tag] if tag else []))
    cid = f"mls-{side[0]}-{hashlib.sha256(key.encode()).hexdigest()[:28]}"
    assert CLIENT_ID_RE.match(cid)
    return cid


def build_plan(book_id: str, targets: dict[str, Target], account: Account, filters: dict[str, SymbolFilter],
               prices: dict[str, float], journaled: frozenset | set = frozenset(), quote: str = "USDT",
               fee_rate: float = 0.0, cash_buffer: float = 0.0, tag: str = "", mode: str = "normal") -> Plan:
    """The market orders that take the account from its holdings to ``targets``.

    - A coin's gap is target quantity minus the free quantity the account holds.
    - Quantities are rounded down to the lot step. A gap under the step, the
      minimum quantity or the minimum notional is not ordered and not rounded
      up: it is reported as a residual.
    - Sells come first, and a sell is never more than is held.
    - Buys may spend the free quote plus the estimated sale proceeds after
      ``fee_rate``, less a ``cash_buffer`` share kept back. If that is short,
      every buy is scaled down by the same factor and the plan says so.
    - An order whose client order id is in ``journaled`` was already handed to
      an executor: it is not planned again.
    """
    balances = {a: _dec(q) for a, q in account.balances().items()}
    quote_free = max(balances.get(quote, _ZERO), _ZERO)
    sells: list[Order] = []
    buys: list[Order] = []
    residuals: list[Residual] = []
    notes: list[str] = []
    held_by: dict[str, Decimal] = {}
    for symbol in sorted(targets):
        t = targets[symbol]
        f = filters.get(symbol)
        if f is None:
            residuals.append(Residual(symbol, "", _ZERO, 0.0, "no venue rules for this symbol: nothing planned"))
            continue
        if f.quote != quote:
            raise Refused(f"{symbol} is quoted in {f.quote}, the plan is in {quote}")
        if t.quantity < 0:
            raise Refused(f"{symbol}: the sleeves net to a short of {-t.notional:.2f} {quote}; a spot account is long or cash")
        held = max(balances.get(f.base, _ZERO), _ZERO)
        held_by[symbol] = held
        price = prices.get(symbol)
        gap = _dec(t.quantity) - held
        if gap == 0:
            continue
        side = "BUY" if gap > 0 else "SELL"
        want = gap if gap > 0 else min(-gap, held)
        if price is None or not (math.isfinite(price) and price > 0):
            residuals.append(Residual(symbol, side, want, float("nan"), "no usable price: nothing planned"))
            continue
        p = _dec(price)
        qty = round_down(want, f.step)
        why = _blocked(qty, p, f)
        if why:
            residuals.append(Residual(symbol, side, want, float(want * p), f"skipped, {why}"))
            continue
        cid = client_order_id(book_id, t.decision_ts, symbol, side, tag)
        if cid in journaled:
            residuals.append(Residual(symbol, side, want, float(want * p), f"skipped, already journaled as {cid}"))
            continue
        reason = ("kill switch: sell everything the book holds" if mode == "kill" else
                  f"net target {t.notional:.2f} {quote} from {t.sleeves_in} of {t.sleeves} sleeves, holding {_plain(held)} {f.base}")
        order = Order(symbol=symbol, side=side, quantity=qty, est_price=float(price), est_notional=float(qty * p),
                      client_order_id=cid, reason=reason, base=f.base, quote=f.quote, book_id=str(book_id),
                      decision_ts=int(t.decision_ts))
        (buys if side == "BUY" else sells).append(order)

    proceeds = sum((o.quantity * _dec(o.est_price) for o in sells), _ZERO) * (1 - _dec(fee_rate))
    spendable = max((quote_free + proceeds) * (1 - _dec(cash_buffer)), _ZERO)
    need = sum((o.quantity * _dec(o.est_price) for o in buys), _ZERO)
    if buys and need > spendable:
        scale = spendable / need
        share = f"{100 * float(scale):.1f}%"
        notes.append(f"cash shortfall: the buys need {float(need):.2f} {quote} and {float(spendable):.2f} is free "
                     f"after the sells; every buy is scaled to {share}")
        kept: list[Order] = []
        for o in buys:
            f, p = filters[o.symbol], _dec(o.est_price)
            qty = round_down(o.quantity * scale, f.step)
            why = _blocked(qty, p, f)
            if why:
                residuals.append(Residual(o.symbol, "BUY", o.quantity, float(o.quantity * p),
                                          f"skipped, cash shortfall: scaled to {share} it is {why}"))
                continue
            cut = o.quantity - qty
            kept.append(replace(o, quantity=qty, est_notional=float(qty * p),
                                reason=f"{o.reason}; scaled to {share} for lack of free {quote}"))
            residuals.append(Residual(o.symbol, "BUY", cut, float(cut * p), "cash shortfall: the part not bought"))
        buys = kept
    return Plan(book_id=str(book_id), mode=mode, quote=quote, quote_free=quote_free, targets=dict(targets),
                held=held_by, orders=sells + buys, residuals=residuals, notes=notes)


# --------------------------------------------------------------------------
# the journal
# --------------------------------------------------------------------------

RETRYABLE = ("rejected", "not_found")      # the venue did not execute it: the same order may be planned again
OPEN_ENDED = ("sent", "unknown")           # handed to the venue with no readable answer: look it up before planning


class Journal:
    """Every order handed to an executor, one JSON object per line, append
    only. A client order id found here is never planned or sent again, unless
    its last row says the venue did not execute it (rejected, or not found
    when looked up).

    A row is fsynced before the order it records is sent, so a last line cut
    short by a crash belongs to an order that never left: it is ignored, and
    the next row starts on a line of its own."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def rows(self) -> list[dict]:
        if not self.path.is_file():
            return []
        text = self.path.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        out = []
        for i, ln in enumerate(lines):
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                if i == len(lines) - 1 and not text.endswith("\n"):   # torn by a crash mid-write
                    break
                raise
        return out

    def last_rows(self) -> dict[str, dict]:
        """The latest row of each client order id."""
        out: dict[str, dict] = {}
        for r in self.rows():
            out[r["client_order_id"]] = r
        return out

    def ids(self) -> set[str]:
        """The client order ids that may not be planned again."""
        return {cid for cid, r in self.last_rows().items() if not (r.get("status") in RETRYABLE and "executed_qty" not in r)}

    def append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_file() and self.path.stat().st_size:
            with open(self.path, "r+b") as f:                  # a torn last line: cut it off before writing after it
                data = f.read()
                if not data.endswith(b"\n"):
                    f.truncate(data.rfind(b"\n") + 1)
                    f.flush()
                    os.fsync(f.fileno())
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def unresolved(journal: Journal, book_id: str | None = None) -> list[dict]:
    """Orders handed to the venue whose outcome is not known: sent, then no answer, an unreadable one, or a 5xx."""
    return [r for r in journal.last_rows().values()
            if r.get("status") in OPEN_ENDED and "executed_qty" not in r and (book_id is None or r.get("book") == book_id)]


def lookup_order(signed: Callable, row: dict) -> dict:
    """What the venue did with an order of ours, asked by its client order id: the journal row to append.
    An order the venue has no record of is ``not_found`` (executed 0); any other failure to ask raises."""
    status, body = signed("GET", "/api/v3/order", {"symbol": row["symbol"], "origClientOrderId": row["client_order_id"]})
    out = {k: row[k] for k in ("client_order_id", "book", "decision_ts", "symbol", "side", "quantity", "base", "quote",
                               "est_price", "est_notional", "executor") if k in row}
    if status == 400:
        try:
            code = json.loads(body).get("code")
        except ValueError:
            code = None
        if code == -2013:                                   # "Order does not exist."
            return out | {"status": "not_found", "resolved": "lookup"}
    if status != 200:
        raise RuntimeError(f"order lookup {row['client_order_id']} -> HTTP {status}: {body[:200].decode('utf-8', 'replace')}")
    ans = json.loads(body)
    fees: dict[str, Decimal] = {}
    if Decimal(ans.get("executedQty", "0")) > 0:
        st, tb = signed("GET", "/api/v3/myTrades", {"symbol": row["symbol"], "orderId": ans["orderId"]})
        if st != 200:
            raise RuntimeError(f"trades of order {ans['orderId']} -> HTTP {st}: {tb[:200].decode('utf-8', 'replace')}")
        for t in json.loads(tb):
            fees[t["commissionAsset"]] = fees.get(t["commissionAsset"], _ZERO) + Decimal(t["commission"])
    st = str(ans.get("status", "unknown")).lower()
    if st in ("new", "partially_filled", "pending_new"):   # a market order still working: not settled yet
        raise RuntimeError(f"order {row['client_order_id']} is still {st} at the venue")
    return out | {"status": st, "order_id": ans.get("orderId"), "executed_qty": _plain(Decimal(ans.get("executedQty", "0"))),
                  "quote_qty": _plain(Decimal(ans.get("cummulativeQuoteQty", "0"))), "fees": {a: _plain(q) for a, q in fees.items()},
                  "resolved": "lookup"}


def resolve_unknown(ex, book_id: str | None = None) -> list[dict]:
    """Ask the venue about every order of the book whose outcome the journal does not know, and journal the answer.
    Raises if one cannot be settled: no plan is made while the holdings are not known."""
    done = []
    for r in unresolved(ex.journal, book_id):
        if not hasattr(ex, "lookup"):
            raise Refused(f"order {r['client_order_id']} has no known outcome and {ex.name} cannot look it up")
        row = ex.lookup(r) | {"journaled_ms": int(_now_ms())}
        ex.journal.append(row)
        done.append(row)
    return done


class VenueClock:
    """The venue's time for signing: the local clock plus the offset measured against the venue, so a machine clock
    a few seconds off does not get signed requests refused. ``sync`` measures again; ``__call__`` gives the time."""

    def __init__(self, venue_now: Callable[[], int] | None = None, local: Callable[[], int] | None = None,
                 max_age_s: float = 600.0):
        self._venue = venue_now or feed.binance_now_ms
        self._local = local or (lambda: int(time.time() * 1000))
        self.max_age_s = float(max_age_s)
        self.offset_ms = 0
        self.synced_ms: int | None = None

    def sync(self) -> int:
        before = self._local()
        venue = int(self._venue())
        after = self._local()
        self.offset_ms = venue - (before + after) // 2
        self.synced_ms = after
        return self.offset_ms

    def __call__(self) -> int:
        now = self._local()
        if self.synced_ms is None or now - self.synced_ms > self.max_age_s * 1000:
            try:
                self.sync()
                now = self._local()
            except Exception:                                # the venue's time cannot be read: keep the last offset
                pass
        return now + self.offset_ms


def _order_row(o: Order, executor: str, now_ms: int, status: str) -> dict:
    return {"client_order_id": o.client_order_id, "book": o.book_id, "decision_ts": o.decision_ts,
            "symbol": o.symbol, "side": o.side, "base": o.base, "quote": o.quote, "quantity": _plain(o.quantity),
            "est_price": o.est_price, "est_notional": o.est_notional, "reason": o.reason,
            "executor": executor, "journaled_ms": int(now_ms), "status": status}


def _as_journal(journal) -> Journal:
    return journal if isinstance(journal, Journal) else Journal(journal)


def _now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Guards:
    """The limits a plan is made under."""

    capital_limit: float               # the most capital this book may be run with
    max_state_age_s: float             # the oldest last tick a plan may be made from
    kill_file: Path | None = None      # if this file exists the plan sells everything


def check_capital(capital: float, limit: float) -> None:
    """Refuse a capital figure that is not a positive number or is over the book's limit."""
    if not (math.isfinite(capital) and capital > 0):
        raise Refused(f"capital must be a positive number, got {capital}")
    if not (math.isfinite(limit) and limit > 0):
        raise Refused(f"the book's capital limit must be a positive number, got {limit}")
    if capital > limit:
        raise Refused(f"capital {capital:,.2f} is over the book's limit of {limit:,.2f}")


def check_fresh(state: dict, now_ms: int, max_age_s: float) -> None:
    """Refuse a state whose bars are stale: its last tick is older than
    ``max_age_s``, or a sleeve has not taken in a bar that closed longer ago
    than that."""
    updated = state.get("updated_ms")
    if updated is None:
        raise Refused("the state records no tick time, so its bars cannot be called fresh")
    age = (int(now_ms) - int(updated)) / 1000.0
    if age > max_age_s:
        raise Refused(f"the book's last tick is {age:.0f}s old (limit {max_age_s:.0f}s): no order on stale bars")
    late = []
    for key, s in (state.get("sleeves") or {}).items():
        parts = key.split("|")
        width = feed.WIDTH_MS.get(parts[1]) if len(parts) > 2 else None
        if width and int(now_ms) - (int(s["last_ts"]) + width) > max_age_s * 1000:
            late.append(key)
    if late:
        raise Refused(f"{len(late)} sleeves have not taken in a bar that closed more than {max_age_s:.0f}s ago "
                      f"(first: {late[0]}): no order on stale bars")


def kill_switch_on(path: Path | None) -> bool:
    """The kill switch is a file: if it exists, whatever it holds, it is on."""
    return path is not None and Path(path).exists()


def plan_book(book_id: str, state: dict, capital: float, account: Account, filters: dict[str, SymbolFilter],
              prices: dict[str, float], now_ms: int, guards: Guards, journal: Journal | None = None,
              instruments: list[str] | None = None, book_sha256: str | None = None, quote: str = "USDT",
              fee_rate: float = 0.0, cash_buffer: float = 0.0) -> Plan:
    """The plan for a book under its guards.

    With the kill-switch file present the plan is to sell every coin of the
    book that the account holds; the other guards do not stand in its way, and
    its order ids are tied to the minute, so a kill sell that failed can be
    planned again a minute later (it can never sell more than is held).
    Otherwise the plan is refused if the capital is over the limit, if the
    state belongs to another version of the book, or if its bars are stale.
    """
    journaled = journal.ids() if journal is not None else set()
    if kill_switch_on(guards.kill_file):
        symbols = sorted(set(instruments or []) | {_symbol_of(k) for k in (state.get("sleeves") or {})})
        minute = int(now_ms) - int(now_ms) % 60_000
        targets = {s: Target(s, 0.0, 0.0, float(prices.get(s, float("nan"))), 0, 0, minute) for s in symbols}
        plan = build_plan(book_id, targets, account, filters, prices, journaled, quote, fee_rate, 0.0, tag="kill", mode="kill")
        plan.notes.insert(0, f"KILL SWITCH {guards.kill_file} is present: the plan is to sell everything the book holds")
        return plan
    check_capital(float(capital), float(guards.capital_limit))
    if book_sha256 is not None and state.get("book_sha256") not in (None, book_sha256):
        raise Refused("the live state belongs to another version of this book")
    check_fresh(state, now_ms, guards.max_state_age_s)
    targets = net_targets(state, capital, prices)
    return build_plan(book_id, targets, account, filters, prices, journaled, quote, fee_rate, cash_buffer)


# --------------------------------------------------------------------------
# reconciliation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Difference:
    """One coin on which the account and the journal disagree."""

    asset: str
    expected: Decimal        # what the journaled fills add up to
    actual: Decimal          # what the account holds
    notional: float          # the gap at the last price, in the quote currency


def expected_holdings(rows: list[dict], book_id: str | None = None) -> dict[str, Decimal]:
    """What the book should hold of each coin, from the fills in its journal:
    bought quantity less sold quantity less fees paid in a coin."""
    out: dict[str, Decimal] = {}
    for r in rows:
        if "executed_qty" not in r or (book_id is not None and r.get("book") != book_id):
            continue
        q = Decimal(r["executed_qty"])
        out[r["base"]] = out.get(r["base"], _ZERO) + (q if r["side"] == "BUY" else -q)
        for asset, fee in (r.get("fees") or {}).items():
            if asset != r["quote"]:
                out[asset] = out.get(asset, _ZERO) - Decimal(fee)
    return out


def reconcile(expected: dict[str, Decimal], balances: dict, filters: dict[str, SymbolFilter],
              prices: dict[str, float], tolerance: float = 1.0) -> list[Difference]:
    """Compare, coin by coin, what the journal says the book holds with what
    the account holds. A gap worth more than ``tolerance`` of the quote
    currency at the last price is reported; a coin without a price is
    reported whenever the two differ at all."""
    out: list[Difference] = []
    for symbol in sorted(filters):
        f = filters[symbol]
        exp, act = _dec(expected.get(f.base, _ZERO)), _dec(balances.get(f.base, _ZERO))
        if exp == act:
            continue
        price = prices.get(symbol)
        notional = float(abs(act - exp) * _dec(price)) if price is not None and math.isfinite(price) else float("nan")
        if not notional <= tolerance:
            out.append(Difference(f.base, exp, act, notional))
    return out


# --------------------------------------------------------------------------
# executors
# --------------------------------------------------------------------------

class DryRun:
    """A simulated account in a JSON file. Every order fills in full at its
    estimated price; the fee is taken from what is received (the coin on a
    buy, the quote on a sell), as the venue does. Each order is journaled
    before the account file is rewritten. Nothing leaves this machine."""

    name = "dry"

    def __init__(self, account_path: Path, journal, fee_rate: float, funding: dict | None = None,
                 clock: Callable[[], int] = _now_ms):
        self.path = Path(account_path)
        self.journal = _as_journal(journal)
        self.fee_rate = _dec(fee_rate)
        if not (0 <= self.fee_rate < 1):
            raise ValueError("fee_rate must be in [0, 1)")
        self._clock = clock
        filled = [r for r in self.journal.rows() if r.get("status") == "filled" and "executed_qty" in r]
        if self.path.is_file():
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self.funded = dict(doc["funded"])
            self._balances = {a: Decimal(q) for a, q in doc["balances"].items()}
            # the fills already in the balances; an account written before this was recorded holds all of its journal's
            self.applied = set(doc["applied"]) if "applied" in doc else {r["client_order_id"] for r in filled}
        else:                                    # a new account; the file is written at the first fill
            self.funded = {a: _plain(_dec(q)) for a, q in (funding or {}).items()}
            self._balances = {a: _dec(q) for a, q in (funding or {}).items()}
            self.applied = set()
        late = [r for r in filled if r["client_order_id"] not in self.applied]
        for r in late:                           # journaled, then the process stopped before the account was written
            self._apply(r)
        if late:
            self.save()

    def _apply(self, r: dict) -> None:
        q, n = Decimal(r["executed_qty"]), Decimal(r["quote_qty"])
        fees = {a: Decimal(x) for a, x in (r.get("fees") or {}).items()}
        sign = 1 if r["side"] == "BUY" else -1
        self._balances[r["base"]] = self._balances.get(r["base"], _ZERO) + sign * q
        self._balances[r["quote"]] = self._balances.get(r["quote"], _ZERO) - sign * n
        for a, x in fees.items():
            self._balances[a] = self._balances.get(a, _ZERO) - x
        self.applied.add(r["client_order_id"])

    def balances(self) -> dict[str, Decimal]:
        return dict(self._balances)

    def save(self) -> None:
        _atomic_json(self.path, {"funded": self.funded, "updated_ms": int(self._clock()),
                                 "balances": {a: _plain(q) for a, q in sorted(self._balances.items())},
                                 "applied": sorted(self.applied)})

    def execute(self, orders: list[Order]) -> list[dict]:
        seen = self.journal.ids()
        out: list[dict] = []
        for o in orders:
            if o.client_order_id in seen:
                out.append({"client_order_id": o.client_order_id, "symbol": o.symbol, "side": o.side, "status": "duplicate"})
                continue
            base, quote = self._balances.get(o.base, _ZERO), self._balances.get(o.quote, _ZERO)
            notional = o.quantity * _dec(o.est_price)
            row = _order_row(o, self.name, self._clock(), "filled")
            if o.side == "SELL" and o.quantity > base:
                row.update(status="rejected", error=f"the account holds {_plain(base)} {o.base}")
            elif o.side == "BUY" and notional > quote:
                row.update(status="rejected", error=f"the account has {_plain(quote)} {o.quote} free")
            elif o.side == "SELL":
                fee = notional * self.fee_rate
                base, quote = base - o.quantity, quote + notional - fee
                row.update(executed_qty=_plain(o.quantity), quote_qty=_plain(notional), fees={o.quote: _plain(fee)})
            else:
                fee = o.quantity * self.fee_rate
                base, quote = base + o.quantity - fee, quote - notional
                row.update(executed_qty=_plain(o.quantity), quote_qty=_plain(notional), fees={o.base: _plain(fee)})
            self.journal.append(row)
            seen.add(o.client_order_id)
            if row["status"] == "filled":
                self._balances[o.base], self._balances[o.quote] = base, quote
                self.applied.add(o.client_order_id)
                self.save()
            out.append(row)
        return out


def answer_row(row: dict, status: int, body: bytes) -> dict:
    """The journal row of an order once the venue has answered. A 4xx is a rejection (not executed); a 5xx leaves the
    outcome unknown (Binance: the order may have executed), and so does a 200 that cannot be read."""
    if status == 200:
        try:
            ans = json.loads(body)
            fees: dict[str, Decimal] = {}
            for fill in ans.get("fills") or []:
                fees[fill["commissionAsset"]] = fees.get(fill["commissionAsset"], _ZERO) + Decimal(fill["commission"])
            row.update(status=str(ans.get("status", "unknown")).lower(), order_id=ans.get("orderId"),
                       executed_qty=_plain(Decimal(ans.get("executedQty", "0"))),
                       quote_qty=_plain(Decimal(ans.get("cummulativeQuoteQty", "0"))),
                       fees={a: _plain(q) for a, q in fees.items()})
        except (ValueError, KeyError, AttributeError, ArithmeticError) as exc:   # accepted, answer unreadable
            row.update(error=f"unreadable answer, {type(exc).__name__}: {body[:300].decode('utf-8', 'replace')}")
    elif 400 <= status < 500:
        row.update(status="rejected", http_status=status, error=body[:300].decode("utf-8", "replace"))
    else:
        row.update(status="unknown", http_status=status, error=body[:300].decode("utf-8", "replace"))
    return row


class OutcomeUnknown(RuntimeError):
    """An order went to the venue and its outcome is not known; the pass stops and the next one looks it up."""


def send_orders(ex, orders: list[Order], post: Callable[[Order], tuple[int, bytes]]) -> list[dict]:
    """The send loop of a venue executor: each order journaled before it is sent and again with the answer; an order
    already journaled is not sent; after an order with no known outcome nothing more is sent this pass."""
    seen = ex.journal.ids()
    out: list[dict] = []
    for o in orders:
        if o.client_order_id in seen:
            out.append({"client_order_id": o.client_order_id, "symbol": o.symbol, "side": o.side, "status": "duplicate"})
            continue
        ex.journal.append(_order_row(o, ex.name, ex._clock(), "sent"))
        seen.add(o.client_order_id)
        row = _order_row(o, ex.name, ex._clock(), "unknown")
        try:
            status, body = post(o)
        except Exception as exc:             # sent, no answer: the journal says so and the pass stops
            row.update(error=f"{type(exc).__name__}: {exc}")
            ex.journal.append(row)
            raise OutcomeUnknown(f"{o.client_order_id} ({o.side} {o.symbol}): {type(exc).__name__}: {exc}") from exc
        answer_row(row, status, body)
        ex.journal.append(row)
        out.append(row)
        if row["status"] == "unknown" and "executed_qty" not in row:
            raise OutcomeUnknown(f"{o.client_order_id} ({o.side} {o.symbol}): {row.get('error', '')[:120]}")
    return out


def sign(query: str, secret: str) -> str:
    """Binance request signature: HMAC-SHA256 of the query string, in hex."""
    return hmac.new(secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()


def _testnet_transport(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    """One HTTP request to the spot test network, and nowhere else."""
    if not url.startswith(TESTNET_URL + "/"):
        raise Refused(f"refusing to send to {url.split('?')[0]}: only {TESTNET_URL} is allowed")
    req = urllib.request.Request(url, data=b"" if method == "POST" else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


class SpotTestnet:
    """Market orders on Binance's spot TEST network, and its balances.

    The address is fixed to ``https://testnet.binance.vision``; any other is
    refused. The key and the secret are read from the environment
    (``BINANCE_TESTNET_KEY``, ``BINANCE_TESTNET_SECRET``) and nowhere else, and
    without them the class does not construct. An order is journaled before it
    is sent and again when the venue has answered, so an order that was sent
    is never sent a second time, whatever became of it; an order with no known
    outcome is looked up by its client order id before the next plan.
    """

    name = "spot_testnet"

    def __init__(self, journal, base_url: str = TESTNET_URL, transport: Callable | None = None,
                 recv_window_ms: int = 5000, clock: Callable[[], int] = _now_ms):
        if base_url.rstrip("/") != TESTNET_URL:
            raise Refused(f"SpotTestnet talks to {TESTNET_URL} only, not {base_url}")
        key, secret = os.environ.get(KEY_ENV, ""), os.environ.get(SECRET_ENV, "")
        if not key or not secret:
            raise Refused(f"SpotTestnet needs {KEY_ENV} and {SECRET_ENV} in the environment")
        self._key, self._secret = key, secret
        self.journal = _as_journal(journal)
        self._transport = transport or _testnet_transport
        self.recv_window_ms = int(recv_window_ms)
        self._clock = clock

    def _signed(self, method: str, path: str, params: dict) -> tuple[int, bytes]:
        query = urllib.parse.urlencode({**params, "recvWindow": self.recv_window_ms, "timestamp": int(self._clock())})
        url = f"{TESTNET_URL}{path}?{query}&signature={sign(query, self._secret)}"
        return self._transport(method, url, {"X-MBX-APIKEY": self._key})

    def balances(self) -> dict[str, Decimal]:
        status, body = self._signed("GET", "/api/v3/account", {})
        if status != 200:
            raise RuntimeError(f"test network account -> HTTP {status}: {body[:200].decode('utf-8', 'replace')}")
        return {b["asset"]: Decimal(b["free"]) for b in json.loads(body)["balances"] if Decimal(b["free"]) != 0}

    def execute(self, orders: list[Order]) -> list[dict]:
        return send_orders(self, orders, lambda o: self._signed("POST", "/api/v3/order", {
            "symbol": o.symbol, "side": o.side, "type": "MARKET", "quantity": _plain(o.quantity),
            "newClientOrderId": o.client_order_id, "newOrderRespType": "FULL"}))

    def lookup(self, row: dict) -> dict:
        return lookup_order(self._signed, row)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def plan_lines(plan: Plan) -> list[str]:
    """A plan as text: net targets, orders, residuals and notes."""
    q = plan.quote
    lines = [f"net targets ({plan.mode} plan; {_plain(plan.quote_free)} {q} free in the account)",
             f"  {'symbol':10s} {'sleeves':>7s} {'in':>3s} {'target ' + q:>12s} {'price':>12s} {'target qty':>14s} {'held':>14s}"]
    for s, t in plan.targets.items():
        lines.append(f"  {s:10s} {t.sleeves:7d} {t.sleeves_in:3d} {t.notional:12.2f} {t.price:12.6g} {t.quantity:14.8g} "
                     f"{_plain(plan.held.get(s, _ZERO)):>14s}")
    lines.append(f"  {'total':10s} {sum(t.sleeves for t in plan.targets.values()):7d} "
                 f"{sum(t.sleeves_in for t in plan.targets.values()):3d} {math.fsum(t.notional for t in plan.targets.values()):12.2f}")
    lines.append(f"orders that would go out now: {len(plan.orders)} (sells first)")
    if plan.orders:
        lines.append(f"  {'side':4s} {'symbol':10s} {'quantity':>14s} {'est price':>12s} {'est ' + q:>10s}  {'client order id':34s}  reason")
    for o in plan.orders:
        lines.append(f"  {o.side:4s} {o.symbol:10s} {_plain(o.quantity):>14s} {o.est_price:12.6g} {o.est_notional:10.2f}  "
                     f"{o.client_order_id:34s}  {o.reason}")
    buys = math.fsum(o.est_notional for o in plan.orders if o.side == "BUY")
    sells = math.fsum(o.est_notional for o in plan.orders if o.side == "SELL")
    lines.append(f"  estimated: sells {sells:.2f} {q}, buys {buys:.2f} {q}")
    lines.append(f"residuals (gaps no order covers): {len(plan.residuals)}")
    for r in plan.residuals:
        lines.append(f"  {r.side or '-':4s} {r.symbol:10s} {_plain(r.quantity):>14s} {r.notional:10.2f} {q}  {r.reason}")
    lines += [f"note: {n}" for n in plan.notes]
    return lines


def _cmd_filters(args) -> int:
    rules = fetch_filters(args.symbols, refresh=args.refresh)
    print(f"{'symbol':10s} {'status':8s} {'base':6s} {'quote':5s} {'lot step':>12s} {'min qty':>12s} {'min notional':>12s} {'price tick':>12s}")
    for s, f in rules.items():
        print(f"{s:10s} {f.status:8s} {f.base:6s} {f.quote:5s} {_plain(f.step):>12s} {_plain(f.min_qty):>12s} "
              f"{_plain(f.min_notional):>12s} {_plain(f.tick):>12s}")
    return 0


def _cmd_plan(args) -> int:
    from strategy import paper                   # the engine's imports are heavy and only this command needs them
    from strategy.engine import load_cost_model

    book = paper.load_book(Path(args.book))
    live = repo_root() / args.out / book["id"] / "live"
    if not (live / "state.json").is_file():
        print(f"no live state for book {book['id']}: run `python -m strategy.paper live --book {book['path']}` first", file=sys.stderr)
        return 2
    state = read_state(live / "state.json")
    symbols = sorted(set(book["instruments"]) | {_symbol_of(k) for k in state["sleeves"]})
    filters = fetch_filters(symbols, refresh=args.refresh_filters)
    prices = fetch_prices(symbols)
    quotes = {f.quote for f in filters.values()}
    if len(quotes) != 1:
        print(f"REFUSED: the book's coins are quoted in several currencies: {sorted(quotes)}", file=sys.stderr)
        return 3
    quote = quotes.pop()
    fee_rate = (args.fee_bps if args.fee_bps is not None else load_cost_model("crypto").fee_bps) / 1e4
    limit = args.capital_limit if args.capital_limit is not None else book.get("capital_limit", book.get("capital"))
    if limit is None:
        print("REFUSED: the book declares no capital limit: pass --capital-limit", file=sys.stderr)
        return 3
    fastest = min(feed.WIDTH_MS[s.cadence] for s in book["strategies"]) / 1000.0
    max_age = args.max_age if args.max_age is not None else fastest + 120.0
    journal = Journal(live / JOURNAL_NAME)
    account = DryRun(live / DRY_ACCOUNT_NAME, journal, fee_rate, funding={quote: args.capital})
    now = _now_ms()
    n = len(state["sleeves"])
    print(f"book {book['id']}: capital {args.capital:,.2f} {quote} over {n} sleeves ({args.capital / max(n, 1):,.4f} each), "
          f"limit {float(limit):,.2f}; last tick {state.get('updated_utc')} UTC, "
          f"{(now - int(state.get('updated_ms', 0))) / 1000.0:.0f}s ago (limit {max_age:.0f}s)")
    funded = ", ".join(f"{amount} {asset}" for asset, amount in account.funded.items()) or "nothing"
    print(f"account: simulated ({'kept in ' + account.path.name if account.path.is_file() else 'new, nothing written yet'}), "
          f"funded with {funded}; fee {fee_rate * 1e4:g} bps; journal holds {len(journal.ids())} order ids")
    if _dec(account.funded.get(quote, "0")) != _dec(args.capital):
        print(f"note: the simulated account was funded with {funded}, not with the capital asked for; "
              f"move {account.path.name} and {JOURNAL_NAME} away to start it again")
    try:
        plan = plan_book(book["id"], state, args.capital, account, filters, prices, now,
                         Guards(float(limit), max_age, live / KILL_NAME), journal, book["instruments"], book["sha256"],
                         quote, fee_rate, args.cash_buffer_bps / 1e4)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    print("\n".join(plan_lines(plan)))
    diffs = reconcile(expected_holdings(journal.rows(), book["id"]), account.balances(), filters, prices, args.tolerance)
    print(f"reconciliation (account against journaled fills, tolerance {args.tolerance:g} {quote}): "
          + ("no difference" if not diffs else f"{len(diffs)} differences"))
    for d in diffs:
        print(f"  {d.asset:6s} journal {_plain(d.expected)}  account {_plain(d.actual)}  gap worth {d.notional:.2f} {quote}")
    if args.executor != "dry":
        print("nothing sent, nothing written: pass --executor dry to fill these into the simulated account")
        return 0
    fills = account.execute(plan.orders)
    print(f"dry run: {sum(r['status'] == 'filled' for r in fills)} of {len(fills)} orders filled into {account.path}")
    for asset, qty in sorted(account.balances().items()):
        if qty != 0:
            print(f"  {asset:6s} {_plain(qty)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl_ = sub.add_parser("plan", help="net targets and the orders that would go out now; sends nothing")
    pl_.add_argument("--book", required=True)
    pl_.add_argument("--capital", type=float, required=True, help="quote currency for the whole book")
    pl_.add_argument("--executor", choices=["dry"], help="dry: fill the orders into the simulated account and journal them")
    pl_.add_argument("--capital-limit", type=float, help="default: the book file's capital_limit, else its capital")
    pl_.add_argument("--max-age", type=float, help="oldest last tick in seconds; default: the fastest timeframe plus 120")
    pl_.add_argument("--fee-bps", type=float, help="default: the crypto fee in config/pipeline.yaml")
    pl_.add_argument("--cash-buffer-bps", type=float, default=0.0, help="share of the free quote the buys leave unspent")
    pl_.add_argument("--tolerance", type=float, default=1.0, help="reconciliation tolerance in the quote currency")
    pl_.add_argument("--refresh-filters", action="store_true", help="ask the venue for its rules again")
    pl_.add_argument("--out", default="runs/paper")
    fl = sub.add_parser("filters", help="the venue's lot, notional and tick rules")
    fl.add_argument("--symbols", nargs="+", required=True)
    fl.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    return _cmd_filters(args) if args.cmd == "filters" else _cmd_plan(args)


if __name__ == "__main__":
    raise SystemExit(main())
