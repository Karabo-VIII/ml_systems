"""Binance spot (production): the executor that sends real orders, and the
account checks made before it may.

This is the only module that can reach the production trading endpoint. It
refuses to construct unless all three of these hold:

    the design allows it     ``live.allowed: true`` in the design file, a committed change
    the run is armed         the environment variable ``MLSYS_LIVE_ARM`` equals the book id
    keys are present         ``BINANCE_LIVE_KEY`` and ``BINANCE_LIVE_SECRET`` in the environment

The key should be a spot-trading key with withdrawals disabled and an IP
whitelist; ``checks`` reports both. Every order is journaled before it is sent
and again when the venue answers, so an order that was sent is never sent a
second time, whatever became of it (the same rule as ``orders.SpotTestnet``).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal
from typing import Callable

from strategy import orders

LIVE_URL = "https://api.binance.com"
KEY_ENV, SECRET_ENV, ARM_ENV = "BINANCE_LIVE_KEY", "BINANCE_LIVE_SECRET", "MLSYS_LIVE_ARM"


def _transport(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    """One HTTP request to the production spot API, and nowhere else."""
    if not url.startswith(LIVE_URL + "/"):
        raise orders.Refused(f"refusing to send to {url.split('?')[0]}: only {LIVE_URL} is allowed")
    req = urllib.request.Request(url, data=b"" if method == "POST" else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


class SpotLive:
    """Market orders and balances on Binance spot. See the module text for what it needs."""

    name = "spot_live"

    def __init__(self, journal, book_id: str, allowed: bool, transport: Callable | None = None,
                 recv_window_ms: int = 5000, clock: Callable[[], int] = orders._now_ms):
        if allowed is not True:
            raise orders.Refused("the design does not allow live trading (live.allowed is not true)")
        if os.environ.get(ARM_ENV, "") != book_id:
            raise orders.Refused(f"live trading is not armed for this book: set {ARM_ENV}={book_id}")
        key, secret = os.environ.get(KEY_ENV, ""), os.environ.get(SECRET_ENV, "")
        if not key or not secret:
            raise orders.Refused(f"SpotLive needs {KEY_ENV} and {SECRET_ENV} in the environment")
        self._key, self._secret = key, secret
        self.journal = orders._as_journal(journal)
        self._transport = transport or _transport
        self.recv_window_ms = int(recv_window_ms)
        self._clock = clock

    def _signed(self, method: str, path: str, params: dict) -> tuple[int, bytes]:
        query = urllib.parse.urlencode({**params, "recvWindow": self.recv_window_ms, "timestamp": int(self._clock())})
        url = f"{LIVE_URL}{path}?{query}&signature={orders.sign(query, self._secret)}"
        return self._transport(method, url, {"X-MBX-APIKEY": self._key})

    def _get(self, path: str, params: dict | None = None):
        status, body = self._signed("GET", path, params or {})
        if status != 200:
            raise RuntimeError(f"{path} -> HTTP {status}: {body[:200].decode('utf-8', 'replace')}")
        return json.loads(body)

    def balances(self) -> dict[str, Decimal]:
        return {b["asset"]: Decimal(b["free"]) for b in self._get("/api/v3/account")["balances"] if Decimal(b["free"]) != 0}

    def can_trade(self) -> bool:
        return bool(self._get("/api/v3/account").get("canTrade"))

    def restrictions(self) -> dict:
        """The key's permissions: enableWithdrawals, enableSpotAndMarginTrading, ipRestrict, ..."""
        return self._get("/sapi/v1/account/apiRestrictions")

    def commission(self, symbol: str) -> dict:
        """The account's standard commission on a symbol: {"maker": .., "taker": ..} as fractions."""
        doc = self._get("/api/v3/account/commission", {"symbol": symbol})
        return {k: float(v) for k, v in doc["standardCommission"].items() if k in ("maker", "taker")}

    def bnb_burn(self) -> bool:
        """Does the account pay spot fees in BNB? Then a book holding BNB cannot reconcile its BNB."""
        return bool(self._get("/sapi/v1/bnbBurn").get("spotBNBBurn"))

    def execute(self, orders_: list[orders.Order]) -> list[dict]:
        seen = self.journal.ids()
        out: list[dict] = []
        for o in orders_:
            if o.client_order_id in seen:
                out.append({"client_order_id": o.client_order_id, "symbol": o.symbol, "side": o.side, "status": "duplicate"})
                continue
            self.journal.append(orders._order_row(o, self.name, self._clock(), "sent"))
            seen.add(o.client_order_id)
            row = orders._order_row(o, self.name, self._clock(), "unknown")
            try:
                status, body = self._signed("POST", "/api/v3/order", {
                    "symbol": o.symbol, "side": o.side, "type": "MARKET", "quantity": orders._plain(o.quantity),
                    "newClientOrderId": o.client_order_id, "newOrderRespType": "FULL"})
            except Exception as exc:             # sent, no answer: the journal says so and the run stops
                row.update(error=f"{type(exc).__name__}: {exc}")
                self.journal.append(row)
                raise
            if status == 200:
                try:
                    ans = json.loads(body)
                    fees: dict[str, Decimal] = {}
                    for fill in ans.get("fills") or []:
                        fees[fill["commissionAsset"]] = fees.get(fill["commissionAsset"], Decimal(0)) + Decimal(fill["commission"])
                    row.update(status=str(ans.get("status", "unknown")).lower(), order_id=ans.get("orderId"),
                               executed_qty=orders._plain(Decimal(ans.get("executedQty", "0"))),
                               quote_qty=orders._plain(Decimal(ans.get("cummulativeQuoteQty", "0"))),
                               fees={a: orders._plain(q) for a, q in fees.items()})
                except (ValueError, KeyError, AttributeError, ArithmeticError) as exc:
                    row.update(error=f"unreadable answer, {type(exc).__name__}: {body[:300].decode('utf-8', 'replace')}")
            else:
                row.update(status="rejected", http_status=status, error=body[:300].decode("utf-8", "replace"))
            self.journal.append(row)
            out.append(row)
        return out
