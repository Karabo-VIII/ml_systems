"""The production executor: it is made only when the design allows live trading,
the run is armed for this book and keys are present; it talks to the production
spot API and nowhere else; every order is journaled before it is sent."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from strategy import orders, venue_live

BOOK = "d1-test-book"


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setenv(venue_live.KEY_ENV, "k")
    monkeypatch.setenv(venue_live.SECRET_ENV, "s")
    monkeypatch.setenv(venue_live.ARM_ENV, BOOK)


def test_refused_unless_allowed_armed_and_keyed(tmp_path, monkeypatch):
    j = tmp_path / "j.jsonl"
    monkeypatch.delenv(venue_live.ARM_ENV, raising=False)
    monkeypatch.setenv(venue_live.KEY_ENV, "k")
    monkeypatch.setenv(venue_live.SECRET_ENV, "s")
    with pytest.raises(orders.Refused, match="does not allow"):
        venue_live.SpotLive(j, BOOK, False)
    with pytest.raises(orders.Refused, match="does not allow"):
        venue_live.SpotLive(j, BOOK, "true")                  # only the boolean true counts
    with pytest.raises(orders.Refused, match="not armed"):
        venue_live.SpotLive(j, BOOK, True)
    monkeypatch.setenv(venue_live.ARM_ENV, "another-book")
    with pytest.raises(orders.Refused, match="not armed"):
        venue_live.SpotLive(j, BOOK, True)
    monkeypatch.setenv(venue_live.ARM_ENV, BOOK)
    monkeypatch.delenv(venue_live.SECRET_ENV)
    with pytest.raises(orders.Refused, match="needs"):
        venue_live.SpotLive(j, BOOK, True)


def test_transport_refuses_any_other_host():
    for url in ("https://testnet.binance.vision/api/v3/order", "https://api.binance.com.evil/api/v3/order", "http://api.binance.com/api/v3/order"):
        with pytest.raises(orders.Refused):
            venue_live._transport("POST", url, {})


def test_signed_requests_journal_and_account_checks(tmp_path, armed):
    sent = []

    def fake(method, url, headers):
        sent.append((method, url, headers))
        path = urlsplit(url).path
        if path == "/api/v3/order":
            return 200, json.dumps({"status": "FILLED", "orderId": 7, "executedQty": "0.01", "cummulativeQuoteQty": "600",
                                    "fills": [{"commission": "0.00001", "commissionAsset": "BTC"}]}).encode()
        if path == "/api/v3/account":
            return 200, json.dumps({"canTrade": True, "balances": [{"asset": "USDT", "free": "400"}, {"asset": "ETH", "free": "0"}]}).encode()
        if path == "/sapi/v1/account/apiRestrictions":
            return 200, json.dumps({"enableWithdrawals": False, "enableSpotAndMarginTrading": True, "ipRestrict": True}).encode()
        if path == "/api/v3/account/commission":
            return 200, json.dumps({"standardCommission": {"maker": "0.001", "taker": "0.001", "buyer": "0", "seller": "0"}}).encode()
        if path == "/sapi/v1/bnbBurn":
            return 200, json.dumps({"spotBNBBurn": False}).encode()
        return 404, b"{}"

    ex = venue_live.SpotLive(tmp_path / "j.jsonl", BOOK, True, transport=fake, clock=lambda: 1_700_000_000_000)
    assert ex.balances() == {"USDT": Decimal("400")}
    assert ex.can_trade() and ex.restrictions()["enableWithdrawals"] is False
    assert ex.commission("BTCUSDT") == {"maker": 0.001, "taker": 0.001} and ex.bnb_burn() is False
    o = orders.Order("BTCUSDT", "BUY", Decimal("0.01"), 60000.0, 600.0, "mls-B-x", "t", "BTC", "USDT", BOOK, 1)
    (row,) = ex.execute([o])
    assert row["status"] == "filled" and row["executed_qty"] == "0.01" and row["fees"] == {"BTC": "0.00001"}
    method, url, headers = sent[-1]
    q = parse_qs(urlsplit(url).query)
    assert method == "POST" and url.startswith("https://api.binance.com/api/v3/order?") and headers == {"X-MBX-APIKEY": "k"}
    assert q["type"] == ["MARKET"] and q["quantity"] == ["0.01"] and q["newClientOrderId"] == ["mls-B-x"] and "signature" in q
    assert [r["status"] for r in ex.journal.rows()] == ["sent", "filled"]
    assert ex.execute([o])[0]["status"] == "duplicate" and len(sent) == 6           # never sent twice


def test_a_send_without_an_answer_is_journaled_and_stops(tmp_path, armed):
    def broken(method, url, headers):
        raise TimeoutError("no answer")

    ex = venue_live.SpotLive(tmp_path / "j.jsonl", BOOK, True, transport=broken)
    o = orders.Order("BTCUSDT", "SELL", Decimal("0.01"), 60000.0, 600.0, "mls-S-y", "t", "BTC", "USDT", BOOK, 1)
    with pytest.raises(orders.OutcomeUnknown, match="no answer"):
        ex.execute([o])
    assert [r["status"] for r in ex.journal.rows()] == ["sent", "unknown"]
    assert ex.execute([o])[0]["status"] == "duplicate"


def test_only_this_module_can_send_to_the_production_host():
    """feed.py reads the public venue clock there (unsigned, read-only); only venue_live
    holds the production host together with keys or the order endpoint."""
    root = Path(venue_live.__file__).parent
    hits = []
    for p in sorted(root.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        if "api.binance.com" in text and re.search(r"X-MBX-APIKEY|/api/v3/order|signature", text):
            hits.append(p.name)
    assert hits == ["venue_live.py"]


def test_a_5xx_is_not_a_rejection_and_the_order_is_looked_up(tmp_path, armed):
    """Binance: a 5xx means the outcome is unknown and the order may have executed. It is journaled as unknown, the
    pass stops, and the next pass asks the venue by client order id before planning."""
    o = orders.Order("BTCUSDT", "BUY", Decimal("0.01"), 60000.0, 600.0, "mls-B-z", "t", "BTC", "USDT", BOOK, 1)
    ex = venue_live.SpotLive(tmp_path / "j.jsonl", BOOK, True, transport=lambda m, u, h: (503, b'{"code":-1007}'))
    with pytest.raises(orders.OutcomeUnknown):
        ex.execute([o, o])
    assert [r["status"] for r in ex.journal.rows()] == ["sent", "unknown"]

    def venue(method, url, headers):
        assert urlsplit(url).netloc == "api.binance.com"
        path = urlsplit(url).path
        if path == "/api/v3/order" and method == "GET":
            assert parse_qs(urlsplit(url).query)["origClientOrderId"] == ["mls-B-z"]
            return 200, json.dumps({"status": "FILLED", "orderId": 3, "executedQty": "0.01", "cummulativeQuoteQty": "601"}).encode()
        if path == "/api/v3/myTrades":
            return 200, json.dumps([{"commission": "0.00001", "commissionAsset": "BTC"}]).encode()
        raise AssertionError(path)

    ex = venue_live.SpotLive(tmp_path / "j.jsonl", BOOK, True, transport=venue)
    (row,) = orders.resolve_unknown(ex, BOOK)
    assert row["status"] == "filled" and row["executed_qty"] == "0.01" and row["fees"] == {"BTC": "0.00001"}
    assert ex.execute([o])[0]["status"] == "duplicate"                 # executed: never sent again
