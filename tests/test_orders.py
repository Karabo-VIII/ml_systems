"""The order plan layer: netting, venue rules, the plan's rules, its guards,
the journal, reconciliation and the two executors. No test touches the
network: the public fetches and the test network transport are faked."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
import urllib.parse
import urllib.request
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from strategy import orders

T0 = 1_795_706_400_000            # a 5-minute boundary
NOW = T0 + 10_000
PRICES = {"BTCUSDT": 60000.0, "ETHUSDT": 2000.0, "DOGEUSDT": 0.05}


def _symbol(symbol: str, base: str, step: str, min_qty: str, min_notional: str, tick: str, old_style: bool = False) -> dict:
    notional = ({"filterType": "MIN_NOTIONAL", "minNotional": min_notional, "applyToMarket": True, "avgPriceMins": 5} if old_style else
                {"filterType": "NOTIONAL", "minNotional": min_notional, "applyMinToMarket": True,
                 "maxNotional": "9000000.00000000", "applyMaxToMarket": False, "avgPriceMins": 5})
    return {"symbol": symbol, "status": "TRADING", "baseAsset": base, "quoteAsset": "USDT", "orderTypes": ["LIMIT", "MARKET"],
            "filters": [{"filterType": "PRICE_FILTER", "minPrice": tick, "maxPrice": "1000000.00000000", "tickSize": tick},
                        {"filterType": "LOT_SIZE", "minQty": min_qty, "maxQty": "9000.00000000", "stepSize": step},
                        {"filterType": "ICEBERG_PARTS", "limit": 100},
                        {"filterType": "MARKET_LOT_SIZE", "minQty": "0.00000000", "maxQty": "142.10577600", "stepSize": "0.00000000"},
                        notional]}


EXCHANGE_INFO = {"timezone": "UTC", "symbols": [
    _symbol("BTCUSDT", "BTC", "0.00001000", "0.00001000", "5.00000000", "0.01000000"),
    _symbol("ETHUSDT", "ETH", "0.00010000", "0.00010000", "5.00000000", "0.01000000"),
    _symbol("DOGEUSDT", "DOGE", "1.00000000", "1.00000000", "1.00000000", "0.00001000", old_style=True),
]}
FILTERS = orders.parse_filters(EXCHANGE_INFO)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reached(*args, **kwargs):
        raise AssertionError("a test reached for the network")
    monkeypatch.setattr(orders, "http_get", reached)
    monkeypatch.setattr(urllib.request, "urlopen", reached)


def sleeve(target: float, wealth: float = 1.0, last_ts: int = T0) -> dict:
    return {"held": target, "target": target, "last_ts": last_ts, "last_close": 1.0, "opened_ts": last_ts,
            "wealth": wealth, "cost_paid": 0.0, "bars": 10, "bars_in": 5, "_bar_part": 0.0, "trip": None,
            "closed_trips": 0, "closed_net": 0.0, "closed_wins": 0}


def make_state(sleeves: dict, updated_ms: int = NOW) -> dict:
    return {"sleeves": sleeves, "book_sha256": "abc", "book": "config/x.yaml", "updated_ms": updated_ms}


class FakeAccount:
    def __init__(self, **free):
        self.free = free

    def balances(self) -> dict:
        return dict(self.free)


def target(symbol: str, notional: float, ts: int = T0) -> orders.Target:
    return orders.Target(symbol, notional, notional / PRICES[symbol], PRICES[symbol], 1, int(notional > 0), ts)


def guards(limit: float = 10_000.0, max_age: float = 900.0, kill: Path | None = None) -> orders.Guards:
    return orders.Guards(limit, max_age, kill)


FOUR = {"a(1)|time_5m|BTCUSDT": sleeve(1.0), "b(2)|time_1h|BTCUSDT": sleeve(1.0, wealth=1.1),
        "a(1)|time_5m|ETHUSDT": sleeve(1.0), "a(1)|time_5m|DOGEUSDT": sleeve(1.0, wealth=0.9)}


# --------------------------------------------------------------------------
# net targets
# --------------------------------------------------------------------------

def test_opposed_sleeves_net_to_zero_and_no_order():
    state = make_state({"a(1)|time_5m|BTCUSDT": sleeve(1.0, wealth=1.05), "b(2)|time_5m|BTCUSDT": sleeve(-1.0, wealth=1.05)})
    t = orders.net_targets(state, 1000.0, PRICES)
    assert t["BTCUSDT"].notional == 0.0 and t["BTCUSDT"].quantity == 0.0
    assert (t["BTCUSDT"].sleeves, t["BTCUSDT"].sleeves_in) == (2, 2)
    plan = orders.build_plan("bk", t, FakeAccount(USDT=1000), FILTERS, PRICES)
    assert plan.orders == [] and plan.residuals == []


def test_sleeves_trading_against_each_other_at_one_open_net_to_no_order():
    """One sleeve sells while another buys the same coin: the paper ledger
    books two fills, the account needs none."""
    before = make_state({"a(1)|time_5m|BTCUSDT": sleeve(1.0), "b(2)|time_5m|BTCUSDT": sleeve(0.0)})
    after = make_state({"a(1)|time_5m|BTCUSDT": sleeve(0.0), "b(2)|time_5m|BTCUSDT": sleeve(1.0)})
    tb, ta = orders.net_targets(before, 1000.0, PRICES), orders.net_targets(after, 1000.0, PRICES)
    assert tb["BTCUSDT"].notional == ta["BTCUSDT"].notional == 500.0
    held = orders.round_down(tb["BTCUSDT"].quantity, FILTERS["BTCUSDT"].step)
    plan = orders.build_plan("bk", ta, FakeAccount(BTC=held, USDT=500), FILTERS, PRICES)
    assert plan.orders == []


def test_three_sleeves_net_correctly():
    state = make_state({"a(1)|time_5m|BTCUSDT": sleeve(1.0, wealth=1.2, last_ts=T0),
                        "b(2)|time_1h|BTCUSDT": sleeve(1.0, wealth=0.9, last_ts=T0 - 300_000),
                        "c(3)|time_4h|x|BTCUSDT": sleeve(0.0, wealth=1.5, last_ts=T0 - 600_000),
                        "a(1)|time_5m|ETHUSDT": sleeve(1.0)})
    t = orders.net_targets(state, 1000.0, PRICES)            # 250 a sleeve
    assert t["BTCUSDT"].notional == pytest.approx(250 * 1.2 + 250 * 0.9, rel=1e-12)
    assert t["BTCUSDT"].quantity == pytest.approx(525.0 / 60000.0, rel=1e-12)
    assert (t["BTCUSDT"].sleeves, t["BTCUSDT"].sleeves_in, t["BTCUSDT"].decision_ts) == (3, 2, T0)
    assert t["ETHUSDT"].notional == pytest.approx(250.0) and t["ETHUSDT"].quantity == pytest.approx(0.125)
    assert list(t) == ["BTCUSDT", "ETHUSDT"]


def test_net_targets_need_sleeves_and_prices():
    with pytest.raises(ValueError, match="no sleeve"):
        orders.net_targets({"sleeves": {}}, 1000.0, PRICES)
    with pytest.raises(ValueError, match="no usable price for XRPUSDT"):
        orders.net_targets(make_state({"a(1)|time_5m|XRPUSDT": sleeve(1.0)}), 1000.0, PRICES)


# --------------------------------------------------------------------------
# venue rules
# --------------------------------------------------------------------------

def test_round_down_uses_decimal_and_never_rounds_up():
    assert math.floor(0.3 / 0.1) == 2                         # the float drift this guards against
    assert orders.round_down(0.3, "0.1") == Decimal("0.3")
    assert orders.round_down(0.7, 0.1) == Decimal("0.7")
    assert orders.round_down(Decimal("1.23456789"), "0.00100000") == Decimal("1.234")
    assert orders.round_down("0.00001999", "0.00001000") == Decimal("0.00001")
    assert orders.round_down(123.9, "1.00000000") == Decimal("123")
    assert orders.round_down(0.05, "0.1") == 0
    assert orders.round_down(-1.0, "0.1") == 0
    assert orders.round_down(1.2345, "0") == Decimal("1.2345")   # the venue sets no step
    rng = np.random.default_rng(7)
    for step in ("0.1", "0.00001000", "1.00000000", "0.00010000"):
        for x in rng.uniform(0, 50, 200):
            q = orders.round_down(float(x), step)
            assert q <= Decimal(repr(float(x))) and Decimal(repr(float(x))) - q < Decimal(step)
            assert q % Decimal(step) == 0


def test_parse_filters_reads_lot_notional_and_tick():
    btc, doge = FILTERS["BTCUSDT"], FILTERS["DOGEUSDT"]
    assert (btc.base, btc.quote, btc.status) == ("BTC", "USDT", "TRADING")
    assert (btc.step, btc.min_qty, btc.min_notional, btc.tick) == (Decimal("0.00001"), Decimal("0.00001"), Decimal("5"), Decimal("0.01"))
    assert (doge.step, doge.min_notional, doge.tick) == (Decimal("1"), Decimal("1"), Decimal("0.00001"))   # MIN_NOTIONAL, the older name
    with pytest.raises(ValueError, match="LOT_SIZE"):
        orders.parse_filters({"symbols": [{"symbol": "X", "baseAsset": "X", "quoteAsset": "USDT", "filters": []}]})


def test_clears_min_notional():
    f = FILTERS["BTCUSDT"]
    assert orders.clears_min_notional("0.00009", 60000.0, f)          # 5.40
    assert not orders.clears_min_notional("0.00008", 60000.0, f)      # 4.80
    assert orders.clears_min_notional(Decimal("0.0001"), 50000.0, f)  # exactly 5


def test_fetch_filters_caches_under_the_given_path(tmp_path):
    calls: list[str] = []

    def get(url: str):
        calls.append(url)
        asked = json.loads(urllib.parse.unquote(url.split("symbols=")[1]))
        return {"symbols": [s for s in EXCHANGE_INFO["symbols"] if s["symbol"] in asked]}

    cache = tmp_path / "orders" / "exchange_info.json"
    a = orders.fetch_filters(["BTCUSDT", "ETHUSDT"], cache, get=get, now_ms=NOW)
    assert a == {s: FILTERS[s] for s in ("BTCUSDT", "ETHUSDT")} and len(calls) == 1
    assert calls[0].startswith(orders.PUBLIC_API + "/exchangeInfo?symbols=")
    assert orders.fetch_filters(["BTCUSDT"], cache, get=get, now_ms=NOW + 1000) == {"BTCUSDT": FILTERS["BTCUSDT"]}
    assert len(calls) == 1                                           # answered from the cache
    orders.fetch_filters(["BTCUSDT", "DOGEUSDT"], cache, get=get, now_ms=NOW + 2000)
    assert len(calls) == 2 and "DOGEUSDT" in urllib.parse.unquote(calls[1]) and "BTCUSDT" not in urllib.parse.unquote(calls[1])
    orders.fetch_filters(["BTCUSDT"], cache, max_age_s=60, get=get, now_ms=NOW + 61_000)
    assert len(calls) == 3                                           # too old: asked again
    orders.fetch_filters(["BTCUSDT"], cache, refresh=True, get=get, now_ms=NOW + 61_000)
    assert len(calls) == 4
    assert not list(tmp_path.rglob("*.tmp"))


def test_fetch_prices_and_public_host_only():
    def get(url: str):
        assert url.startswith(orders.PUBLIC_API + "/ticker/price?symbols=")
        return [{"symbol": "BTCUSDT", "price": "60290.68000000"}, {"symbol": "DOGEUSDT", "price": "0.05628000"}]

    assert orders.fetch_prices(["BTCUSDT", "DOGEUSDT"], get=get) == {"BTCUSDT": 60290.68, "DOGEUSDT": 0.05628}
    with pytest.raises(orders.Refused, match="public data comes from"):
        orders._get_json("https://api.binance.com/api/v3/order")


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------

def test_gap_under_min_notional_is_skipped_and_reported_not_rounded_up():
    plan = orders.build_plan("bk", {"BTCUSDT": target("BTCUSDT", 3.0)}, FakeAccount(USDT=1000), FILTERS, PRICES)
    assert plan.orders == []
    (r,) = plan.residuals
    assert (r.symbol, r.side) == ("BTCUSDT", "BUY") and "minimum notional" in r.reason
    assert r.quantity == Decimal("0.00005") and r.notional == pytest.approx(3.0)
    # 5 USDT of BTC is 0.0000833..: rounded down it is 0.00008 = 4.80, under the minimum. It is not made 0.00009.
    plan = orders.build_plan("bk", {"BTCUSDT": target("BTCUSDT", 5.0)}, FakeAccount(USDT=1000), FILTERS, PRICES)
    assert plan.orders == [] and "minimum notional" in plan.residuals[0].reason
    # a sell of dust is skipped the same way
    plan = orders.build_plan("bk", {"BTCUSDT": target("BTCUSDT", 0.0)}, FakeAccount(BTC="0.00004", USDT=0), FILTERS, PRICES)
    assert plan.orders == [] and plan.residuals[0].side == "SELL" and plan.residuals[0].quantity == Decimal("0.00004")
    # under the lot step
    plan = orders.build_plan("bk", {"DOGEUSDT": target("DOGEUSDT", 0.03)}, FakeAccount(USDT=10), FILTERS, PRICES)
    assert plan.orders == [] and "lot step" in plan.residuals[0].reason


def test_orders_are_whole_steps_with_estimates():
    plan = orders.build_plan("bk", {"BTCUSDT": target("BTCUSDT", 525.0)}, FakeAccount(USDT=1000), FILTERS, PRICES)
    (o,) = plan.orders
    assert (o.symbol, o.side, o.quantity) == ("BTCUSDT", "BUY", Decimal("0.00875"))
    assert o.est_price == 60000.0 and o.est_notional == pytest.approx(525.0)
    assert (o.base, o.quote, o.book_id, o.decision_ts) == ("BTC", "USDT", "bk", T0)
    assert o.client_order_id == orders.client_order_id("bk", T0, "BTCUSDT", "BUY") and "net target 525.00" in o.reason


def test_sells_come_before_buys_and_fund_them():
    targets = {"BTCUSDT": target("BTCUSDT", 600.0), "DOGEUSDT": target("DOGEUSDT", 100.0), "ETHUSDT": target("ETHUSDT", 1000.0)}
    plan = orders.build_plan("bk", targets, FakeAccount(ETH=1.0, USDT=0), FILTERS, PRICES, fee_rate=0.001)
    assert [(o.side, o.symbol) for o in plan.orders] == [("SELL", "ETHUSDT"), ("BUY", "BTCUSDT"), ("BUY", "DOGEUSDT")]
    sides = [o.side for o in plan.orders]
    assert sides == sorted(sides, reverse=True)                       # every SELL before any BUY
    assert plan.orders[0].quantity == Decimal("0.5") and plan.notes == []   # 999 of proceeds covers 700 of buys


def test_cash_shortfall_scales_buys_pro_rata_and_says_so():
    targets = {"BTCUSDT": target("BTCUSDT", 600.0), "ETHUSDT": target("ETHUSDT", 300.0)}
    plan = orders.build_plan("bk", targets, FakeAccount(USDT=300), FILTERS, PRICES)
    by = {o.symbol: o for o in plan.orders}
    assert by["BTCUSDT"].quantity == Decimal("0.00333") and by["ETHUSDT"].quantity == Decimal("0.05")
    assert sum(o.est_notional for o in plan.orders) <= 300.0
    assert by["BTCUSDT"].est_notional / 600.0 == pytest.approx(1 / 3, abs=0.002)
    assert by["ETHUSDT"].est_notional / 300.0 == pytest.approx(1 / 3, abs=0.002)
    assert len(plan.notes) == 1 and "cash shortfall" in plan.notes[0] and "33.3%" in plan.notes[0]
    assert all("scaled to 33.3%" in o.reason for o in plan.orders)
    cut = {r.symbol: r for r in plan.residuals}
    assert cut["BTCUSDT"].quantity == Decimal("0.01") - Decimal("0.00333") and "cash shortfall" in cut["BTCUSDT"].reason


def test_cash_shortfall_counts_sale_proceeds_after_the_fee_and_the_buffer():
    targets = {"BTCUSDT": target("BTCUSDT", 1200.0), "ETHUSDT": target("ETHUSDT", 0.0)}
    acct = FakeAccount(ETH="0.5", USDT=100)                           # the sale brings 1000 less 1% = 990
    plan = orders.build_plan("bk", targets, acct, FILTERS, PRICES, fee_rate=0.01)
    assert [o.side for o in plan.orders] == ["SELL", "BUY"]
    assert plan.orders[1].est_notional <= 1090.0 and plan.orders[1].quantity == Decimal("0.01816")
    plan = orders.build_plan("bk", targets, acct, FILTERS, PRICES, fee_rate=0.01, cash_buffer=0.1)
    assert plan.orders[1].est_notional <= 981.0 and plan.orders[1].quantity == Decimal("0.01635")


def test_a_buy_scaled_under_the_minimum_is_dropped_and_no_cash_means_no_buy():
    targets = {"BTCUSDT": target("BTCUSDT", 600.0), "DOGEUSDT": target("DOGEUSDT", 6.0)}
    plan = orders.build_plan("bk", targets, FakeAccount(USDT=6), FILTERS, PRICES)
    assert [(o.symbol, o.quantity) for o in plan.orders] == [("BTCUSDT", Decimal("0.00009"))]
    assert sum(o.est_notional for o in plan.orders) <= 6.0
    assert any(r.symbol == "DOGEUSDT" and "cash shortfall" in r.reason and r.reason.startswith("skipped") for r in plan.residuals)
    plan = orders.build_plan("bk", targets, FakeAccount(), FILTERS, PRICES)
    assert plan.orders == [] and len(plan.residuals) == 2


def test_never_sells_more_than_is_held_and_never_overspends():
    rng = np.random.default_rng(3)
    for _ in range(300):
        held = {"BTC": Decimal(repr(round(float(rng.uniform(0, 0.05)), 9))), "ETH": Decimal(repr(round(float(rng.uniform(0, 2)), 7))),
                "DOGE": Decimal(repr(round(float(rng.uniform(0, 5000)), 3))), "USDT": Decimal(repr(round(float(rng.uniform(0, 500)), 2)))}
        targets = {s: target(s, float(rng.choice([0.0, rng.uniform(0, 800)]))) for s in PRICES}
        plan = orders.build_plan("bk", targets, FakeAccount(**held), FILTERS, PRICES, fee_rate=0.001)
        proceeds = Decimal(0)
        for o in plan.orders:
            f = FILTERS[o.symbol]
            assert o.quantity > 0 and o.quantity % f.step == 0
            assert o.quantity * Decimal(repr(o.est_price)) >= f.min_notional
            if o.side == "SELL":
                assert o.quantity <= held[f.base]
                proceeds += o.quantity * Decimal(repr(o.est_price)) * (1 - Decimal("0.001"))
        spent = sum((o.quantity * Decimal(repr(o.est_price)) for o in plan.orders if o.side == "BUY"), Decimal(0))
        assert spent <= held["USDT"] + proceeds


def test_a_short_net_target_is_refused_on_spot():
    state = make_state({"a(1)|time_5m|BTCUSDT": sleeve(-1.0)})
    with pytest.raises(orders.Refused, match="long or cash"):
        orders.plan_book("bk", state, 1000.0, FakeAccount(USDT=1000), FILTERS, PRICES, NOW, guards())


def test_a_coin_without_rules_or_price_is_reported_not_ordered():
    t = {"XRPUSDT": orders.Target("XRPUSDT", 100.0, 100.0, 1.0, 1, 1, T0), "BTCUSDT": target("BTCUSDT", 100.0)}
    plan = orders.build_plan("bk", t, FakeAccount(USDT=1000), FILTERS, {"XRPUSDT": 1.0})
    assert plan.orders == [] and sorted(r.symbol for r in plan.residuals) == ["BTCUSDT", "XRPUSDT"]
    assert all("nothing planned" in r.reason for r in plan.residuals)


# --------------------------------------------------------------------------
# client order ids
# --------------------------------------------------------------------------

def test_client_order_ids_are_deterministic_distinct_and_fit_the_venue():
    a = orders.client_order_id("live_demo_v1", T0, "BTCUSDT", "BUY")
    assert a == orders.client_order_id("live_demo_v1", T0, "BTCUSDT", "BUY")
    others = {orders.client_order_id("live_demo_v1", T0 + 300_000, "BTCUSDT", "BUY"),
              orders.client_order_id("live_demo_v1", T0, "ETHUSDT", "BUY"),
              orders.client_order_id("live_demo_v1", T0, "BTCUSDT", "SELL"),
              orders.client_order_id("live_demo_v2", T0, "BTCUSDT", "BUY"),
              orders.client_order_id("live_demo_v1", T0, "BTCUSDT", "BUY", tag="kill")}
    assert len(others) == 5 and a not in others
    for book in ("b", "live_demo_v1", "a book / with spaces & signs: " + "x" * 200):
        for side in ("BUY", "SELL"):
            cid = orders.client_order_id(book, T0, "1000SATSUSDT", side)
            assert len(cid) <= 36 and re.fullmatch(r"[A-Za-z0-9_-]{1,36}", cid)
    with pytest.raises(ValueError):
        orders.client_order_id("b", T0, "BTCUSDT", "HOLD")


# --------------------------------------------------------------------------
# guards
# --------------------------------------------------------------------------

def test_guard_capital_limit():
    state, acct = make_state(dict(FOUR)), FakeAccount(USDT=5000)
    with pytest.raises(orders.Refused, match="over the book's limit of 1,000.00"):
        orders.plan_book("bk", state, 1000.01, acct, FILTERS, PRICES, NOW, guards(limit=1000.0))
    assert orders.plan_book("bk", state, 1000.0, acct, FILTERS, PRICES, NOW, guards(limit=1000.0)).orders
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(orders.Refused, match="capital must be a positive number"):
            orders.plan_book("bk", state, bad, acct, FILTERS, PRICES, NOW, guards())


def test_guard_stale_state():
    acct = FakeAccount(USDT=5000)
    old = make_state(dict(FOUR), updated_ms=NOW - 901_000)
    with pytest.raises(orders.Refused, match=r"last tick is 901s old \(limit 900s\): no order on stale bars"):
        orders.plan_book("bk", old, 1000.0, acct, FILTERS, PRICES, NOW, guards(max_age=900.0))
    fresh = make_state(dict(FOUR), updated_ms=NOW - 899_000)
    fresh["sleeves"] = {k: sleeve(1.0, last_ts=NOW - 899_000 - 1) for k in FOUR}
    assert orders.plan_book("bk", fresh, 1000.0, acct, FILTERS, PRICES, NOW, guards(max_age=900.0)).orders
    no_clock = {"sleeves": dict(FOUR)}
    with pytest.raises(orders.Refused, match="no tick time"):
        orders.plan_book("bk", no_clock, 1000.0, acct, FILTERS, PRICES, NOW, guards())


def test_guard_stale_sleeve_bars():
    """The tick is recent but one series stopped: a 5-minute sleeve whose last
    bar closed three hours ago has missed bars that closed long ago."""
    sleeves = dict(FOUR)
    sleeves["a(1)|time_5m|ETHUSDT"] = sleeve(1.0, last_ts=T0 - 3 * 3_600_000)
    with pytest.raises(orders.Refused, match=r"1 sleeves have not taken in a bar .*a\(1\)\|time_5m\|ETHUSDT"):
        orders.plan_book("bk", make_state(sleeves), 1000.0, FakeAccount(USDT=5000), FILTERS, PRICES, NOW, guards())
    sleeves["a(1)|time_5m|ETHUSDT"] = sleeve(1.0, last_ts=T0 - 3 * 3_600_000)
    sleeves["x(1)|time_4h|ETHUSDT"] = sleeves.pop("a(1)|time_5m|ETHUSDT")        # the same stamp on a 4h sleeve is current
    assert orders.plan_book("bk", make_state(sleeves), 1000.0, FakeAccount(USDT=5000), FILTERS, PRICES, NOW, guards()).orders


def test_guard_other_book_version():
    state = make_state(dict(FOUR))
    with pytest.raises(orders.Refused, match="another version"):
        orders.plan_book("bk", state, 1000.0, FakeAccount(USDT=5000), FILTERS, PRICES, NOW, guards(), book_sha256="def")
    assert orders.plan_book("bk", state, 1000.0, FakeAccount(USDT=5000), FILTERS, PRICES, NOW, guards(), book_sha256="abc").orders


def test_guard_kill_switch_turns_the_plan_into_sell_everything(tmp_path):
    kill = tmp_path / "orders_kill.json"
    acct = FakeAccount(BTC="0.123456789", ETH="0.0009", DOGE="250.9", USDT=100)
    state = make_state(dict(FOUR), updated_ms=NOW - 10 * 86_400_000)             # stale, and the capital is over the limit
    args = ("bk", state, 50_000.0, acct, FILTERS, PRICES, NOW, guards(limit=1000.0, kill=kill))
    with pytest.raises(orders.Refused):
        orders.plan_book(*args)                                                  # no kill file: the guards refuse
    kill.write_text("{}", encoding="utf-8")
    assert orders.kill_switch_on(kill) and not orders.kill_switch_on(None)
    plan = orders.plan_book(*args, instruments=["BTCUSDT", "ETHUSDT", "DOGEUSDT", "XRPUSDT"])
    assert plan.mode == "kill" and "KILL SWITCH" in plan.notes[0]
    assert [(o.side, o.symbol, o.quantity) for o in plan.orders] == [
        ("SELL", "BTCUSDT", Decimal("0.12345")), ("SELL", "DOGEUSDT", Decimal("250"))]
    assert all("kill switch" in o.reason for o in plan.orders)
    assert [(r.symbol, r.side) for r in plan.residuals if r.side] == [("ETHUSDT", "SELL")]   # 1.80 of dust cannot be sold
    minute = NOW - NOW % 60_000
    assert plan.orders[0].client_order_id == orders.client_order_id("bk", minute, "BTCUSDT", "SELL", tag="kill")
    kill.unlink()
    with pytest.raises(orders.Refused):
        orders.plan_book(*args)


def test_guard_journaled_order_is_not_planned_again(tmp_path):
    journal = orders.Journal(tmp_path / "orders_journal.jsonl")
    state, acct = make_state(dict(FOUR)), FakeAccount(USDT=5000)
    first = orders.plan_book("bk", state, 1000.0, acct, FILTERS, PRICES, NOW, guards(), journal)
    assert len(first.orders) == 3
    btc = next(o for o in first.orders if o.symbol == "BTCUSDT")
    journal.append({"client_order_id": btc.client_order_id, "book": "bk", "status": "sent"})
    again = orders.plan_book("bk", state, 1000.0, acct, FILTERS, PRICES, NOW, guards(), journal)
    assert sorted(o.symbol for o in again.orders) == ["DOGEUSDT", "ETHUSDT"]
    (r,) = [r for r in again.residuals if r.symbol == "BTCUSDT"]
    assert "already journaled" in r.reason and btc.client_order_id in r.reason


def test_journal_stops_a_resend_across_a_restart(tmp_path, monkeypatch):
    """The order went out, the process died before the account showed the
    fill. After the restart the same decision gives the same id, the journal
    knows it, and nothing is planned. A later decision bar is a new order."""
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    path = tmp_path / "orders_journal.jsonl"
    state, acct = make_state(dict(FOUR)), FakeAccount(USDT=5000)      # an account that never shows the fill
    sent: list[str] = []

    def dying_transport(method, url, headers):
        sent.append(url)
        raise ConnectionError("the line dropped after the request left")

    plan = orders.plan_book("bk", state, 1000.0, acct, FILTERS, PRICES, NOW, guards(), orders.Journal(path))
    with pytest.raises(orders.OutcomeUnknown, match="line dropped"):
        orders.SpotTestnet(path, transport=dying_transport).execute(plan.orders)
    assert len(sent) == 1 and [r["status"] for r in orders.Journal(path).rows()] == ["sent", "unknown"]

    restarted = orders.Journal(path)                                   # a new process reads the same file
    again = orders.plan_book("bk", state, 1000.0, acct, FILTERS, PRICES, NOW + 5000, guards(), restarted)
    first_id = plan.orders[0].client_order_id
    assert first_id not in {o.client_order_id for o in again.orders} and len(again.orders) == len(plan.orders) - 1
    assert any(first_id in r.reason for r in again.residuals)
    orders.SpotTestnet(path, transport=dying_transport).execute([plan.orders[0]])
    assert len(sent) == 1                                              # the executor itself will not resend it either

    later = make_state({k: sleeve(v["target"], v["wealth"], last_ts=T0 + 300_000) for k, v in FOUR.items()}, updated_ms=NOW + 300_000)
    nxt = orders.plan_book("bk", later, 1000.0, acct, FILTERS, PRICES, NOW + 300_000, guards(), restarted)
    assert len(nxt.orders) == len(plan.orders) and not {o.client_order_id for o in nxt.orders} & restarted.ids()


# --------------------------------------------------------------------------
# reconciliation
# --------------------------------------------------------------------------

def test_reconcile_reports_gaps_over_the_tolerance():
    rows = [{"client_order_id": "1", "book": "bk", "side": "BUY", "base": "BTC", "quote": "USDT", "executed_qty": "0.01", "fees": {"BTC": "0.00001"}},
            {"client_order_id": "2", "book": "bk", "side": "SELL", "base": "BTC", "quote": "USDT", "executed_qty": "0.004", "fees": {"USDT": "0.24"}},
            {"client_order_id": "3", "book": "bk", "side": "BUY", "base": "DOGE", "quote": "USDT", "executed_qty": "100", "fees": {"BNB": "0.001"}},
            {"client_order_id": "4", "book": "other", "side": "BUY", "base": "BTC", "quote": "USDT", "executed_qty": "5", "fees": {}},
            {"client_order_id": "5", "book": "bk", "side": "BUY", "base": "ETH", "quote": "USDT", "status": "sent"}]
    exp = orders.expected_holdings(rows, "bk")
    assert exp == {"BTC": Decimal("0.00599"), "DOGE": Decimal("100"), "BNB": Decimal("-0.001")}
    assert orders.expected_holdings(rows)["BTC"] == Decimal("5.00599")
    same = {"BTC": Decimal("0.00599"), "DOGE": 100.0, "USDT": 12.0}
    assert orders.reconcile(exp, same, FILTERS, PRICES) == []
    off = {"BTC": Decimal("0.00499"), "DOGE": Decimal("110"), "ETH": Decimal("1")}
    diffs = {d.asset: d for d in orders.reconcile(exp, off, FILTERS, PRICES, tolerance=1.0)}
    assert sorted(diffs) == ["BTC", "ETH"]                             # 10 DOGE is 0.50: under the tolerance
    assert (diffs["BTC"].expected, diffs["BTC"].actual) == (Decimal("0.00599"), Decimal("0.00499"))
    assert diffs["BTC"].notional == pytest.approx(60.0) and diffs["ETH"].notional == pytest.approx(2000.0)
    assert sorted(d.asset for d in orders.reconcile(exp, off, FILTERS, PRICES, tolerance=0.1)) == ["BTC", "DOGE", "ETH"]
    unpriced = orders.reconcile(exp, off, FILTERS, {"BTCUSDT": 60000.0, "ETHUSDT": 2000.0}, tolerance=1e9)
    assert [d.asset for d in unpriced] == ["DOGE"] and math.isnan(unpriced[0].notional)


# --------------------------------------------------------------------------
# DryRun
# --------------------------------------------------------------------------

def test_dry_run_end_to_end(tmp_path):
    acct_path, journal_path = tmp_path / "orders_dry_account.json", tmp_path / "orders_journal.jsonl"
    kill = tmp_path / "orders_kill.json"
    fee = 0.001

    def open_account() -> orders.DryRun:                              # as a new process would
        return orders.DryRun(acct_path, journal_path, fee, funding={"USDT": 1000})

    def plan(state, account, now=NOW):
        return orders.plan_book("bk", state, 1000.0, account, FILTERS, PRICES, now, guards(kill=kill),
                                account.journal, fee_rate=fee)

    state = make_state(dict(FOUR))                                     # 250 a sleeve: BTC 525, ETH 250, DOGE 225
    acct = open_account()
    assert acct.balances() == {"USDT": Decimal("1000")} and not acct_path.exists()
    p1 = plan(state, acct)
    assert [(o.side, o.symbol, o.quantity) for o in p1.orders] == [
        ("BUY", "BTCUSDT", Decimal("0.00875")), ("BUY", "DOGEUSDT", Decimal("4500")), ("BUY", "ETHUSDT", Decimal("0.125"))]
    fills = acct.execute(p1.orders)
    assert [r["status"] for r in fills] == ["filled"] * 3
    bal = acct.balances()
    assert bal["BTC"] == Decimal("0.00875") * Decimal("0.999") and bal["ETH"] == Decimal("0.125") * Decimal("0.999")
    assert bal["DOGE"] == Decimal("4495.5") and bal["USDT"] == Decimal("0")       # 525 + 225 + 250 spent
    doc = json.loads(acct_path.read_text(encoding="utf-8"))
    assert doc["funded"] == {"USDT": "1000"} and doc["balances"]["DOGE"] == "4495.5"
    assert len(orders.Journal(journal_path).rows()) == 3

    acct = open_account()                                              # restart, nothing changed in the book
    assert acct.balances() == bal
    p2 = plan(state, acct, NOW + 20_000)
    assert p2.orders == []
    assert orders.build_plan("bk", p2.targets, acct, FILTERS, PRICES).orders == []   # and not only thanks to the journal
    assert [r["status"] for r in acct.execute(p1.orders)] == ["duplicate"] * 3
    assert acct.balances() == bal and len(orders.Journal(journal_path).rows()) == 3
    assert orders.reconcile(orders.expected_holdings(acct.journal.rows(), "bk"), acct.balances(), FILTERS, PRICES, 0.01) == []

    sleeves = {k: sleeve(v["target"], v["wealth"], last_ts=T0 + 300_000) for k, v in FOUR.items()}
    sleeves["b(2)|time_1h|BTCUSDT"] = sleeve(0.0, wealth=1.1, last_ts=T0 + 300_000)   # one BTC sleeve goes to cash
    p3 = plan(make_state(sleeves, updated_ms=NOW + 300_000), acct, NOW + 300_000)
    (o,) = p3.orders                                                   # target 250 = 0.0041666 BTC; holding 0.00874125
    assert (o.side, o.symbol, o.quantity) == ("SELL", "BTCUSDT", Decimal("0.00457"))
    acct.execute(p3.orders)
    assert acct.balances()["BTC"] == Decimal("0.00874125") - Decimal("0.00457")
    assert acct.balances()["USDT"] == Decimal("0.00457") * 60000 * Decimal("0.999")

    kill.write_text("stop", encoding="utf-8")
    acct = open_account()
    p4 = plan(make_state(sleeves, updated_ms=NOW + 300_000), acct, NOW + 400_000)
    assert p4.mode == "kill" and [o.side for o in p4.orders] == ["SELL"] * 3
    acct.execute(p4.orders)
    left = open_account().balances()
    assert left["BTC"] < FILTERS["BTCUSDT"].step and left["ETH"] < FILTERS["ETHUSDT"].step and left["DOGE"] < 1
    assert plan(make_state(sleeves), open_account(), NOW + 400_000).orders == []       # flat: nothing more to sell
    assert orders.reconcile(orders.expected_holdings(orders.Journal(journal_path).rows(), "bk"), left, FILTERS, PRICES, 0.01) == []
    assert not list(tmp_path.rglob("*.tmp"))


def test_dry_run_rejects_what_the_account_cannot_cover(tmp_path):
    acct = orders.DryRun(tmp_path / "a.json", tmp_path / "j.jsonl", 0.001, funding={"USDT": 10})
    buy = orders.Order("BTCUSDT", "BUY", Decimal("0.001"), 60000.0, 60.0, "id-buy", "t", "BTC", "USDT", "bk", T0)
    sell = orders.Order("BTCUSDT", "SELL", Decimal("0.001"), 60000.0, 60.0, "id-sell", "t", "BTC", "USDT", "bk", T0)
    assert [r["status"] for r in acct.execute([sell, buy])] == ["rejected", "rejected"]
    assert acct.balances() == {"USDT": Decimal("10")} and not (tmp_path / "a.json").exists()
    with pytest.raises(ValueError):
        orders.DryRun(tmp_path / "a.json", tmp_path / "j.jsonl", 1.5)


# --------------------------------------------------------------------------
# SpotTestnet
# --------------------------------------------------------------------------

def an_order(side: str = "BUY", qty: str = "0.005", ts: int = T0) -> orders.Order:
    return orders.Order("BTCUSDT", side, Decimal(qty), 60000.0, float(Decimal(qty) * 60000), orders.client_order_id("bk", ts, "BTCUSDT", side),
                        "test", "BTC", "USDT", "bk", ts)


def test_sign_matches_the_worked_example_in_the_binance_documentation():
    """The HMAC example of the SIGNED endpoint section of rest-api.md in
    binance/binance-spot-api-docs: its secret, its query string, its signature."""
    secret = "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j"
    query = "symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1&recvWindow=5000&timestamp=1499827319559"
    assert orders.sign(query, secret) == "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"


def test_spot_testnet_refuses_without_keys(tmp_path, monkeypatch):
    monkeypatch.delenv(orders.KEY_ENV, raising=False)
    monkeypatch.delenv(orders.SECRET_ENV, raising=False)
    with pytest.raises(orders.Refused, match="BINANCE_TESTNET_KEY and BINANCE_TESTNET_SECRET"):
        orders.SpotTestnet(tmp_path / "j.jsonl")
    monkeypatch.setenv(orders.KEY_ENV, "only-the-key")
    with pytest.raises(orders.Refused):
        orders.SpotTestnet(tmp_path / "j.jsonl")
    monkeypatch.delenv(orders.KEY_ENV)
    monkeypatch.setenv(orders.SECRET_ENV, "only-the-secret")
    with pytest.raises(orders.Refused):
        orders.SpotTestnet(tmp_path / "j.jsonl")


def test_spot_testnet_refuses_any_other_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    for url in ("https://api.binance.com", "https://api1.binance.com", "http://testnet.binance.vision",
                "https://testnet.binance.vision.example.com", "https://testnet.binance.vision/api", ""):
        with pytest.raises(orders.Refused, match="testnet.binance.vision only"):
            orders.SpotTestnet(tmp_path / "j.jsonl", base_url=url)
    assert orders.SpotTestnet(tmp_path / "j.jsonl", base_url="https://testnet.binance.vision/")
    with pytest.raises(orders.Refused, match="only https://testnet.binance.vision is allowed"):
        orders._testnet_transport("POST", "https://api.binance.com/api/v3/order?symbol=BTCUSDT", {})
    with pytest.raises(orders.Refused):
        orders._testnet_transport("POST", "https://testnet.binance.vision.example.com/api/v3/order", {})


def test_spot_testnet_signed_request_shape_and_journal(tmp_path, monkeypatch):
    key, secret = "test-key-0123", "test-secret-abcdef"
    monkeypatch.setenv(orders.KEY_ENV, key)
    monkeypatch.setenv(orders.SECRET_ENV, secret)
    calls: list[tuple] = []
    order = an_order()

    def transport(method, url, headers):
        calls.append((method, url, headers))
        if "/api/v3/account" in url:
            return 200, json.dumps({"balances": [{"asset": "BTC", "free": "1.50000000", "locked": "0.00000000"},
                                                 {"asset": "USDT", "free": "10000.00000000", "locked": "0.00000000"},
                                                 {"asset": "XRP", "free": "0.00000000", "locked": "0.00000000"}]}).encode()
        return 200, json.dumps({"symbol": "BTCUSDT", "orderId": 28, "clientOrderId": order.client_order_id, "status": "FILLED",
                                "executedQty": "0.00500000", "cummulativeQuoteQty": "300.00000000", "type": "MARKET", "side": "BUY",
                                "fills": [{"price": "60000.00000000", "qty": "0.00300000", "commission": "0.00000300", "commissionAsset": "BTC"},
                                          {"price": "60000.00000000", "qty": "0.00200000", "commission": "0.00000200", "commissionAsset": "BTC"}]}).encode()

    ex = orders.SpotTestnet(tmp_path / "orders_journal.jsonl", transport=transport, clock=lambda: 1_700_000_000_123)
    (row,) = ex.execute([order])
    (method, url, headers), = calls
    assert method == "POST" and headers == {"X-MBX-APIKEY": key}
    parts = urllib.parse.urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "testnet.binance.vision", "/api/v3/order")
    signed, sep, signature = parts.query.rpartition("&signature=")
    assert sep and signature == hmac.new(secret.encode(), signed.encode(), hashlib.sha256).hexdigest()
    assert dict(urllib.parse.parse_qsl(signed)) == {
        "symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": "0.005", "newClientOrderId": order.client_order_id,
        "newOrderRespType": "FULL", "recvWindow": "5000", "timestamp": "1700000000123"}
    assert secret not in url and secret not in json.dumps(headers)

    assert (row["status"], row["executed_qty"], row["quote_qty"], row["fees"], row["order_id"]) == ("filled", "0.005", "300", {"BTC": "0.000005"}, 28)
    rows = orders.Journal(tmp_path / "orders_journal.jsonl").rows()
    assert [r["status"] for r in rows] == ["sent", "filled"] and {r["client_order_id"] for r in rows} == {order.client_order_id}
    assert secret not in (tmp_path / "orders_journal.jsonl").read_text(encoding="utf-8")
    assert orders.expected_holdings(rows, "bk") == {"BTC": Decimal("0.004995")}

    assert ex.execute([order]) == [{"client_order_id": order.client_order_id, "symbol": "BTCUSDT", "side": "BUY", "status": "duplicate"}]
    assert len(calls) == 1                                             # a journaled id is never sent again

    assert ex.balances() == {"BTC": Decimal("1.5"), "USDT": Decimal("10000")}
    method, url, headers = calls[-1]
    parts = urllib.parse.urlsplit(url)
    signed, _, signature = parts.query.rpartition("&signature=")
    assert method == "GET" and parts.path == "/api/v3/account" and headers == {"X-MBX-APIKEY": key}
    assert signed == "recvWindow=5000&timestamp=1700000000123" and signature == orders.sign(signed, secret)


def test_spot_testnet_journals_a_rejection(tmp_path, monkeypatch):
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    ex = orders.SpotTestnet(tmp_path / "j.jsonl", transport=lambda m, u, h: (400, b'{"code":-2010,"msg":"Account has insufficient balance for requested action."}'))
    (row,) = ex.execute([an_order("SELL")])
    assert row["status"] == "rejected" and row["http_status"] == 400 and "-2010" in row["error"] and "executed_qty" not in row
    assert [r["status"] for r in ex.journal.rows()] == ["sent", "rejected"]
    assert orders.expected_holdings(ex.journal.rows(), "bk") == {}
    ex = orders.SpotTestnet(tmp_path / "j2.jsonl", transport=lambda m, u, h: (200, b"<html>not json</html>"))
    with pytest.raises(orders.OutcomeUnknown, match="unreadable answer"):   # taken by the venue, answer unreadable: the pass stops
        ex.execute([an_order("BUY"), an_order("SELL")])
    assert [r["status"] for r in ex.journal.rows()] == ["sent", "unknown"]   # and nothing after it was sent
    ex = orders.SpotTestnet(tmp_path / "j3.jsonl", transport=lambda m, u, h: (503, b'{"code":-1007,"msg":"Timeout waiting for response."}'))
    with pytest.raises(orders.OutcomeUnknown, match="-1007"):              # Binance: a 5xx may have executed; never call it rejected
        ex.execute([an_order("BUY")])
    last = ex.journal.rows()[-1]
    assert last["status"] == "unknown" and last["http_status"] == 503 and orders.unresolved(ex.journal) == [last]


# --------------------------------------------------------------------------
# the module's reach, and the command line
# --------------------------------------------------------------------------

def test_the_module_names_no_production_trading_host():
    text = Path(orders.__file__).read_text(encoding="utf-8")
    hosts = set(re.findall(r"https?://([A-Za-z0-9.-]+)", text))
    assert hosts == {"data-api.binance.vision", "testnet.binance.vision"}
    assert "api.binance.com" not in text
    assert orders.TESTNET_URL == "https://testnet.binance.vision"
    assert sorted(set(re.findall(r'"(/api/v3/[A-Za-z]+)"', text))) == ["/api/v3/account", "/api/v3/myTrades", "/api/v3/order"]   # all through _signed


BOOK_YAML = """id: orders_cli_test
market: crypto
side: long_flat
capital: 5000
history_bars: 100
instruments: [BTCUSDT, ETHUSDT]
strategies:
  - {rule: sma_cross, params: {fast: 10, slow: 50}, cadence: time_5m}
"""


@pytest.fixture
def live_book(tmp_path, monkeypatch):
    """A book file and a fresh live state for it under tmp_path, with the two
    public fetches replaced by fixtures."""
    from strategy import paper

    book_path = tmp_path / "book.yaml"
    book_path.write_bytes(BOOK_YAML.encode())
    book = paper.load_book(book_path)
    now = int(time.time() * 1000)
    bar = now - now % 300_000
    spec_id = book["strategies"][0].id
    state = {"sleeves": {f"{spec_id}|BTCUSDT": sleeve(1.0, wealth=1.02, last_ts=bar), f"{spec_id}|ETHUSDT": sleeve(0.0, last_ts=bar)},
             "book_sha256": book["sha256"], "book": str(book_path), "updated_ms": now, "updated_utc": "now"}
    live = tmp_path / "out" / book["id"] / "live"
    live.mkdir(parents=True)
    (live / "state.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(orders, "fetch_filters", lambda symbols, **kw: {s: FILTERS[s] for s in symbols})
    monkeypatch.setattr(orders, "fetch_prices", lambda symbols, **kw: {s: PRICES[s] for s in symbols})
    return book_path, live


def test_cli_plan_prints_and_writes_nothing_without_an_executor(live_book, tmp_path, capsys):
    book_path, live = live_book
    before = (live / "state.json").read_bytes()
    args = ["plan", "--book", str(book_path), "--capital", "1000", "--out", str(tmp_path / "out")]
    assert orders.main(args) == 0
    out = capsys.readouterr().out
    assert "orders that would go out now: 1" in out and "BUY  BTCUSDT" in out and "0.0085" in out   # 510 USDT of BTC
    assert "nothing sent, nothing written" in out and "reconciliation" in out
    assert sorted(p.name for p in live.iterdir()) == ["state.json"] and (live / "state.json").read_bytes() == before

    assert orders.main(args + ["--executor", "dry"]) == 0
    out = capsys.readouterr().out
    assert "dry run: 1 of 1 orders filled" in out
    assert sorted(p.name for p in live.iterdir()) == ["orders_dry_account.json", "orders_journal.jsonl", "state.json"]
    assert (live / "state.json").read_bytes() == before

    assert orders.main(args + ["--executor", "dry"]) == 0             # the same state again: nothing to do
    out = capsys.readouterr().out
    assert "orders that would go out now: 0" in out and "dry run: 0 of 0" in out and "no difference" in out
    assert len(orders.Journal(live / "orders_journal.jsonl").rows()) == 1 and "note: the simulated account" not in out
    assert orders.main(args[:3] + ["--capital", "2000"] + args[5:]) == 0
    assert "note: the simulated account was funded with 1000 USDT, not with the capital asked for" in capsys.readouterr().out


def test_cli_plan_refusals(live_book, tmp_path, capsys):
    book_path, live = live_book
    base = ["plan", "--book", str(book_path), "--out", str(tmp_path / "out")]
    assert orders.main(base + ["--capital", "6000"]) == 3              # the book file says capital: 5000
    assert "REFUSED: capital 6,000.00 is over the book's limit of 5,000.00" in capsys.readouterr().err
    assert orders.main(base + ["--capital", "6000", "--capital-limit", "7000"]) == 0
    capsys.readouterr()
    assert orders.main(base + ["--capital", "1000", "--max-age", "-1"]) == 3
    assert "no order on stale bars" in capsys.readouterr().err
    (live / "orders_kill.json").write_text("{}", encoding="utf-8")
    assert orders.main(base + ["--capital", "1000"]) == 0
    assert "KILL SWITCH" in capsys.readouterr().out
    assert orders.main(["plan", "--book", str(book_path), "--capital", "1000", "--out", str(tmp_path / "nowhere")]) == 2
    assert "no live state" in capsys.readouterr().err


def test_cli_has_no_command_that_sends(live_book, capsys):
    book_path, _ = live_book
    for argv in (["send"], ["testnet"], ["plan", "--book", str(book_path), "--capital", "1000", "--executor", "testnet"],
                 ["plan", "--book", str(book_path), "--capital", "1000", "--executor", "spot"]):
        with pytest.raises(SystemExit):
            orders.main(argv)
    capsys.readouterr()


def test_cli_filters_prints_the_venue_rules(monkeypatch, capsys):
    monkeypatch.setattr(orders, "fetch_filters", lambda symbols, **kw: {s: FILTERS[s] for s in symbols})
    assert orders.main(["filters", "--symbols", "BTCUSDT", "DOGEUSDT"]) == 0
    out = capsys.readouterr().out
    assert "BTCUSDT" in out and "0.00001" in out and "DOGEUSDT" in out and "lot step" in out


def test_read_state_waits_for_the_writer(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"sleeves": {}, "updated_ms": 5}), encoding="utf-8")
    assert orders.read_state(path)["updated_ms"] == 5
    (tmp_path / "state.json.tmp").write_text("half", encoding="utf-8")   # a writer that never finishes
    t = time.time()
    assert orders.read_state(path, wait_s=0.2)["updated_ms"] == 5 and time.time() - t >= 0.2


# --------------------------------------------------------------------------
# recovery: torn journal lines, retries, lookups, the venue clock, a dry account after a crash
# --------------------------------------------------------------------------

def test_a_torn_last_journal_line_is_dropped_and_the_next_row_starts_clean(tmp_path):
    j = orders.Journal(tmp_path / "j.jsonl")
    j.append({"client_order_id": "a", "status": "sent"})
    with open(j.path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"client_order_id": "b", "sta')                      # the power went mid-write: b was never sent
    assert [r["client_order_id"] for r in j.rows()] == ["a"]
    j.append({"client_order_id": "c", "status": "sent"})
    assert [r["client_order_id"] for r in j.rows()] == ["a", "c"]
    assert j.path.read_text(encoding="utf-8").endswith('"sent"}\n') and '"b"' not in j.path.read_text(encoding="utf-8")
    with open(j.path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("not json\n")                                          # a whole bad line is not a crash: it is refused
    with pytest.raises(json.JSONDecodeError):
        j.rows()


def test_a_rejected_order_may_be_planned_again_a_filled_one_never(tmp_path, monkeypatch):
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    answers = iter([(400, b'{"code":-1021,"msg":"Timestamp for this request is outside of the recvWindow."}'),
                    (200, json.dumps({"status": "FILLED", "orderId": 9, "executedQty": "0.005", "cummulativeQuoteQty": "300",
                                      "fills": [{"commission": "0.000005", "commissionAsset": "BTC"}]}).encode())])
    sent = []

    def venue(method, url, headers):
        sent.append(url)
        return next(answers)

    ex = orders.SpotTestnet(tmp_path / "j.jsonl", transport=venue)
    o = an_order("BUY")
    assert ex.execute([o])[0]["status"] == "rejected"
    assert o.client_order_id not in ex.journal.ids()                   # the venue did not execute it: plannable again
    assert ex.execute([o])[0]["status"] == "filled"
    assert o.client_order_id in ex.journal.ids()
    assert ex.execute([o])[0]["status"] == "duplicate" and len(sent) == 2


def _venue_with(orders_by_cid, trades):
    def venue(method, url, headers):
        q = parse_qs(urlsplit(url).query)
        path = urlsplit(url).path
        if path == "/api/v3/order" and method == "GET":
            cid = q["origClientOrderId"][0]
            if cid not in orders_by_cid:
                return 400, b'{"code":-2013,"msg":"Order does not exist."}'
            return 200, json.dumps(orders_by_cid[cid]).encode()
        if path == "/api/v3/myTrades":
            return 200, json.dumps(trades.get(int(q["orderId"][0]), [])).encode()
        raise AssertionError(f"unexpected {method} {path}")
    return venue


def test_an_order_with_no_answer_is_looked_up_by_its_id(tmp_path, monkeypatch):
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    path = tmp_path / "j.jsonl"

    def dropped(method, url, headers):
        raise ConnectionError("the line dropped after the request left")

    filled, lost = an_order("BUY"), an_order("SELL", ts=T0 + 300_000)
    for o in (filled, lost):
        with pytest.raises(orders.OutcomeUnknown):
            orders.SpotTestnet(path, transport=dropped).execute([o])
    j = orders.Journal(path)
    assert {r["client_order_id"] for r in orders.unresolved(j)} == {filled.client_order_id, lost.client_order_id}
    venue = _venue_with({filled.client_order_id: {"status": "FILLED", "orderId": 41, "executedQty": "0.005", "cummulativeQuoteQty": "300.5"}},
                        {41: [{"commission": "0.000003", "commissionAsset": "BTC"}, {"commission": "0.000002", "commissionAsset": "BTC"}]})
    ex = orders.SpotTestnet(path, transport=venue)
    done = {r["client_order_id"]: r for r in orders.resolve_unknown(ex)}
    assert done[filled.client_order_id]["status"] == "filled" and done[filled.client_order_id]["executed_qty"] == "0.005"
    assert done[filled.client_order_id]["fees"] == {"BTC": "0.000005"}
    assert done[lost.client_order_id]["status"] == "not_found" and "executed_qty" not in done[lost.client_order_id]
    assert orders.unresolved(ex.journal) == []
    assert orders.expected_holdings(ex.journal.rows(), "bk") == {"BTC": Decimal("0.004995")}   # the fill counts, its fee too
    assert lost.client_order_id not in ex.journal.ids() and filled.client_order_id in ex.journal.ids()


def test_a_lookup_that_cannot_settle_the_order_stops_the_plan(tmp_path, monkeypatch):
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    path = tmp_path / "j.jsonl"
    o = an_order("BUY")
    with pytest.raises(orders.OutcomeUnknown):
        orders.SpotTestnet(path, transport=lambda m, u, h: (502, b"Bad Gateway")).execute([o])
    ex = orders.SpotTestnet(path, transport=lambda m, u, h: (503, b"busy"))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        orders.resolve_unknown(ex)
    working = _venue_with({o.client_order_id: {"status": "NEW", "orderId": 5, "executedQty": "0"}}, {})
    with pytest.raises(RuntimeError, match="still new"):
        orders.resolve_unknown(orders.SpotTestnet(path, transport=working))
    assert len(orders.unresolved(orders.Journal(path))) == 1        # still open: nothing is planned on a guess
    acct = orders.DryRun(tmp_path / "a.json", orders.Journal(path), 0.001)
    with pytest.raises(orders.Refused, match="cannot look it up"):
        orders.resolve_unknown(acct)


def test_signing_uses_the_venue_clock(tmp_path, monkeypatch):
    """The machine's clock is 6 s behind the venue: the signed timestamp is the venue's, inside a recvWindow of 5 s."""
    monkeypatch.setenv(orders.KEY_ENV, "k")
    monkeypatch.setenv(orders.SECRET_ENV, "s")
    local = {"t": 1_800_000_000_000}
    venue_now = lambda: local["t"] + 6_000
    clock = orders.VenueClock(venue_now=venue_now, local=lambda: local["t"])
    stamps = []

    def venue(method, url, headers):
        stamps.append(int(parse_qs(urlsplit(url).query)["timestamp"][0]))
        return 200, json.dumps({"balances": []}).encode()

    ex = orders.SpotTestnet(tmp_path / "j.jsonl", transport=venue, clock=clock)
    ex.balances()
    local["t"] += 3_600_000                                            # an hour on: measured again
    ex.balances()
    assert [s - venue_now() for s in stamps] == [-3_600_000, 0]
    assert abs(stamps[-1] - venue_now()) < 1_000

    def down():
        raise OSError("no network")

    c2 = orders.VenueClock(venue_now=down, local=lambda: 5)
    assert c2() == 5                                                   # no venue time: the local clock, never a crash


def test_a_dry_account_takes_in_a_fill_journaled_before_a_crash(tmp_path):
    j = orders.Journal(tmp_path / "j.jsonl")
    acct = orders.DryRun(tmp_path / "a.json", j, 0.001, funding={"USDT": 1000})
    acct.execute([an_order("BUY", "0.005")])
    real = orders.DryRun.save
    try:
        orders.DryRun.save = lambda self: (_ for _ in ()).throw(KeyboardInterrupt("crash after the journal row"))
        with pytest.raises(KeyboardInterrupt):
            acct.execute([an_order("BUY", "0.004", ts=T0 + 300_000)])
    finally:
        orders.DryRun.save = real
    again = orders.DryRun(tmp_path / "a.json", orders.Journal(tmp_path / "j.jsonl"), 0.001)
    assert again.balances()["BTC"] == Decimal("0.009") - Decimal("0.009") * Decimal("0.001")
    assert again.balances()["USDT"] == Decimal(1000) - Decimal("540")
    assert orders.DryRun(tmp_path / "a.json", orders.Journal(tmp_path / "j.jsonl"), 0.001).balances() == again.balances()   # once
    assert orders.reconcile(orders.expected_holdings(j.rows(), "bk"), again.balances(), FILTERS, PRICES) == []
