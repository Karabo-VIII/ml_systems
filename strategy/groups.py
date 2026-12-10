"""Rule groups traded as one netted position per coin, in one shared account.

    python -m strategy.groups replay --family trend_ma --lookback long --cadence time_8h \
        --coins BTCUSDT ETHUSDT BNBUSDT --year 2021 --capital 10000 --min-notional 10

A *group* is every declared rule of one family (or of all four trend
families) scaled to the clock lookbacks of one lookback group:

    short   6h, 12h, 1d, 2d, 4d
    mid     8d
    long    16d, 32d, 64d

The longest length of a declared setting is scaled to the lookback, so the
same group means the same clock time at every bar size. A cross rule is also
taken with its fast length at 1/2 and 1/8 of the slow one. A lookback shorter
than four bars is skipped. The group's *share* at a close is the fraction of
its settings that read long there; the position is that share of the coin's
capital (strategy book 2.6 C).

The account is stepped one bar at a time, the way a live system sees it:

    at the open of bar t    if the share decided at the close of bar t-1
                            differs from the share last traded, one order
                            moves the position to  share x W / (1 + fee),
                            W being the coin's capital at this open; a buy
                            of v costs v (1 + fee), a sell of v adds
                            v (1 - fee)
    at the close of bar t   the share is read from the bars closed so far

``reading`` is the live decision: the share from the last ``keep`` closed
bars and nothing else. ``stepped`` calls it at every k-th close of a period
and counts where it differs from one pass over all the history.

The portfolio holds one sub-account per coin inside one cash balance. At each
period boundary (a fortnight in the book) the coins still trading are set
back to equal capital. ``charge_rebalance=False`` does that for free, which
is what a table of averaged per-coin results assumes; ``True`` moves cash
between the sub-accounts and resizes each position with a charged order at
the next open. An order under ``min_notional`` is not sent; it is tried again
at every later open until the gap is large enough. A coin whose bars end
before the period does is sold at its last close and its cash is shared out
at the next boundary. Nothing here sends an order or writes a file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
import time

import numpy as np
import polars as pl

from pipeline.paths import repo_root
from strategy import feed, rules
from strategy.census import declared_settings, load_declaration
from strategy.surface import scale_params

H_MS = 3_600_000
DAY_MS = 86_400_000
DECLARATION = "config/strategy_static_2020.yaml"
FAMILIES = ("trend_ma", "trend_osc", "breakout", "volume")
ALL = "all"
LOOKBACK_MS = {"6h": 6 * H_MS, "12h": 12 * H_MS, "1d": DAY_MS, "2d": 2 * DAY_MS, "4d": 4 * DAY_MS, "8d": 8 * DAY_MS,
               "16d": 16 * DAY_MS, "32d": 32 * DAY_MS, "64d": 64 * DAY_MS}
LOOKBACK_GROUP = {"6h": "short", "12h": "short", "1d": "short", "2d": "short", "4d": "short", "8d": "mid",
                  "16d": "long", "32d": "long", "64d": "long"}
GROUPS = ("short", "mid", "long")
MIN_BARS = 4               # a lookback of fewer bars than this is not a setting
HISTORY_DAYS = 256         # what a live decision keeps: four times the longest lookback
SLOT_DAYS = 14


def _lengths(params: dict) -> dict:
    return {k: v for k, v in params.items() if isinstance(v, int) and not isinstance(v, bool) and k != "seed"}


def group_settings(cadence: str, declaration: str = DECLARATION) -> list[dict]:
    """Every setting of the four trend families at one bar size: the rule, its
    scaled params, the clock lookback and the lookback group."""
    decl, _ = load_declaration(repo_root() / declaration)
    width = feed.WIDTH_MS[cadence]
    out, seen = [], set()
    for name, p0, _ in declared_settings(decl):
        family = rules.RULES[name].family
        if family not in FAMILIES or not _lengths(p0):
            continue
        variants = [p0]
        if {"fast", "slow"} <= set(p0):
            variants += [{**p0, "fast": max(2, p0["slow"] // q)} for q in (2, 8)]
        for look, span in LOOKBACK_MS.items():
            target = span / width
            if target < MIN_BARS:
                continue
            for pv in variants:
                p = scale_params(pv, target / max(_lengths(pv).values()))
                if {"fast", "slow"} <= set(p) and p["fast"] >= p["slow"]:
                    continue
                label = f"{name}({','.join(str(v) for v in p.values())})"
                if label in seen:
                    continue
                seen.add(label)
                out.append({"rule": name, "family": family, "params": p, "lookback": look, "group": LOOKBACK_GROUP[look]})
    return out


def members(settings: list[dict], family: str, group: str) -> list[dict]:
    """The settings of one family (or ``all``) in one lookback group."""
    if family != ALL and family not in FAMILIES:
        raise KeyError(f"family is one of {FAMILIES + (ALL,)}")
    if group not in GROUPS:
        raise KeyError(f"lookback group is one of {GROUPS}")
    return [s for s in settings if s["group"] == group and (family == ALL or s["family"] == family)]


def history_bars(cadence: str) -> int:
    """How many closed bars a live decision keeps at this bar size."""
    return int(math.ceil(HISTORY_DAYS * DAY_MS / feed.WIDTH_MS[cadence]))


def shares(mem: list[dict], bars: feed.Bars) -> np.ndarray:
    """The group's share at every close, in one pass over ``bars``."""
    n = feed.size(bars)
    long_ = np.zeros(n)
    for m in mem:
        state, valid = rules.compute(m["rule"], m["params"], bars)
        long_ += (state > 0) & valid
    return long_ / len(mem)


def reading(mem: list[dict], bars: feed.Bars) -> float:
    """The live decision: the group's share at the last close of ``bars``."""
    k = 0
    for m in mem:
        state, valid = rules.compute(m["rule"], m["params"], bars)
        k += int(state[-1] > 0 and valid[-1])
    return k / len(mem)


def stepped(mem: list[dict], bars: feed.Bars, first: int, last: int, keep: int, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Live decisions at every ``every``-th close from bar ``first`` to bar
    ``last``: each reads the ``keep`` bars closed so far and nothing later.
    Returns (bar indices, shares)."""
    idx = np.arange(first, last + 1, every)
    out = np.array([reading(mem, feed.cut(bars, max(0, t + 1 - keep), t + 1)) for t in idx])
    return idx, out


# --------------------------------------------------------------------------
# the account
# --------------------------------------------------------------------------

class Portfolio:
    """One cash balance, one sub-account per coin, stepped bar by bar.

    ``open_`` and ``close`` are called with arrays over the coins, NaN for a
    coin with no bar at this step.
    """

    def __init__(self, n: int, capital: float, rate: float, min_notional: float = 0.0, charge_rebalance: bool = True):
        self.n, self.rate, self.min_notional, self.charge = n, rate, min_notional, charge_rebalance
        self.cash = np.full(n, capital / n)
        self.units = np.zeros(n)
        self.price = np.full(n, np.nan)         # each coin's last close
        self.share = np.zeros(n)                # decided at the last close
        self.traded = np.full(n, np.nan)        # the share the position was last set to
        self.force = np.zeros(n, dtype=bool)    # a rebalance asked for an order
        self.alive = np.ones(n, dtype=bool)
        self.orders = np.zeros(n, dtype=np.int64)
        self.cost = np.zeros(n)
        self.blocked = np.zeros(n, dtype=np.int64)
        self.turnover = np.zeros(n)

    def wealth(self) -> np.ndarray:
        """Each sub-account at the coins' last closes."""
        return self.cash + np.where(self.units != 0, self.units * self.price, 0.0)

    def equity(self) -> float:
        return float(self.wealth().sum())

    def set_share(self, share: np.ndarray, price: np.ndarray) -> None:
        """The decision and close a walk starts from (no order yet)."""
        self.share, self.price = np.asarray(share, dtype=float).copy(), np.asarray(price, dtype=float).copy()

    def open_(self, price: np.ndarray) -> None:
        """A bar opens: send the order of every coin whose decided share is
        not the one last traded. Sells first, then buys out of the cash there is."""
        here = self.alive & np.isfinite(price)
        want = here & (self.force | (self.share != self.traded))
        if not want.any():
            return
        o = np.where(here, price, 1.0)
        cur = self.units * o
        dv = np.where(want, self.share * (self.cash + cur) / (1.0 + self.rate) - cur, 0.0)
        done = want & (dv == 0)
        small = want & (dv != 0) & (np.abs(dv) < self.min_notional)
        self.blocked[small] += 1
        sell = want & ~small & (dv < 0)
        buy = want & ~small & (dv > 0)
        if sell.any():
            self.cash[sell] += -dv[sell] * (1.0 - self.rate)
        if buy.any():
            if self.charge:                                   # sub-accounts can owe each other after a rebalance
                free = float(self.cash.sum())
                need = float(dv[buy].sum()) * (1.0 + self.rate)
                if need > free:
                    dv[buy] *= max(free, 0.0) / need
                    small_now = buy & (np.abs(dv) < max(self.min_notional, 1e-300))
                    self.blocked[small_now] += 1
                    buy &= ~small_now
            self.cash[buy] -= dv[buy] * (1.0 + self.rate)
        go = sell | buy
        self.units[go] += dv[go] / o[go]
        self.orders[go] += 1
        self.cost[go] += np.abs(dv[go]) * self.rate
        self.turnover[go] += np.abs(dv[go])
        ok = go | done
        self.traded[ok] = self.share[ok]
        self.force[ok] = False

    def close(self, price: np.ndarray, share: np.ndarray) -> None:
        """A bar closes: mark the coins that have it and take their new share."""
        here = self.alive & np.isfinite(price)
        self.price[here] = price[here]
        self.share[here] = share[here]

    def stop(self, j: int) -> None:
        """Coin ``j`` has no later bar: sold at its last close, charged."""
        if self.alive[j]:
            v = self.units[j] * self.price[j] if self.units[j] != 0 else 0.0
            if v != 0:
                self.cash[j] += v - abs(v) * self.rate
                self.cost[j] += abs(v) * self.rate
                self.turnover[j] += abs(v)
                self.orders[j] += 1
            self.units[j] = 0.0
            self.alive[j] = False

    def rebalance(self) -> None:
        """Equal capital on every coin still trading. Free: each sub-account
        is scaled, position and cash alike. Charged: cash moves between the
        sub-accounts and each position is resized by an order at its next open."""
        w = self.wealth()
        live = self.alive
        if not live.any():
            return
        each = float(w.sum()) / int(live.sum())
        if self.charge:
            self.cash[live] += each - w[live]
            self.force[live] = True
        else:
            f = np.where(live & (w > 0), each / np.where(w > 0, w, 1.0), 0.0)
            self.cash = np.where(live, np.where(w > 0, self.cash * f, each), 0.0)
            self.units = np.where(live, self.units * f, 0.0)
        self.cash[~live] = 0.0


def walk(coins: list[dict], boundaries: list[int], rate: float, capital: float = 1.0, min_notional: float = 0.0,
         charge_rebalance: bool = True) -> dict:
    """Step the portfolio through ``boundaries`` (period starts, then the end
    of the last period).

    Each coin dict has ``ts`` (close stamps), ``open``, ``close`` and
    ``share`` (decided at each close). A coin is valued at a boundary at its
    last bar closed at or before it, trades from the bar after the first
    boundary, and is sold at its last close if that is before the last
    boundary by a bar or more (``stops``). Returns the portfolio's return per
    period, each coin's return per period (NaN once it has stopped), and the
    order counts.
    """
    n = len(coins)
    first, end = boundaries[0], boundaries[-1]
    i0 = [int(np.searchsorted(c["ts"], first, side="right")) - 1 for c in coins]
    i1 = [int(np.searchsorted(c["ts"], end, side="right")) - 1 for c in coins]
    if min(i0) < 0:
        raise ValueError("a coin has no bar at the first boundary")
    grid = np.unique(np.concatenate([c["ts"][a + 1: b + 1] for c, a, b in zip(coins, i0, i1)]))
    O, C, S = (np.full((grid.size, n), np.nan) for _ in range(3))
    last_row = np.full(n, -1, dtype=np.int64)              # where a coin that stops is sold
    for j, (c, a, b) in enumerate(zip(coins, i0, i1)):
        rows = np.searchsorted(grid, c["ts"][a + 1: b + 1])
        O[rows, j], C[rows, j], S[rows, j] = c["open"][a + 1: b + 1], c["close"][a + 1: b + 1], c["share"][a + 1: b + 1]
        if c.get("stops") and b == c["ts"].size - 1:
            last_row[j] = rows[-1] if rows.size else -2
    pf = Portfolio(n, capital, rate, min_notional, charge_rebalance)
    pf.set_share(np.array([c["share"][a] for c, a in zip(coins, i0)]), np.array([c["close"][a] for c, a in zip(coins, i0)]))
    periods = len(boundaries) - 1
    port = np.full(periods, np.nan)
    coin = np.full((n, periods), np.nan)
    start_w, start_eq = pf.wealth(), pf.equity()
    k = 0                                                  # the period now running

    def mark() -> None:
        nonlocal k, start_w, start_eq
        w = pf.wealth()
        port[k] = pf.equity() / start_eq - 1.0
        had = start_w > 0
        coin[had, k] = w[had] / start_w[had] - 1.0
        pf.rebalance()
        start_w = np.where(pf.alive, pf.wealth(), 0.0)
        start_eq = pf.equity()
        k += 1

    for j in np.flatnonzero(last_row == -2):               # no bar after the first boundary: out at the start
        pf.stop(j)
    for g in range(grid.size):
        while k < periods - 1 and grid[g] > boundaries[k + 1]:
            mark()
        pf.open_(O[g])
        pf.close(C[g], S[g])
        for j in np.flatnonzero(last_row == g):
            pf.stop(j)
    while k < periods:
        mark()
    return {"portfolio": port, "coins": coin, "orders": pf.orders, "cost": pf.cost, "blocked": pf.blocked,
            "turnover": pf.turnover, "equity": pf.equity()}


# --------------------------------------------------------------------------
# a year of the book's fortnights, on bars read from the venue
# --------------------------------------------------------------------------

def year_slots(year: int) -> list[int]:
    """The book's fortnight boundaries of a year: from its first Monday, every
    14 days, each fortnight ending inside the year. The last stamp is the end
    of the last fortnight."""
    jan = dt.date(year, 1, 1)
    mon = jan + dt.timedelta(days=(7 - jan.weekday()) % 7)
    t0 = int(dt.datetime(mon.year, mon.month, mon.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end = feed.ms(f"{year + 1}-01-01")
    starts = [t0 + SLOT_DAYS * k * DAY_MS for k in range(27) if t0 + SLOT_DAYS * (k + 1) * DAY_MS <= end]
    return starts + [starts[-1] + SLOT_DAYS * DAY_MS]


def rest_bars(symbol: str, cadence: str, start_ms: int, end_ms: int, tries: int = 3) -> feed.Bars | None:
    """Closed bars with a close stamp in (start, end], from the venue's public
    klines, held in memory."""
    width = feed.WIDTH_MS[cadence]
    for attempt in range(tries):
        try:
            df = feed.binance_frame(symbol, cadence, start_ms - width, end_ms).select(feed._KEEP)
            df = df.filter((pl.col("ts_ms") > start_ms) & (pl.col("ts_ms") <= end_ms)).sort("ts_ms")
            return feed.to_bars(df) if df.height else None
        except Exception:                                   # a network fault: wait and try again, then give up loudly
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return None


def coin_year(symbol: str, cadence: str, year: int, family: str, group: str, cut_ms: int | None = None) -> dict | None:
    """One coin's bars and one-pass shares for a year of fortnights: history
    from 1 March of the year before, never a bar past the year's end."""
    lo, hi = feed.ms(f"{year - 1}-03-01"), feed.ms(f"{year + 1}-01-01")
    if cut_ms is not None:
        hi = min(hi, cut_ms)
    bars = rest_bars(symbol, cadence, lo, hi)
    if bars is None:
        return None
    mem = members(group_settings(cadence), family, group)
    ts = bars["ts_ms"]
    return {"symbol": symbol, "bars": bars, "ts": ts, "open": bars["open"], "close": bars["close"], "share": shares(mem, bars),
            "stops": int(ts[-1]) <= feed.ms(f"{year + 1}-01-01") - feed.WIDTH_MS[cadence]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strategy.groups", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="walk one group through a year of fortnights on venue bars")
    r.add_argument("--family", required=True, choices=FAMILIES + (ALL,))
    r.add_argument("--lookback", required=True, choices=GROUPS)
    r.add_argument("--cadence", required=True)
    r.add_argument("--coins", nargs="+", required=True)
    r.add_argument("--year", type=int, required=True)
    r.add_argument("--capital", type=float, default=10_000.0)
    r.add_argument("--min-notional", type=float, default=10.0)
    r.add_argument("--rate-bps", type=float, default=12.0)
    r.add_argument("--free-rebalance", action="store_true", help="re-equalise the coins for free (a table of averages)")
    r.add_argument("--check-every", type=int, default=0, help="re-read the decision live-style at every k-th close and count differences")
    a = ap.parse_args(argv)
    bounds = year_slots(a.year)
    mem = members(group_settings(a.cadence), a.family, a.lookback)
    coins = []
    for sym in a.coins:
        c = coin_year(sym, a.cadence, a.year, a.family, a.lookback)
        if c is None or int(np.searchsorted(c["ts"], bounds[0], side="right")) == 0:
            print(f"{sym}: no bar at the first fortnight, left out")
            continue
        if a.check_every:
            i0 = int(np.searchsorted(c["ts"], bounds[0], side="right")) - 1
            i1 = int(np.searchsorted(c["ts"], bounds[-1], side="right")) - 1
            idx, live = stepped(mem, c["bars"], i0, i1, history_bars(a.cadence), a.check_every)
            print(f"{sym}: {int((live != c['share'][idx]).sum())} of {idx.size} live decisions differ from one pass")
        coins.append(c)
    res = walk(coins, bounds, a.rate_bps / 1e4, a.capital, a.min_notional, not a.free_rebalance)
    print(f"{a.family} {a.lookback} {a.cadence} {a.year}: {len(coins)} coins, {len(mem)} settings, capital {a.capital:,.0f}")
    for k, v in enumerate(res["portfolio"]):
        print(f"  {feed.iso(bounds[k])[:10]}  {100 * v:+.2f}%")
    print(f"  year {100 * (float(np.prod(1 + res['portfolio'])) - 1):+.1f}%  orders {int(res['orders'].sum())}  "
          f"fees {res['cost'].sum():,.2f}  orders under the minimum {int(res['blocked'].sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
