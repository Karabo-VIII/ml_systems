"""Paper trading: one stepping engine for a historical replay and for live bars.

    python -m strategy.paper replay --book config/paper_walkthrough_2020.yaml
    python -m strategy.paper replay --book <book> --source binance --start 2020-09-01 --end 2020-09-15
    python -m strategy.paper narrate --run <replay dir> --strategy "sma_cross(10,50)" --cadence time_15m --instrument BTCUSDT
    python -m strategy.paper live --book <book> [--loop]
    python -m strategy.paper status --book <book>

    # no book file: any one strategy, written inline as a spec
    python -m strategy.paper replay --spec "{rule: roc, params: {n: 120}, cadence: time_4h}" \
        --instruments BTCUSDT ETHUSDT --source binance --start 2020-09-01 --end 2020-09-15
    python -m strategy.paper live --spec "{rule: roc, params: {n: 120}, cadence: time_4h}" --instruments BTCUSDT --loop

A book is a yaml file: instruments, a side, and strategies written as specs
(strategy/spec.py: a rule, its settings and a timeframe, with optional gates,
hold rules and exits). Each strategy on each instrument is one *sleeve*
holding one unit or nothing. The engine walks forward one bar at a time:

    at the open of bar t    the target decided at the close of bar t-1 is filled
                            at this open, and the cost is charged
    at the close of bar t   the rule reads the last ``history_bars`` bars up to
                            and including t, and sets the target for bar t+1

A decision can only read bars that have closed, because the engine hands the
rule nothing else. The replay and the live loop call the same two methods, so a
strategy that was replayed is the strategy that is paper traded. The replay
also reports how many of its bar-by-bar decisions differ from the same rule
computed in one pass over all the history (the way the census computes it).

Nothing here sends an order. ``live`` reads Binance public klines and keeps a
paper ledger under ``runs/paper/<book id>/live/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pipeline.paths import repo_root
from strategy import feed, rules
from strategy import spec as sp
from strategy.census import account, declared_settings, load_declaration
from strategy.engine import load_cost_model

DAY_MS = 86_400_000
_BPS = 1e4


# --------------------------------------------------------------------------
# the book
# --------------------------------------------------------------------------

def load_book(path: Path) -> dict:
    """Read a book file and expand it to a flat list of strategies."""
    raw = Path(path).read_bytes()
    book = yaml.safe_load(raw)
    book["sha256"] = hashlib.sha256(raw).hexdigest()
    book["path"] = str(path).replace("\\", "/")
    if book.get("market", "crypto") != "crypto":
        raise ValueError("the paper engine handles crypto only: FX has no live feed here")
    if book.get("side", "long_flat") not in ("long_flat", "long_short"):
        raise ValueError("side must be long_flat or long_short")
    book.setdefault("side", "long_flat")
    book.setdefault("history_bars", 3000)
    strategies: list[sp.Spec] = [sp.from_dict(d, book["side"]) for d in book.get("strategies") or []]
    block = book.get("all_declared")
    if block:
        decl, _ = load_declaration(repo_root() / block["declaration"])
        for name, params, _ in declared_settings(decl):
            strategies += [sp.bare(name, params, cad, book["side"]) for cad in block["cadences"]]
    if not strategies:
        raise ValueError("the book lists no strategy")
    if len({s.id for s in strategies}) != len(strategies):
        raise ValueError("the book lists a strategy twice")
    if any(s.analysis_only for s in strategies):
        raise ValueError("a rolled gate is a placebo that reads the future and an open gate is a no-op; "
                         "both are for analysis and cannot be replayed or traded")
    book["strategies"] = strategies
    costs = load_cost_model("crypto")
    book["rate"] = (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / _BPS
    return book


def book_from_specs(spec_texts: list[str], instruments: list[str], side: str = "long_flat") -> dict:
    """A book made on the spot from specs written inline as yaml, so any one
    strategy can be replayed or paper traded without a file. Its id is
    ``adhoc_`` plus the first ten hex digits of the hash of its content."""
    specs = [sp.from_dict(yaml.safe_load(t), side) for t in spec_texts]
    if any(s.analysis_only for s in specs):
        raise ValueError("a rolled gate is a placebo that reads the future and an open gate is a no-op; "
                         "both are for analysis and cannot be replayed or traded")
    if len({s.id for s in specs}) != len(specs):
        raise ValueError("the same strategy is given twice")
    body = json.dumps({"instruments": list(instruments), "side": side, "strategies": [s.to_dict() for s in specs]},
                      sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(body.encode()).hexdigest()
    costs = load_cost_model("crypto")
    return {"id": "adhoc_" + sha[:10], "path": "(inline specs)", "sha256": sha, "market": "crypto", "side": side,
            "history_bars": 3000, "instruments": list(instruments), "strategies": specs,
            "rate": (costs.fee_bps + costs.slippage_bps + costs.half_spread_bps) / _BPS}


def drawn_slice(book: dict) -> tuple[int, int]:
    """The replay slice a book declares: a start day drawn from the hash of the
    book file itself, so it cannot be picked by looking at results."""
    r = book["replay"]
    first, last = feed.ms(r["earliest_start"]), feed.ms(r["latest_start"])
    n_days = (last - first) // DAY_MS + 1
    start = first + (int(book["sha256"][:12], 16) % n_days) * DAY_MS
    return start, start + int(r["slice_days"]) * DAY_MS


# --------------------------------------------------------------------------
# one strategy on one instrument
# --------------------------------------------------------------------------

@dataclass
class Sleeve:
    """Position, pending target and open round trip of one strategy on one
    instrument. Returns are per unit of capital given to the sleeve and follow
    ``strategy.census.account``: a bar earns ``prev*gap + held*intra - cost``."""

    label: str
    cadence: str
    instrument: str
    side: str = "long_flat"
    held: float = 0.0          # position in the bar now open
    target: float = 0.0        # decided at the last close; filled at the next open
    last_ts: int = 0           # close stamp of the last bar closed
    last_close: float = float("nan")
    opened_ts: int = 0         # open stamp of the last bar opened
    wealth: float = 1.0
    cost_paid: float = 0.0
    bars: int = 0
    bars_in: int = 0
    _bar_part: float = 0.0     # gap earnings and costs of the bar now open
    trip: dict | None = None   # the open round trip
    trips: list = field(default_factory=list)
    changes: list = field(default_factory=list)

    @property
    def key(self) -> str:
        """``<spec id>|<instrument>``. ``label`` is the spec id without its timeframe."""
        head, _, rest = self.label.partition("|")
        return "|".join([head, self.cadence] + ([rest] if rest else []) + [self.instrument])

    def on_open(self, ts_open: int, price: float, rate: float) -> list[dict]:
        """A new bar opens: fill the pending target at ``price``."""
        prev, new = self.held, self.target
        gap = price / self.last_close - 1.0 if math.isfinite(self.last_close) and self.last_close > 0 else 0.0
        cost = abs(new - prev) * rate
        self._bar_part = prev * gap - cost
        self.cost_paid += cost
        events: list[dict] = []
        if new != prev:
            if prev != 0.0 and self.trip is not None:
                t = self.trip
                t["mult"] *= 1.0 + prev * gap - abs(prev) * rate
                t.update(exit_ts=int(ts_open), exit_price=float(price), open=False,
                         gross=prev * (price / t["entry_price"] - 1.0), net=t["mult"] - 1.0)
                self.trips.append(t)
                events.append({"event": "fill", "action": "SELL" if prev > 0 else "COVER", "ts_ms": int(ts_open),
                               "price": float(price), "trip_net": t["net"], "trip_gross": t["gross"], "trip_bars": t["bars"]})
                self.trip = None
            if new != 0.0:
                self.trip = {"position": new, "entry_ts": int(ts_open), "entry_price": float(price),
                             "mult": 1.0, "bars": 0, "_part": -abs(new) * rate, "open": True}
                events.append({"event": "fill", "action": "BUY" if new > 0 else "SHORT", "ts_ms": int(ts_open),
                               "price": float(price), "cost": abs(new) * rate})
        elif self.trip is not None:
            self.trip["_part"] = prev * gap
        self.held = new
        self.opened_ts = int(ts_open)
        return events

    def on_close(self, ts: int, open_: float, close: float, state: int) -> list[dict]:
        """The bar closes: book its return, then take the rule's reading
        ``state`` (+1, 0, -1) as the target for the next bar."""
        intra = close / open_ - 1.0 if open_ > 0 else 0.0
        self.wealth *= 1.0 + self._bar_part + self.held * intra
        self._bar_part = 0.0
        self.bars += 1
        self.bars_in += int(self.held != 0.0)
        if self.trip is not None:
            self.trip["mult"] *= 1.0 + self.trip.pop("_part", 0.0) + self.held * intra
            self.trip["bars"] += 1
        new = float(state > 0) if self.side == "long_flat" else float(state)
        events: list[dict] = []
        if new != self.target:
            self.changes.append((int(ts), float(close), self.target, new))
            events.append({"event": "decide", "ts_ms": int(ts), "close": float(close), "from": self.target, "to": new})
        self.target = new
        self.last_ts, self.last_close = int(ts), float(close)
        return events

    def open_trip(self) -> dict | None:
        """The round trip still open, marked at the last close, no exit cost."""
        if self.trip is None:
            return None
        t = dict(self.trip)
        t.pop("_part", None)
        t.update(exit_ts=self.last_ts, exit_price=self.last_close, open=True,
                 gross=t["position"] * (self.last_close / t["entry_price"] - 1.0), net=t["mult"] - 1.0)
        return t

    def summary(self) -> dict:
        nets = [t["net"] for t in self.trips]
        wins = [x for x in nets if x > 0]
        losses = [x for x in nets if x <= 0]
        o = self.open_trip()
        return {
            "strategy": self.label, "cadence": self.cadence, "instrument": self.instrument,
            "bars": self.bars, "time_in_market": self.bars_in / self.bars if self.bars else 0.0,
            "round_trips": len(nets), "wins": len(wins),
            "sum_net": float(sum(nets)), "sum_gross": float(sum(t["gross"] for t in self.trips)),
            "avg_win": float(np.mean(wins)) if wins else float("nan"),
            "avg_loss": float(np.mean(losses)) if losses else float("nan"),
            "avg_bars_held": float(np.mean([t["bars"] for t in self.trips])) if self.trips else float("nan"),
            "open_at_end": o is not None, "open_net": o["net"] if o else float("nan"),
            "wealth": self.wealth, "cost_paid": self.cost_paid, "decisions": len(self.changes),
        }

    # live state ----------------------------------------------------------
    def to_state(self) -> dict:
        return {"held": self.held, "target": self.target, "last_ts": self.last_ts, "last_close": self.last_close,
                "opened_ts": self.opened_ts, "wealth": self.wealth, "cost_paid": self.cost_paid, "bars": self.bars,
                "bars_in": self.bars_in, "_bar_part": self._bar_part, "trip": self.trip,
                "closed_trips": len(self.trips), "closed_net": float(sum(t["net"] for t in self.trips)),
                "closed_wins": int(sum(t["net"] > 0 for t in self.trips))}

    def from_state(self, s: dict) -> "Sleeve":
        for k in ("held", "target", "last_ts", "last_close", "opened_ts", "wealth", "cost_paid", "bars", "bars_in", "_bar_part", "trip"):
            setattr(self, k, s[k])
        self._carried = (s.get("closed_trips", 0), s.get("closed_net", 0.0), s.get("closed_wins", 0))
        return self


def sleeve_name(spec: sp.Spec) -> str:
    """The spec id without its timeframe: the setting label for a bare spec."""
    head, _, rest = spec.id.partition("|" + spec.cadence)
    return head + rest


class History:
    """Closed bars of several series, seen as they stood at one moment.

    ``at(now_ms, keep)`` returns a getter that hands a spec at most ``keep``
    bars of any series, none of them closing after ``now_ms``. That getter is
    the only door a decision has to the data.
    """

    def __init__(self, series: dict[tuple[str, str], feed.Bars | None]):
        self.series = series

    def full(self, instrument: str, cadence: str) -> feed.Bars | None:
        return self.series.get((instrument, cadence))

    def at(self, now_ms: int, keep: int):
        def get(instrument: str, cadence: str) -> feed.Bars | None:
            b = self.series.get((instrument, cadence))
            if b is None:
                return None
            hi = int(np.searchsorted(b["ts_ms"], now_ms, side="right"))
            return feed.cut(b, max(0, hi - keep), hi)
        return get


# --------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------

def replay_series(hist: History, specs: list[sp.Spec], cadence: str, instrument: str,
                  start_ms: int, history_bars: int, rate: float) -> dict:
    """Walk one instrument's bars forward from ``start_ms`` for every spec of
    one timeframe.

    ``hist`` holds the history before the slice as well, and any other series
    a gate reads. At each bar a spec is handed the last ``history_bars`` bars
    of each series that had closed by that bar's close, and nothing later.
    Returns the sleeves and, per spec, how many of the bar-by-bar readings
    differ from one pass over all of the history.
    """
    bars = hist.full(instrument, cadence)
    ts, ts_open, open_, close = bars["ts_ms"], bars["ts_open_ms"], bars["open"], bars["close"]
    n = feed.size(bars)
    i0 = int(np.searchsorted(ts, start_ms, side="right"))
    live = [s for s in specs if sp.usable(s, instrument, hist.full)]
    sleeves = [Sleeve(sleeve_name(s), cadence, instrument, s.side) for s in live]
    stepped = np.zeros((len(live), max(n - i0, 0)), dtype=np.int8)
    for t in range(i0, n):
        get = hist.at(int(ts[t]), history_bars)
        for k, s in enumerate(live):
            sl = sleeves[k]
            if t > i0:
                sl.on_open(int(ts_open[t]), float(open_[t]), rate)
            else:
                sl.opened_ts = int(ts_open[t])          # the engine starts here, flat
                if t > 0:
                    sl.last_close = float(close[t - 1])
            st = sp.reading(s, instrument, get)
            stepped[k, t - i0] = st
            sl.on_close(int(ts[t]), float(open_[t]), float(close[t]), st)
    mismatch, first_bad = [], []
    for k, s in enumerate(live):
        one_pass, _ = sp.evaluate(s, instrument, hist.full)
        bad = np.flatnonzero(one_pass[i0:] != stepped[k])
        mismatch.append(int(bad.size))
        first_bad.append(int(ts[i0 + bad[0]]) if bad.size else 0)
    # buy and hold through the same accounting: in from the second slice bar
    gap = np.zeros(n - i0)
    intra = np.zeros(n - i0)
    if n - i0 > 1:
        gap[1:] = open_[i0 + 1:] / close[i0:-1] - 1.0
        intra[1:] = close[i0 + 1:] / open_[i0 + 1:] - 1.0
    bh_net, _, _ = account(np.ones(n - i0), gap, intra, np.full(n - i0, rate))
    return {"sleeves": sleeves, "mismatch": mismatch, "first_bad": first_bad,
            "bh_wealth": float(np.prod(1.0 + bh_net)), "i0": i0, "families": [s.family for s in live]}


def _history(source: str, root: Path, instrument: str, cadence: str, start_ms: int, end_ms: int, history_bars: int,
             now_ms: int | None) -> feed.Bars | None:
    if source == "gold":
        return feed.gold(root, instrument, cadence, 0, end_ms)
    bars, _ = feed.binance(instrument, cadence, start_ms - (history_bars + 2) * feed.WIDTH_MS[cadence], end_ms, now_ms)
    return bars if feed.size(bars) else None


def _replay_task(task: dict) -> dict:
    specs = [sp.from_dict(d) for d in task["specs"]]
    series: dict = {}
    for s in specs:
        for inst, cad in sp.series_needed(s, task["instrument"]):
            if (inst, cad) not in series:
                series[(inst, cad)] = _history(task["source"], Path(task["root"]), inst, cad, task["start_ms"],
                                               task["end_ms"], task["history_bars"], task.get("now_ms"))
    bars = series.get((task["instrument"], task["cadence"]))
    out = {"cadence": task["cadence"], "instrument": task["instrument"], "sleeves": [], "trades": [], "changes": [], "bars": None}
    if bars is None or feed.size(bars) == 0 or bars["ts_ms"][-1] <= task["start_ms"]:
        return out
    res = replay_series(History(series), specs, task["cadence"], task["instrument"], task["start_ms"],
                        task["history_bars"], task["rate"])
    i0 = res["i0"]
    out["bars"] = {k: v[i0:] for k, v in bars.items() if k in ("ts_open_ms", "ts_ms", "open", "high", "low", "close")}
    out["history_before"] = i0
    for sl, bad, first, fam in zip(res["sleeves"], res["mismatch"], res["first_bad"], res["families"]):
        row = sl.summary()
        row.update(family=fam, bh_wealth=res["bh_wealth"], one_pass_mismatch=bad, first_mismatch_ts=first)
        out["sleeves"].append(row)
        for t in sl.trips + ([sl.open_trip()] if sl.trip is not None else []):
            out["trades"].append({"strategy": sl.label, "cadence": sl.cadence, "instrument": sl.instrument,
                                  "family": fam, "position": t["position"], "entry_ts": t["entry_ts"],
                                  "entry_price": t["entry_price"], "exit_ts": t["exit_ts"], "exit_price": t["exit_price"],
                                  "bars": t["bars"], "gross": t["gross"], "net": t["net"], "open": t["open"]})
        for ts_, close_, a, b in sl.changes:
            out["changes"].append({"strategy": sl.label, "cadence": sl.cadence, "instrument": sl.instrument,
                                   "ts_ms": ts_, "close": close_, "from": a, "to": b})
    return out


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True).stdout.strip()


def _specs_by_cadence(book: dict) -> dict[str, list[sp.Spec]]:
    by: dict[str, list] = {}
    for s in book["strategies"]:
        by.setdefault(s.cadence, []).append(s)
    return by


def cadence_table(sleeves: pl.DataFrame) -> pl.DataFrame:
    """Per timeframe: what the replay did, pooled over strategies and instruments."""
    order = dict(feed.WIDTH_MS)
    g = sleeves.group_by("cadence").agg(
        pl.len().alias("sleeves"),
        pl.col("decisions").sum(),
        pl.col("round_trips").sum(),
        pl.col("wins").sum(),
        pl.col("sum_net").sum(),
        pl.col("sum_gross").sum(),
        (pl.col("wealth") > 1.0).mean().alias("share_sleeves_up"),
        pl.col("wealth").median().alias("median_wealth"),
        pl.col("bh_wealth").mean().alias("buy_hold"),
        pl.col("time_in_market").mean(),
        pl.col("one_pass_mismatch").sum(),
    ).with_columns(
        (pl.col("wins") / pl.col("round_trips")).alias("win_rate"),
        (pl.col("sum_net") / pl.col("round_trips")).alias("net_per_trip"),
        (pl.col("sum_gross") / pl.col("round_trips")).alias("gross_per_trip"),
    )
    return g.sort(pl.col("cadence").replace_strict(order, default=0, return_dtype=pl.Int64))


def replay(book: dict, source: str, start_ms: int, end_ms: int, root: Path, out_dir: Path, workers: int) -> dict:
    by = _specs_by_cadence(book)
    now = feed.binance_now_ms() if source == "binance" else None
    tasks = [{"source": source, "root": str(root), "instrument": inst, "cadence": cad, "specs": [s.to_dict() | {"side": s.side} for s in sets],
              "start_ms": start_ms, "end_ms": end_ms, "history_bars": int(book["history_bars"]),
              "rate": book["rate"], "now_ms": now}
             for cad, sets in by.items() for inst in book["instruments"]]
    tasks.sort(key=lambda t: feed.WIDTH_MS[t["cadence"]])            # the long ones first
    t0 = time.time()
    results = []
    if workers <= 1 or source == "binance":
        for i, task in enumerate(tasks, 1):                          # the venue is read one request at a time
            results.append(_replay_task(task))
            print(f"[replay] {i}/{len(tasks)} series, {time.time() - t0:.0f}s", flush=True)
    else:
        os.environ.setdefault("POLARS_MAX_THREADS", "1")            # read when a worker imports polars
        with Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_replay_task, tasks), 1):
                results.append(res)
                if i % 10 == 0 or i == len(tasks):
                    print(f"[replay] {i}/{len(tasks)} series, {time.time() - t0:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sleeves = pl.DataFrame([r for x in results for r in x["sleeves"]], infer_schema_length=None)
    trades = pl.DataFrame([r for x in results for r in x["trades"]], infer_schema_length=None)
    changes = pl.DataFrame([r for x in results for r in x["changes"]], infer_schema_length=None)
    bar_rows = [pl.DataFrame(x["bars"]).with_columns(pl.lit(x["cadence"]).alias("cadence"), pl.lit(x["instrument"]).alias("instrument"))
                for x in results if x["bars"] is not None]
    if not bar_rows:
        raise FileNotFoundError("no bars for any instrument of the book in this period")
    sleeves.write_parquet(out_dir / "sleeves.parquet")
    trades.write_parquet(out_dir / "trades.parquet")
    changes.write_parquet(out_dir / "decisions.parquet")
    pl.concat(bar_rows, how="vertical").write_parquet(out_dir / "bars.parquet")
    table = cadence_table(sleeves)
    meta = {
        "book": book["path"], "book_sha256": book["sha256"], "id": book["id"], "source": source,
        "start_utc": feed.iso(start_ms), "end_utc": feed.iso(end_ms), "start_ms": start_ms, "end_ms": end_ms,
        "side": book["side"], "cost_per_side": book["rate"], "history_bars": int(book["history_bars"]),
        "instruments_with_bars": sorted({x["instrument"] for x in results if x["bars"] is not None}),
        "history_bars_before_slice": {f"{x['cadence']}|{x['instrument']}": x.get("history_before") for x in results if x["bars"] is not None},
        "sleeves": sleeves.height, "round_trips": int(sleeves["round_trips"].sum()),
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", "strategy", "config")),
        "seconds": round(time.time() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "by_cadence": table.to_dicts(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def print_cadence_table(rows: list[dict]) -> None:
    print(f"{'timeframe':10s} {'sleeves':>7s} {'trips':>7s} {'win %':>6s} {'gross/trip':>10s} {'net/trip':>9s} "
          f"{'sleeves up':>10s} {'median':>7s} {'buy-hold':>8s} {'in mkt':>6s} {'differ':>6s}")
    for r in rows:
        trips = r["round_trips"]
        pct = lambda x: f"{100 * x:+.2f}%" if trips and x is not None and x == x else "-"
        print(f"{r['cadence']:10s} {r['sleeves']:7d} {trips:7d} {100 * (r['win_rate'] or 0):5.1f}% {pct(r['gross_per_trip']):>10s} "
              f"{pct(r['net_per_trip']):>9s} {100 * r['share_sleeves_up']:9.0f}% {r['median_wealth']:7.3f} {r['buy_hold']:8.3f} "
              f"{100 * r['time_in_market']:5.0f}% {r['one_pass_mismatch']:6d}")


# --------------------------------------------------------------------------
# narration: one sleeve, decision by decision
# --------------------------------------------------------------------------

def narrate(run_dir: Path, strategy: str, cadence: str, instrument: str, limit: int = 0) -> list[str]:
    """The decisions and fills of one sleeve of a replay, in time order."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    pick = (pl.col("strategy") == strategy) & (pl.col("cadence") == cadence) & (pl.col("instrument") == instrument)
    changes = pl.read_parquet(run_dir / "decisions.parquet").filter(pick).sort("ts_ms")
    trades = pl.read_parquet(run_dir / "trades.parquet").filter(pick).sort("entry_ts")
    row = pl.read_parquet(run_dir / "sleeves.parquet").filter(pick)
    if row.height == 0:
        raise KeyError(f"no sleeve {strategy} {cadence} {instrument} in {run_dir}")
    s = row.row(0, named=True)
    rate = meta["cost_per_side"]
    events: list[tuple[int, int, str]] = []
    for c in changes.iter_rows(named=True):
        what = "condition ON  -> buy at the next open" if c["to"] > c["from"] else "condition OFF -> sell at the next open"
        events.append((c["ts_ms"], 0, f"{feed.iso(c['ts_ms'])}  bar closes at {c['close']:.6g}: {what}"))
    for t in trades.iter_rows(named=True):
        events.append((t["entry_ts"], 1, f"{feed.iso(t['entry_ts'])}  BUY  at the open, {t['entry_price']:.6g}  (cost {100 * rate:.2f}%)"))
        if t["open"]:
            events.append((t["exit_ts"], 2, f"{feed.iso(t['exit_ts'])}  still in at the end of the slice, marked at {t['exit_price']:.6g}: "
                                            f"{100 * t['net']:+.2f}% so far after the entry cost, {t['bars']} bars"))
        else:
            events.append((t["exit_ts"], 1, f"{feed.iso(t['exit_ts'])}  SELL at the open, {t['exit_price']:.6g}  -> round trip "
                                            f"{100 * t['gross']:+.2f}% before costs, {100 * t['net']:+.2f}% after, held {t['bars']} bars"))
    events.sort(key=lambda e: (e[0], e[1]))
    lines = [f"{strategy} on {instrument}, {cadence.replace('time_', '')} bars, {meta['start_utc']} to {meta['end_utc']} UTC",
             f"  {s['decisions']} decisions, {s['round_trips']} closed round trips, {s['wins']} winners; "
             f"sleeve ended at {s['wealth']:.4f} per 1.0000 (buy and hold {s['bh_wealth']:.4f}); in the market {100 * s['time_in_market']:.0f}% of bars"]
    body = [e[2] for e in events]
    if limit and len(body) > limit:
        body = body[:limit] + [f"... {len(body) - limit} more lines"]
    return lines + ["  " + b for b in body]


# --------------------------------------------------------------------------
# live paper
# --------------------------------------------------------------------------

def _live_dir(book: dict, out: str) -> Path:
    return repo_root() / out / book["id"] / "live"


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _same_columns(a: feed.Bars, b: feed.Bars) -> list[str]:
    return [k for k in a if k in b]


def live_bars(d: Path, inst: str, cad: str, history_bars: int, now: int, fetch) -> tuple[feed.Bars, dict | None]:
    """The last ``history_bars + 2`` closed bars and the forming bar.

    Closed bars are kept under ``d/bars``, so a tick asks the venue only for
    what closed since the last one. The newest cached bar is fetched again and
    must come back unchanged; if it does not, the whole history is refetched.
    """
    width = feed.WIDTH_MS[cad]
    start = now - (history_bars + 2) * width
    path = d / "bars" / f"{inst}_{cad}.npz"
    bars = forming = None
    if path.is_file():
        with np.load(path) as z:
            old = {k: z[k] for k in z.files}
        if feed.size(old) and old["ts_ms"][-1] > start:
            lo = int(old["ts_ms"][-1]) - width
            new, forming = fetch(inst, cad, lo, now + width, now)
            cols = _same_columns(old, new)
            again = feed.size(new) and new["ts_ms"][0] == old["ts_ms"][-1] and all(new[k][0] == old[k][-1] for k in cols)
            if again:
                keep = old["ts_ms"] < new["ts_ms"][0]
                bars = {k: np.concatenate([old[k][keep], new[k]]) for k in cols}
    if bars is None:
        bars, forming = fetch(inst, cad, start, now + width, now)
    keep = bars["ts_ms"] > start
    bars = {k: v[keep] for k, v in bars.items()}
    if feed.size(bars):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **bars)
        os.replace(tmp, path)
    return bars, forming


def _drop_unsaved_ledger_rows(ledger: Path, saved_ms: int | None) -> int:
    """The ledger is appended before the state is saved. If a tick died in
    between, its rows are in the ledger but the state does not know them, and
    the next tick would write them again. So a tick first drops every ledger
    row stamped later than the saved state. Returns how many it dropped."""
    if not ledger.is_file():
        return 0
    lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if saved_ms is None:
        if lines:                                # a ledger with no state: never guess, never erase
            raise RuntimeError(f"{ledger} exists without state.json. Move both files away to start a book again.")
        return 0
    keep = [ln for ln in lines if json.loads(ln).get("seen_ms", 0) <= saved_ms]
    if len(keep) == len(lines):
        return 0
    tmp = ledger.with_name(ledger.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(ln + "\n" for ln in keep))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ledger)
    return len(lines) - len(keep)


def _due(saved: dict, keys: list[str], width: int, now: int) -> bool:
    """Is there anything to do for these sleeves: a new one, a bar that has
    closed since their last, or a decision not yet filled?"""
    for k in keys:
        s = saved["sleeves"].get(k)
        if s is None or now >= s["last_ts"] + width or s["opened_ts"] < s["last_ts"]:
            return True
    return False


def live_tick(book: dict, out: str = "runs/paper", now_ms: int | None = None, fetch=feed.binance) -> list[dict]:
    """Read the newest bars, close what closed, decide, and fill at the new open.

    The first tick only takes its bearings: every sleeve starts flat at the
    bar now forming, and the first decision is taken when that bar closes.
    Bars missed while the loop was not running are replayed in order, and
    their fills are flagged ``late``.
    """
    d = _live_dir(book, out)
    d.mkdir(parents=True, exist_ok=True)
    state_path = d / "state.json"
    saved = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"sleeves": {}}
    _drop_unsaved_ledger_rows(d / "ledger.jsonl", saved.get("updated_ms"))
    if saved.get("book_sha256") not in (None, book["sha256"]):
        raise RuntimeError(f"{state_path} belongs to another version of this book; "
                           "move state.json and ledger.jsonl away to start again")
    now = feed.binance_now_ms() if now_ms is None else int(now_ms)
    W = int(book["history_bars"])
    events: list[dict] = []
    by = _specs_by_cadence(book)
    seen: dict[tuple[str, str], tuple] = {}

    def series(inst: str, cad: str) -> tuple:
        if (inst, cad) not in seen:
            seen[(inst, cad)] = live_bars(d, inst, cad, W, now, fetch)
        return seen[(inst, cad)]

    for cad, sets in by.items():
        width = feed.WIDTH_MS[cad]
        for inst in book["instruments"]:
            if not _due(saved, [f"{s.id}|{inst}" for s in sets], width, now):
                continue                                             # no bar of this timeframe has closed since the last tick
            bars, forming = series(inst, cad)
            n = feed.size(bars)
            if n == 0:
                continue
            for s in sets:
                hist = History({key: series(*key)[0] for key in sp.series_needed(s, inst)})
                if not sp.usable(s, inst, hist.full):
                    continue
                label = sleeve_name(s)
                sl = Sleeve(label, cad, inst, s.side)
                first_tick = sl.key not in saved["sleeves"]
                if first_tick:
                    sl.last_ts, sl.last_close = int(bars["ts_ms"][-1]), float(bars["close"][-1])
                    sl.opened_ts = forming["ts_open_ms"] if forming else int(bars["ts_ms"][-1])
                    new: list[dict] = [{"event": "start", "ts_ms": now, "close": sl.last_close}]
                else:
                    sl.from_state(saved["sleeves"][sl.key])
                    new = []
                    for t in np.flatnonzero(bars["ts_ms"] > sl.last_ts):
                        if int(bars["ts_open_ms"][t]) > sl.opened_ts:
                            late = now - int(bars["ts_open_ms"][t]) > width
                            new += [{**e, "late": late} for e in sl.on_open(int(bars["ts_open_ms"][t]), float(bars["open"][t]), book["rate"])]
                        st = sp.reading(s, inst, hist.at(int(bars["ts_ms"][t]), W))
                        new += sl.on_close(int(bars["ts_ms"][t]), float(bars["open"][t]), float(bars["close"][t]), st)
                    if forming and forming["ts_open_ms"] > sl.opened_ts:
                        new += [{**e, "late": False} for e in sl.on_open(forming["ts_open_ms"], forming["open"], book["rate"])]
                carried = getattr(sl, "_carried", (0, 0.0, 0))
                st_out = sl.to_state()
                st_out["closed_trips"] += carried[0]
                st_out["closed_net"] += carried[1]
                st_out["closed_wins"] += carried[2]
                saved["sleeves"][sl.key] = st_out
                events += [{"strategy": label, "cadence": cad, "instrument": inst, **e} for e in new]
    saved.update(book_sha256=book["sha256"], book=book["path"], updated_ms=now, updated_utc=feed.iso(now))
    saved.setdefault("started_utc", feed.iso(now))
    with open(d / "ledger.jsonl", "a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps({"seen_utc": feed.iso(now), "seen_ms": now, **e}) + "\n")
    _atomic_json(state_path, saved)
    return events


def event_line(e: dict) -> str:
    head = f"{feed.iso(e['ts_ms'])}  {e['instrument']:9s} {e['cadence'].replace('time_', ''):>3s}  {e['strategy']:28s}"
    if e["event"] == "start":
        return f"{head} START flat; last close {e['close']:.6g}; first decision at the next bar close"
    if e["event"] == "decide":
        return f"{head} DECIDE {'long' if e['to'] > 0 else ('short' if e['to'] < 0 else 'cash')} at close {e['close']:.6g}"
    tail = f"  round trip {100 * e['trip_net']:+.2f}% net, {e['trip_bars']} bars" if "trip_net" in e else ""
    return f"{head} {e['action']:5s} at open {e['price']:.6g}{'  (late: replayed)' if e.get('late') else ''}{tail}"


def status_lines(book: dict, out: str = "runs/paper") -> list[str]:
    path = _live_dir(book, out) / "state.json"
    if not path.is_file():
        return [f"no live state for book {book['id']}: run `python -m strategy.paper live --book {book['path']}` first"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    lines = [f"book {book['id']}: started {saved.get('started_utc')} UTC, last tick {saved.get('updated_utc')} UTC, {len(saved['sleeves'])} sleeves",
             f"{'sleeve':52s} {'pos':>4s} {'next':>4s} {'entry':>11s} {'last close':>11s} {'open trip':>9s} {'closed':>6s} {'wealth':>7s}"]
    tot = []
    for key, s in sorted(saved["sleeves"].items()):
        trip = s.get("trip")
        unreal = f"{100 * (s['last_close'] / trip['entry_price'] - 1.0) * trip['position']:+.2f}%" if trip else "-"
        entry = f"{trip['entry_price']:.6g}" if trip else "-"
        lines.append(f"{key:52s} {s['held']:4.0f} {s['target']:4.0f} {entry:>11s} {s['last_close']:11.6g} {unreal:>9s} "
                     f"{s['closed_trips']:6d} {s['wealth']:7.4f}")
        tot.append(s["wealth"])
    capital = float(book.get("capital", 0) or 0)
    mean = float(np.mean(tot)) if tot else 1.0
    lines.append(f"book wealth (equal capital per sleeve): {mean:.4f}" + (f"  = {capital * mean:,.2f} on {capital:,.2f}" if capital else ""))
    return lines


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("replay", help="walk a book through a past period, bar by bar")
    rp.add_argument("--book")
    rp.add_argument("--source", choices=["gold", "binance"], help="default: the book's replay.source, else binance")
    rp.add_argument("--start", help="UTC day; default: the slice the book draws from its own hash")
    rp.add_argument("--end", help="UTC day, exclusive")
    rp.add_argument("--root", help="data root for --source gold; default: the book's replay.data_root")
    rp.add_argument("--out", default="runs/paper")
    rp.add_argument("--workers", type=int, default=10)
    nr = sub.add_parser("narrate", help="one sleeve of a replay, decision by decision")
    nr.add_argument("--run", required=True)
    nr.add_argument("--strategy", required=True)
    nr.add_argument("--cadence", required=True)
    nr.add_argument("--instrument", required=True)
    nr.add_argument("--limit", type=int, default=0)
    lv = sub.add_parser("live", help="paper trade the book on live Binance bars; no order is sent")
    lv.add_argument("--book")
    lv.add_argument("--out", default="runs/paper")
    lv.add_argument("--loop", action="store_true", help="keep ticking after every bar close until interrupted")
    st = sub.add_parser("status", help="positions and paper results of a live book")
    st.add_argument("--book")
    st.add_argument("--out", default="runs/paper")
    for q in (rp, lv, st):
        q.add_argument("--spec", nargs="+", help="in place of --book: one or more strategies written inline as yaml specs")
        q.add_argument("--instruments", nargs="+", help="with --spec: the coins to run them on")
    args = ap.parse_args(argv)

    if args.cmd == "narrate":
        print("\n".join(narrate(Path(args.run), args.strategy, args.cadence, args.instrument, args.limit)))
        return 0

    if args.spec:
        if not args.instruments:
            print("--spec needs --instruments", file=sys.stderr)
            return 2
        book = book_from_specs(args.spec, args.instruments)
        print(f"[book] {book['id']}: " + ", ".join(s.id for s in book["strategies"]) + " on " + " ".join(book["instruments"]), flush=True)
    elif args.book:
        book = load_book(Path(args.book))
    else:
        print("give --book <file>, or --spec <yaml> with --instruments", file=sys.stderr)
        return 2
    if args.cmd == "status":
        print("\n".join(status_lines(book, args.out)))
        return 0

    if args.cmd == "live":
        while True:
            events = live_tick(book, args.out)
            for e in events:
                print(event_line(e), flush=True)
            print(f"[tick] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC: {len(events)} events", flush=True)
            if not args.loop:
                return 0
            width = min(feed.WIDTH_MS[s.cadence] for s in book["strategies"]) / 1000.0
            time.sleep(width - (time.time() % width) + 3.0)      # just after the next close of the fastest timeframe

    block = book.get("replay") or {}
    source = args.source or block.get("source") or "binance"
    if args.start:
        if not args.end:
            print("--start needs --end", file=sys.stderr)
            return 2
        start_ms, end_ms = feed.ms(args.start), feed.ms(args.end)
    else:
        if "slice_days" not in block:
            print("the book declares no replay slice: pass --start and --end", file=sys.stderr)
            return 2
        dirty = _git("status", "--porcelain", "--", args.book) if args.book else "inline specs"
        if dirty:
            print(f"refusing to draw the slice: {args.book} is not committed ({dirty}). "
                  "The slice comes from the hash of the committed file.", file=sys.stderr)
            return 2
        start_ms, end_ms = drawn_slice(book)
    root = repo_root() / (args.root or block.get("data_root") or "data/u10")
    label = f"replay_{feed.iso(start_ms)[:10]}_{feed.iso(end_ms)[:10]}_{source}"
    out_dir = repo_root() / args.out / book["id"] / label
    print(f"[replay] book {book['id']}: {len(book['strategies'])} strategies x {len(book['instruments'])} instruments, "
          f"{feed.iso(start_ms)} to {feed.iso(end_ms)} UTC, bars from {source}")
    meta = replay(book, source, start_ms, end_ms, root, out_dir, args.workers)
    print_cadence_table(meta["by_cadence"])
    print(f"[done] {meta['sleeves']} sleeves, {meta['round_trips']} round trips -> {out_dir}  ({meta['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
