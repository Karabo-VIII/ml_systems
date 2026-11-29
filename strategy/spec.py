"""Strategy spec v1: one declarative form for any strategy, and one reader.

A spec is plain data (a yaml mapping). The census, the replay and the live
paper loop all turn it into positions through ``evaluate`` below, so a
strategy written once runs everywhere, whether or not it is a candidate.

    rule: sma_cross                 # a rule in strategy/rules.py
    params: {fast: 10, slow: 50}
    cadence: time_15m
    side: long_flat                 # long_flat (default) or long_short
    confirm: 3                      # optional: the rule must have been on this many bars in a row
    gates:                          # optional: every gate must be on (AND)
      - {rule: price_sma, params: {n: 200}}                                        # same coin, same timeframe
      - {rule: price_sma, params: {n: 50}, cadence: time_4h}                       # a higher timeframe
      - {rule: price_sma, params: {n: 50}, cadence: time_1d, instrument: BTCUSDT}  # the market
    hold: {min_hold: 12, cooldown: 6}    # optional: stay in at least 12 bars; stay out 6 bars after an exit
    exits:                          # optional: each cuts a trade short
      - {kind: time_stop, bars: 48}
      - {kind: trail_atr, n: 14, k: 3.0}

How the parts combine, in this order, on bars that have closed:

1. The rule gives its reading on the spec's own bars.
2. ``confirm`` keeps a reading only once it has held for that many bars.
3. A gate is another rule, read on its own series. Its value at a bar is its
   reading at the last gate bar that closed at or before that bar's close
   (the as-of rule of this tree). The strategy is on only while every gate is.
   While a gate is still warming up the bar is not just off but invalid.
4. ``hold`` reshapes the trades: a minimum time in, and a wait after an exit.
5. A *trade* is an unbroken run of "on". An exit ends the trade early. After
   an exit the strategy stays out until the condition has gone off and come
   back on. Exits are judged on closes and filled at the next open, like
   every other decision; nothing is assumed about prices inside a bar.

Gates, hold and exits need ``side: long_flat``. A bare spec (rule, params,
cadence) is exactly a census strategy and keeps the census id
``label|cadence``.

A spec can also use its rule for the entry only and leave the trade to the
declared exits:

    entry: edge                     # or {kind: edge, rearm: 3}
    exits:
      - {kind: target_atr, n: 22, k: 3.0}
      - {kind: stop_atr, n: 22, k: 1.5}
      - {kind: time_stop, bars: 48}     # a time stop is mandatory

The condition is the rule after ``confirm`` and the gates, as above. An
*edge* is a bar where the condition is on and was off on each of the
``rearm`` bars before it (default 1); the first ``rearm`` bars of a history
are never an edge. Flat at an edge, the strategy enters. Once in, only the
exits end the trade: the rule going off does not, edges inside a trade are
ignored, and an edge on the bar an exit fires is not taken. An invalid bar
ends the trade. ``hold`` cannot be combined with it. Which edges are taken
depends on the trades before them, so a reading on a short history can differ
from one pass until both are flat on the same bar; the time stop bounds each
trade and the replay counts every bar that differs.

One rule is not a chart rule and is built in here, because it reads several
coins at once:

    rule: xs_rank                      # hold the coins that rose most
    params: {n: 288, k: 3, positive: false}
    cadence: time_5m
    universe: [BTCUSDT, ETHUSDT, ...]

At each close every coin of the universe is given its return over its last n
bars, read as of that close. A coin's rank is one plus the number of coins
with a strictly higher return. The coin is held while its rank is at most k
and, with ``positive: true``, its own return is above zero. The reading is
valid when the coin's own return is defined and at least five coins have one.
A book that uses it must keep more than n bars of history.

A second built-in rule reads many rules at once on the same bars:

    rule: vote                         # in while enough of the members are in
    params: {enter: 0.6, exit: 0.4}
    members: [{rule: sma_cross, params: {fast: 10, slow: 50}}, ...]

At each close the share is the number of members that are long over the
number of members. The vote turns on when the share is at least ``enter``,
turns off when it is below ``exit``, and otherwise stays as it was; with
``enter`` equal to ``exit`` it is a plain majority with no memory. It is
valid only where every member is valid. It starts off, and an invalid bar
puts it back to off.

And one gate is built in, because it reads several coins:

    gates:
      - {rule: breadth, params: {n: 200, share: 0.5}, universe: [BTCUSDT, ...]}

On the gate's bars each coin of the universe is read against its own n-bar
simple average, as of its last bar closed at or before that close. The gate
is on when the coins above their average are at least ``share`` of the coins
whose average is defined, and valid when at least five are defined.

Three things exist for analysis only. ``rule: hold`` is always long: buy and
hold, as a base to put a gate on. A gate with ``open: true`` is always on but
keeps its own warm-up, so a strategy behind it is invalid on exactly the bars
the real gate would make it invalid: the fair base to compare a gated variant
with. A gate with ``roll: 0.5`` is a placebo for the gate's timing: its on/off
path is moved round by that share, which keeps the time in and the run
lengths and puts them at the wrong times. With ``roll_within`` (a list of
``[start_ms, end_ms]`` periods) the path is moved round inside each period,
over the gate's valid bars of that period, and the warm-up stays where it is;
without it the whole series, validity included, is moved. A rolled gate reads
the future, so the paper engine refuses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from strategy import indicators as ind
from strategy import rules

Bars = dict[str, np.ndarray]
Getter = Callable[[str, str], Bars | None]

EXIT_KINDS = {
    "time_stop": ("bars",),          # out after this many bars in the trade
    "trail_pct": ("pct",),           # close at or below the trade's highest close less pct
    "trail_atr": ("n", "k"),         # close below the trade's highest close less k x ATR(n)
    "stop_loss": ("pct",),           # close at or below the trade's first close less pct
    "take_profit": ("pct",),         # close at or above the trade's first close plus pct
    "stop_atr": ("n", "k"),          # close at or below the trade's first close less k x ATR(n) at that close
    "target_atr": ("n", "k"),        # close at or above the trade's first close plus k x ATR(n) at that close
}
STATE, EDGE = "state", "edge"        # entry modes: in while the condition is on / in from an edge to a declared exit
_SHORT = {"time_1m": "1m", "time_5m": "5m", "time_15m": "15m", "time_30m": "30m", "time_1h": "1h", "time_2h": "2h",
          "time_4h": "4h", "time_6h": "6h", "time_8h": "8h", "time_1d": "1d"}


def _fmt(v) -> str:
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def setting_label(rule_name: str, params: dict) -> str:
    return f"{rule_name}({','.join(_fmt(v) for v in params.values())})"


HOLD = "hold"       # built in: always long
XS_RANK = "xs_rank"  # built in: the top k of a universe by n-bar return
VOTE = "vote"        # built in: the share of member rules that are long, with an enter/exit band
BUILT_IN = (HOLD, XS_RANK, VOTE)
BREADTH = "breadth"  # built-in gate: the share of a universe above its own n-bar average
XS_MIN_COINS = 5
_EPS = 1e-9          # a count is compared with share x number; this keeps 0.6 x 25 from missing 15


def _among(names: tuple) -> str:
    import hashlib
    return f"among[{len(names)}:{hashlib.sha256(','.join(names).encode()).hexdigest()[:6]}]"


@dataclass(frozen=True)
class Gate:
    rule: str
    params: dict
    cadence: str | None = None
    instrument: str | None = None
    roll: float = 0.0
    roll_within: tuple = ()
    open: bool = False
    universe: tuple = ()

    @property
    def tag(self) -> str:
        where = (self.instrument + ":" if self.instrument else "")
        when = ("@" + _SHORT[self.cadence] if self.cadence else "")
        placebo = (f"~roll({_fmt(self.roll)}{',in-period' if self.roll_within else ''})" if self.roll else "")
        among = _among(self.universe) if self.universe else ""
        return f"gate[{where}{setting_label(self.rule, self.params)}{among}{when}{placebo}{'~open' if self.open else ''}]"

    @property
    def needs(self) -> tuple[str, ...]:
        return () if self.rule == BREADTH else rules.RULES[self.rule].needs


@dataclass(frozen=True)
class Spec:
    rule: str
    params: dict
    cadence: str
    side: str = "long_flat"
    confirm: int = 1
    gates: tuple = ()
    hold: dict = field(default_factory=dict)
    exits: tuple = ()
    universe: tuple = ()
    members: tuple = ()
    entry: str = STATE
    rearm: int = 1

    @property
    def label(self) -> str:
        return setting_label(self.rule, self.params)

    @property
    def layered(self) -> bool:
        return bool(self.confirm > 1 or self.gates or self.hold or self.exits or self.entry == EDGE)

    @property
    def id(self) -> str:
        """Canonical name. A bare spec has the census id ``label|cadence``."""
        parts = [self.label, self.cadence]
        if self.universe:
            parts.append(_among(self.universe))
        if self.members:
            import hashlib
            import json
            body = json.dumps([[m["rule"], m["params"]] for m in self.members], sort_keys=True, separators=(",", ":"))
            parts.append(f"of[{len(self.members)}:{hashlib.sha256(body.encode()).hexdigest()[:6]}]")
        if self.confirm > 1:
            parts.append(f"confirm({self.confirm})")
        parts += [g.tag for g in self.gates]
        parts += [f"{k}({_fmt(v)})" for k, v in self.hold.items()]
        if self.entry == EDGE:
            parts.append("entry[edge]" if self.rearm == 1 else f"entry[edge,rearm({self.rearm})]")
        parts += [f"exit[{e['kind']}({','.join(_fmt(e[a]) for a in EXIT_KINDS[e['kind']])})]" for e in self.exits]
        return "|".join(parts)

    @property
    def family(self) -> str:
        if self.rule == XS_RANK:
            return "xsection"
        if self.rule == VOTE:
            return "consensus"
        return "control" if self.rule == HOLD else rules.RULES[self.rule].family

    @property
    def causal(self) -> bool:
        return not any(g.roll for g in self.gates)

    @property
    def analysis_only(self) -> bool:
        """A placebo gate reads the future, and an open gate does nothing but
        wait for its warm-up. Neither belongs in a book."""
        return any(g.roll or g.open for g in self.gates)

    @property
    def sha(self) -> str:
        """sha256 of ``json.dumps(to_dict(), sort_keys=True, separators=(",", ":"))``:
        sorted keys and the compact separators. Other separators give another hash."""
        import hashlib
        import json
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def to_dict(self) -> dict:
        d: dict = {"rule": self.rule, "params": dict(self.params), "cadence": self.cadence}
        if self.universe:
            d["universe"] = list(self.universe)
        if self.members:
            d["members"] = [{"rule": m["rule"], "params": dict(m["params"])} for m in self.members]
        if self.side != "long_flat":
            d["side"] = self.side
        if self.confirm > 1:
            d["confirm"] = self.confirm
        if self.gates:
            d["gates"] = [{"rule": g.rule, "params": dict(g.params), **({"cadence": g.cadence} if g.cadence else {}),
                           **({"instrument": g.instrument} if g.instrument else {}),
                           **({"roll": g.roll} if g.roll else {}),
                           **({"roll_within": [list(x) for x in g.roll_within]} if g.roll_within else {}),
                           **({"open": True} if g.open else {}),
                           **({"universe": list(g.universe)} if g.universe else {})} for g in self.gates]
        if self.hold:
            d["hold"] = dict(self.hold)
        if self.entry == EDGE:
            d["entry"] = EDGE if self.rearm == 1 else {"kind": EDGE, "rearm": self.rearm}
        if self.exits:
            d["exits"] = [dict(e) for e in self.exits]
        return d


def _check_params(rule_name: str, params: dict, where: str) -> None:
    """A rule's settings must be exactly the keyword arguments of its
    function. The id is built from the values only, so a misspelled name
    would otherwise keep a correct-looking id and fail only when evaluated."""
    import inspect
    want = list(inspect.signature(rules.RULES[rule_name].fn).parameters)[1:]
    if set(params) != set(want):
        raise KeyError(f"{where} {rule_name} takes {want}, got {sorted(params)}")


def from_dict(d: dict, side: str | None = None) -> Spec:
    """Read and check one spec. ``side`` is the book's default."""
    known = {"rule", "params", "cadence", "side", "confirm", "gates", "hold", "exits", "universe", "members", "entry"}
    extra = set(d) - known
    if extra:
        raise KeyError(f"unknown spec keys {sorted(extra)}")
    if d["rule"] not in BUILT_IN and d["rule"] not in rules.RULES:
        raise KeyError(f"rule {d['rule']} is not in strategy/rules.py")
    if d["rule"] not in BUILT_IN:
        _check_params(d["rule"], d.get("params") or {}, "rule")
    universe = tuple(d.get("universe") or ())
    if d["rule"] == XS_RANK:
        pr = d.get("params") or {}
        if not universe or set(pr) - {"n", "k", "positive"} or "n" not in pr or "k" not in pr:
            raise KeyError("xs_rank takes params n, k and optionally positive, and a universe")
    elif universe:
        raise KeyError("only xs_rank takes a universe")
    members = tuple({"rule": m["rule"], "params": dict(m.get("params") or {})} for m in d.get("members") or ())
    if d["rule"] == VOTE:
        pr = d.get("params") or {}
        if not members or set(pr) != {"enter", "exit"} or not 0.0 < float(pr["exit"]) <= float(pr["enter"]) <= 1.0:
            raise KeyError("vote takes members and params enter and exit with 0 < exit <= enter <= 1")
        for m in members:
            if m["rule"] not in rules.RULES:
                raise KeyError(f"vote member {m['rule']} is not in strategy/rules.py")
            _check_params(m["rule"], m["params"], "vote member")
    elif members:
        raise KeyError("only vote takes members")
    if d["cadence"] not in _SHORT:
        raise KeyError(f"unknown timeframe {d['cadence']}")
    gates = []
    for g in d.get("gates") or []:
        if set(g) - {"rule", "params", "cadence", "instrument", "roll", "roll_within", "open", "universe"}:
            raise KeyError(f"unknown gate keys in {g}")
        if g["rule"] == BREADTH:
            gp = g.get("params") or {}
            if not g.get("universe") or set(gp) != {"n", "share"} or g.get("instrument"):
                raise KeyError("a breadth gate takes a universe and params n and share, and no instrument")
        elif g.get("universe"):
            raise KeyError("only a breadth gate takes a universe")
        elif g["rule"] not in rules.RULES:
            raise KeyError(f"gate rule {g['rule']} is not in strategy/rules.py")
        else:
            _check_params(g["rule"], g.get("params") or {}, "gate")
        if g.get("cadence") and g["cadence"] not in _SHORT:
            raise KeyError(f"unknown gate timeframe {g['cadence']}")
        gates.append(Gate(g["rule"], dict(g.get("params") or {}), g.get("cadence"), g.get("instrument"), float(g.get("roll") or 0.0),
                          tuple((int(a), int(b)) for a, b in g.get("roll_within") or ()), bool(g.get("open")),
                          tuple(g.get("universe") or ())))
    exits = []
    for e in d.get("exits") or []:
        if e.get("kind") not in EXIT_KINDS:
            raise KeyError(f"unknown exit kind {e.get('kind')}; known: {sorted(EXIT_KINDS)}")
        missing = [a for a in EXIT_KINDS[e["kind"]] if a not in e]
        if missing or set(e) - {"kind", *EXIT_KINDS[e["kind"]]}:
            raise KeyError(f"exit {e['kind']} takes exactly {EXIT_KINDS[e['kind']]}")
        exits.append(dict(e))
    hold = dict(d.get("hold") or {})
    if set(hold) - {"min_hold", "cooldown"}:
        raise KeyError("hold takes min_hold and cooldown")
    en = d.get("entry") or STATE
    if isinstance(en, dict):
        if set(en) - {"kind", "rearm"}:
            raise KeyError("entry takes kind and rearm")
        entry, rearm = en.get("kind", EDGE), int(en.get("rearm", 1))
    else:
        entry, rearm = str(en), 1
    if entry not in (STATE, EDGE) or rearm < 1 or (entry == STATE and rearm != 1):
        raise ValueError("entry is 'state' or 'edge'; rearm is a whole number of bars, at least 1, and goes with edge")
    spec = Spec(d["rule"], dict(d.get("params") or {}), d["cadence"], d.get("side") or side or "long_flat",
                int(d.get("confirm") or 1), tuple(gates), hold, tuple(exits), universe, members, entry, rearm)
    if spec.side not in ("long_flat", "long_short"):
        raise ValueError("side must be long_flat or long_short")
    if (spec.layered or spec.rule == VOTE) and spec.side != "long_flat":
        raise ValueError("confirm, gates, hold, exits, entry: edge and vote need side: long_flat")
    if entry == EDGE:
        if hold:
            raise ValueError("entry: edge cannot be combined with hold")
        if not any(e["kind"] == "time_stop" and int(e["bars"]) >= 1 for e in exits):
            raise ValueError("entry: edge needs a time_stop exit, so that every trade ends")
    return spec


def bare(rule_name: str, params: dict, cadence: str, side: str = "long_flat") -> Spec:
    return Spec(rule_name, dict(params), cadence, side)


def series_needed(spec: Spec, instrument: str) -> list[tuple[str, str]]:
    """Every (instrument, timeframe) the spec reads, its own bars first."""
    out = [(instrument, spec.cadence)]
    out += [(u, spec.cadence) for u in spec.universe if u != instrument]
    for g in spec.gates:
        for who in (g.instrument or instrument,) + g.universe:
            key = (who, g.cadence or spec.cadence)
            if key not in out:
                out.append(key)
    return out


def columns_needed(spec: Spec) -> tuple[str, ...]:
    if spec.rule == VOTE:
        extra = tuple(dict.fromkeys(c for m in spec.members for c in rules.RULES[m["rule"]].needs))
    else:
        extra = () if spec.rule in BUILT_IN else rules.RULES[spec.rule].needs
    return ("open", "high", "low", "close") + extra


# --------------------------------------------------------------------------
# run arithmetic, exact
# --------------------------------------------------------------------------

def run_starts(on: np.ndarray) -> np.ndarray:
    """For each bar, the index of the first bar of the run of ``on`` it is in
    (meaningless where ``on`` is False)."""
    idx = np.arange(on.size)
    first = on & ~np.r_[False, on[:-1]]
    return np.maximum.accumulate(np.where(first, idx, 0))


def _seg_cummax(x: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Running maximum of ``x`` that restarts at every new value of
    ``start``. Done on integer ranks, so it is exact and gives the same
    answer on a shorter history."""
    u, inv = np.unique(x, return_inverse=True)
    seg = np.cumsum(np.r_[0, start[1:] != start[:-1]]).astype(np.int64)
    k = inv.astype(np.int64) + seg * (u.size + 1)
    return u[np.maximum.accumulate(k) - seg * (u.size + 1)]


def apply_hold(on: np.ndarray, min_hold: int = 0, cooldown: int = 0) -> np.ndarray:
    """Stay in at least ``min_hold`` bars from an entry, and stay out
    ``cooldown`` bars after an exit. One pass over the changes of ``on``."""
    if not (min_hold or cooldown) or not on.any():
        return on.copy()
    out = np.zeros(on.size, dtype=bool)
    n = on.size
    edges = np.flatnonzero(on != np.r_[False, on[:-1]])          # starts and ends alternate
    starts, ends = edges[0::2], np.r_[edges[1::2], n][: edges[0::2].size]
    in_until = -1                                                 # first bar we are out again
    free_at = 0                                                   # first bar an entry is allowed
    for s, e in zip(starts, ends):
        if s <= in_until:                                         # still in from the last entry
            in_until = max(in_until, e)
            out[s:in_until] = True
            free_at = in_until + cooldown
            continue
        s2 = max(s, free_at)
        if s2 >= e:
            continue                                              # the whole run falls in the wait
        in_until = max(e, s2 + min_hold) if min_hold else e
        in_until = min(in_until, n)
        out[s2:in_until] = True
        free_at = in_until + cooldown
    return out


def apply_exits(on: np.ndarray, bars: Bars, exits: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Cut each run of ``on`` at its first exit. Returns (position, ok) where
    ``ok`` is False on bars whose exit inputs are still warming up."""
    ok = np.ones(on.size, dtype=bool)
    if not exits or not on.any():
        return on.copy(), ok
    start = run_starts(on)
    close = bars["close"]
    bars_in = np.arange(on.size) - start
    hit = np.zeros(on.size, dtype=bool)
    hwm = None
    for e in exits:
        kind = e["kind"]
        if kind == "time_stop":
            hit |= bars_in >= int(e["bars"])
            continue
        if kind in ("trail_pct", "trail_atr") and hwm is None:
            hwm = _seg_cummax(np.where(on, close, -np.inf), start)
        if kind == "trail_pct":
            hit |= close <= hwm * (1.0 - float(e["pct"]))
        elif kind == "trail_atr":
            a = ind.atr(bars["high"], bars["low"], close, int(e["n"]))
            ok &= np.isfinite(a)
            hit |= np.isfinite(a) & (close < hwm - float(e["k"]) * np.where(np.isfinite(a), a, 0.0))
        elif kind == "stop_loss":
            hit |= close <= close[start] * (1.0 - float(e["pct"]))
        elif kind == "take_profit":
            hit |= close >= close[start] * (1.0 + float(e["pct"]))
        elif kind in ("stop_atr", "target_atr"):
            a = ind.atr(bars["high"], bars["low"], close, int(e["n"]))
            ok &= np.isfinite(a)
            step = float(e["k"]) * np.where(np.isfinite(a), a, 0.0)[start]      # ATR at the trade's first close
            hit |= np.isfinite(a[start]) & ((close <= close[start] - step) if kind == "stop_atr" else (close >= close[start] + step))
    hit &= on
    done = _seg_cummax(hit.astype(np.float64), start) > 0          # once out, out for the rest of the run
    return on & ~done, ok


def edges(on: np.ndarray, rearm: int = 1) -> np.ndarray:
    """Bars where ``on`` is True and was False on each of the ``rearm`` bars
    before. The first ``rearm`` bars are never an edge: what came before them
    is not known."""
    idx = np.arange(on.size)
    last_on = np.maximum.accumulate(np.where(on, idx, -1))         # the last on bar at or before each bar
    before = np.r_[-1, last_on[:-1]]                                # the last on bar before each bar
    return on & (idx - before > rearm) & (idx >= rearm)


def apply_edge(on: np.ndarray, ok: np.ndarray, bars: Bars, exits: tuple, rearm: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Entry-only trades: in from an edge of ``on`` until the first declared
    exit, whatever ``on`` does meanwhile. Returns (position, ok) like
    ``apply_exits``. One step per trade, in time order, because whether an
    edge is taken depends on the trade before it."""
    n = on.size
    close = bars["close"]
    good = np.ones(n, dtype=bool)
    atr: dict[int, np.ndarray] = {}
    for e in exits:
        if "n" in e and int(e["n"]) not in atr:
            atr[int(e["n"])] = ind.atr(bars["high"], bars["low"], close, int(e["n"]))
            good &= np.isfinite(atr[int(e["n"])])
    live = ok & good
    cap = min(int(e["bars"]) for e in exits if e["kind"] == "time_stop")
    pos = np.zeros(n, dtype=bool)
    cand = np.flatnonzero(edges(on, rearm) & live)
    i = 0
    while i < cand.size:
        s = int(cand[i])
        hi = min(s + cap, n - 1)
        c = close[s:hi + 1]
        hit = ~live[s:hi + 1]                                       # an invalid bar ends the trade
        if s + cap <= n - 1:
            hit[cap] = True                                         # the time stop
        hwm = None
        for e in exits:
            kind = e["kind"]
            if kind == "time_stop":
                continue
            if kind in ("trail_pct", "trail_atr") and hwm is None:
                hwm = np.maximum.accumulate(c)
            if kind == "trail_pct":
                hit |= c <= hwm * (1.0 - float(e["pct"]))
            elif kind == "trail_atr":
                hit |= c < hwm - float(e["k"]) * atr[int(e["n"])][s:hi + 1]
            elif kind == "stop_loss":
                hit |= c <= c[0] * (1.0 - float(e["pct"]))
            elif kind == "take_profit":
                hit |= c >= c[0] * (1.0 + float(e["pct"]))
            elif kind == "stop_atr":
                hit |= c <= c[0] - float(e["k"]) * atr[int(e["n"])][s]
            elif kind == "target_atr":
                hit |= c >= c[0] + float(e["k"]) * atr[int(e["n"])][s]
        hit[0] = False                                              # nothing ends a trade on the bar that decides it
        if not hit.any():
            pos[s:] = True                                          # still open at the end of the history
            break
        j = s + int(np.argmax(hit))
        pos[s:j] = True
        i = int(np.searchsorted(cand, j, side="right"))             # the next edge after the exit bar
    return pos, good


# --------------------------------------------------------------------------
# the reader
# --------------------------------------------------------------------------

def xs_rank(spec: Spec, instrument: str, get: Getter) -> tuple[np.ndarray, np.ndarray]:
    """The cross-sectional rule on one coin's bars: held while its n-bar
    return ranks in the top k of the universe, each coin read as of the close."""
    bars = get(instrument, spec.cadence)
    ts = bars["ts_ms"]
    n, k = int(spec.params["n"]), int(spec.params["k"])
    cols, own = [], None
    for u in dict.fromkeys(spec.universe + (instrument,)):
        ub = bars if u == instrument else get(u, spec.cadence)
        if ub is None or ub["ts_ms"].size == 0:
            continue
        r = ub["close"] / ind.shift(ub["close"], n) - 1.0
        at = np.searchsorted(ub["ts_ms"], ts, side="right") - 1          # the coin's last bar closed at or before this close
        col = np.where(at >= 0, r[np.clip(at, 0, None)], np.nan)
        if u == instrument:
            own = col
        cols.append(col)
    R = np.array(cols)
    with np.errstate(invalid="ignore"):
        rank = 1 + (R > own[None, :]).sum(axis=0)
        valid = np.isfinite(own) & (np.isfinite(R).sum(axis=0) >= XS_MIN_COINS)
        on = valid & (rank <= k)
        if spec.params.get("positive"):
            on &= own > 0
    return on.astype(np.int8), valid


def vote(spec: Spec, bars: Bars) -> tuple[np.ndarray, np.ndarray]:
    """The consensus of the member rules on one series: on from a close where
    the long share reaches ``enter`` until one where it falls below ``exit``.
    An invalid bar puts it back to off."""
    n = bars["close"].size
    count = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    for m in spec.members:
        s, v = rules.compute(m["rule"], m["params"], bars)
        count += s > 0
        valid &= v
    k = len(spec.members)
    enter = valid & (count >= float(spec.params["enter"]) * k - _EPS)
    leave = ~valid | (count < float(spec.params["exit"]) * k - _EPS)
    on = ind.latch(enter, leave) & valid
    return on.astype(np.int8), valid


def breadth(g: Gate, gb: Bars, cadence: str, get: Getter) -> tuple[np.ndarray, np.ndarray]:
    """The breadth gate on the gate's own bars ``gb``: (on, valid)."""
    ts = gb["ts_ms"]
    up = np.zeros(ts.size, dtype=np.int64)
    known = np.zeros(ts.size, dtype=np.int64)
    for u in g.universe:
        ub = get(u, cadence)
        if ub is None or ub["ts_ms"].size == 0:
            continue
        s, v = rules.compute("price_sma", {"n": int(g.params["n"])}, ub)
        at = np.searchsorted(ub["ts_ms"], ts, side="right") - 1         # the coin's last bar closed at or before this close
        i = np.clip(at, 0, None)
        k = (at >= 0) & v[i]
        known += k
        up += k & (s[i] > 0)
    valid = known >= XS_MIN_COINS
    on = valid & (up >= float(g.params["share"]) * known - _EPS)
    return on.astype(np.int8), valid


def evaluate(spec: Spec, instrument: str, get: Getter) -> tuple[np.ndarray, np.ndarray]:
    """The spec's reading on every bar of its own series: ``state`` in
    {+1, 0, -1} and ``valid`` (False while any input is warming up or a gate
    series has no closed bar yet).

    ``get(instrument, cadence)`` returns closed bars in time order, or None.
    Hand it a history that ends now and the last element is the live reading.
    """
    bars = get(instrument, spec.cadence)
    if spec.rule == HOLD:
        state = np.ones(bars["close"].size, dtype=np.int8)
        valid = np.ones(bars["close"].size, dtype=bool)
    elif spec.rule == XS_RANK:
        state, valid = xs_rank(spec, instrument, get)
    elif spec.rule == VOTE:
        state, valid = vote(spec, bars)
    else:
        state, valid = rules.compute(spec.rule, spec.params, bars)
    if not spec.layered:
        return state, valid
    on = state > 0
    if spec.confirm > 1:
        on &= (np.arange(on.size) - run_starts(on) + 1) >= spec.confirm
    ok = valid.copy()
    ts = bars["ts_ms"]
    for g in spec.gates:
        gb = get(g.instrument or instrument, g.cadence or spec.cadence)
        if gb is None or gb["ts_ms"].size == 0:
            ok[:] = False
            continue
        if g.rule == BREADTH:
            gs, gv = breadth(g, gb, g.cadence or spec.cadence, get)
        else:
            gs, gv = rules.compute(g.rule, g.params, gb)
        if g.open:                                                 # always on, with the gate's own warm-up
            gs = gv.astype(np.int8)
        if g.roll and g.roll_within:                               # placebo, moved round inside each period
            gs = gs.copy()
            gts = gb["ts_ms"]
            for a, b in g.roll_within:
                idx = np.flatnonzero(gv & (gts > a) & (gts <= b))
                if idx.size:
                    gs[idx] = np.roll(gs[idx], int(round(g.roll * idx.size)))
        elif g.roll:                                               # placebo, the whole series moved round
            k = int(round(g.roll * gs.size))
            gs, gv = np.roll(gs, k), np.roll(gv, k)
        at = np.searchsorted(gb["ts_ms"], ts, side="right") - 1    # last gate bar closed at or before this close
        has = at >= 0
        g_on = np.zeros(on.size, dtype=bool)
        g_ok = np.zeros(on.size, dtype=bool)
        g_on[has] = gs[at[has]] > 0
        g_ok[has] = gv[at[has]]
        on &= g_on
        ok &= g_ok
    on &= ok
    if spec.hold:
        on = apply_hold(on, int(spec.hold.get("min_hold", 0)), int(spec.hold.get("cooldown", 0)))
    if spec.entry == EDGE:
        pos, ex_ok = apply_edge(on, ok, bars, spec.exits, spec.rearm)
    else:
        pos, ex_ok = apply_exits(on, bars, spec.exits)
    ok &= ex_ok
    pos &= ok
    return pos.astype(np.int8), ok


def reading(spec: Spec, instrument: str, get: Getter) -> int:
    """The spec's reading at the last closed bar: +1, 0 or -1."""
    state, _ = evaluate(spec, instrument, get)
    return int(state[-1])


def usable(spec: Spec, instrument: str, get: Getter) -> bool:
    """Does every series the spec reads exist and carry the columns it needs?"""
    bars = get(instrument, spec.cadence)
    if bars is None or any(c not in bars for c in columns_needed(spec)):
        return False
    for g in spec.gates:
        gb = get(g.instrument or instrument, g.cadence or spec.cadence)
        if gb is None or any(c not in gb for c in ("open", "high", "low", "close") + g.needs):
            return False
    return True
