"""Score a strategy's position path against the moves the move finder found.

Input per coin: the strategy's own bars, the position held in each bar (decided at the close
before), the engine's net return per bar, and the legs of one scale for the same coin. Nothing
here decides a position, so the look-ahead in the legs cannot leak into a strategy.

Per leg (the strategy's bars stamped in (leg start close, leg end close]):
  move      ln(close_end / close_start) of the leg
  result    sum of ln(1 + net) over the leg's bars (after costs)
  part      share of the leg's bars held
  ceiling   part x move: what holding the same share of the leg evenly would make (log)
  lag       up legs: share of the leg's log move already gone at the first fill in it
            (0 if already in at the start; 1 if never in)
  left      up legs: share of the leg's log move still to come after the last exit in it
            (0 if still in at the end)
  losers    trips that opened and closed inside the leg with a loss: count and summed log result
  cost      sum of |change in position| x rate over the leg's bars
"""
from __future__ import annotations

import numpy as np


def score(sbars: dict, held: np.ndarray, net: np.ndarray, legs: list[dict], rate: float) -> list[dict]:
    ts, o = sbars["ts_ms"], sbars["open"]
    lnet = np.log1p(np.maximum(net, -0.999999))
    cs = np.r_[0.0, np.cumsum(lnet)]
    hc = np.r_[0.0, np.cumsum(held)]
    prev = np.r_[0.0, held[:-1]]
    dpos = np.abs(held - prev)
    cc = np.r_[0.0, np.cumsum(dpos)]
    ent = np.flatnonzero((held != 0) & (prev == 0))
    ext = np.flatnonzero((held == 0) & (prev != 0))
    rows = []
    for L in legs:
        i = int(np.searchsorted(ts, L["t0"], side="right"))
        j = int(np.searchsorted(ts, L["t1"], side="right"))
        if j - i < 1:
            continue
        mv = float(np.log(L["c1"] / L["c0"]))
        res = float(cs[j] - cs[i])
        part = float((hc[j] - hc[i]) / (j - i))
        r = {"t0": L["t0"], "t1": L["t1"], "label": L["label"], "move": mv, "result": res, "part": part,
             "ceiling": part * mv, "bars": j - i, "cost": float((cc[j] - cc[i]) * rate)}
        hw = held[i:j]
        on = np.flatnonzero(hw > 0)
        if L["label"] == "up" and mv > 0:
            if on.size == 0:
                r["lag"], r["left"] = 1.0, 1.0
            else:
                f, g = i + int(on[0]), i + int(on[-1])
                r["lag"] = 0.0 if (f == i and i > 0 and held[i - 1] > 0) else float(np.log(o[f] / L["c0"]) / mv)
                r["left"] = 0.0 if g == j - 1 else float(np.log(L["c1"] / o[g + 1]) / mv) if g + 1 < o.size else 0.0
        e_in = ent[(ent >= i) & (ent < j)]
        losers_n, losers_sum = 0, 0.0
        for e in e_in:
            x = ext[ext > e]
            if x.size and x[0] < j:
                tr = float(cs[x[0] + 1] - cs[e])
                if tr < 0:
                    losers_n += 1
                    losers_sum += tr
        r["losers"], r["losers_sum"] = losers_n, losers_sum
        rows.append(r)
    return rows


def score_arrays(sbars: dict, held: np.ndarray, net: np.ndarray, legs: list[dict], rate: float) -> dict:
    """``score`` for all legs at once, as arrays (same definitions)."""
    ts, o = sbars["ts_ms"], sbars["open"]
    n = ts.size
    if not legs:
        return {}
    t0 = np.array([L["t0"] for L in legs]); t1 = np.array([L["t1"] for L in legs])
    c0 = np.array([L["c0"] for L in legs]); c1 = np.array([L["c1"] for L in legs])
    lab = np.array([L["label"] for L in legs])
    i = np.searchsorted(ts, t0, side="right"); j = np.searchsorted(ts, t1, side="right")
    keep = j - i >= 1
    i, j, c0, c1, lab, t0, t1 = i[keep], j[keep], c0[keep], c1[keep], lab[keep], t0[keep], t1[keep]
    lnet = np.log1p(np.maximum(net, -0.999999))
    cs = np.r_[0.0, np.cumsum(lnet)]
    hc = np.r_[0.0, np.cumsum(held)]
    prev = np.r_[0.0, held[:-1]]
    cc = np.r_[0.0, np.cumsum(np.abs(held - prev))]
    mv = np.log(c1 / c0)
    res = cs[j] - cs[i]
    part = (hc[j] - hc[i]) / (j - i)
    on = held > 0
    idx = np.arange(n)
    nxt = np.minimum.accumulate(np.where(on, idx, n)[::-1])[::-1]          # first held bar at or after k
    prv = np.maximum.accumulate(np.where(on, idx, -1))                     # last held bar at or before k
    f = nxt[i]; g = prv[j - 1]
    any_in = f < j
    already = (i > 0) & on[np.maximum(i - 1, 0)] & (f == i)
    lag = np.where(any_in, np.where(already, 0.0, np.log(o[np.minimum(f, n - 1)] / c0) / np.where(mv != 0, mv, np.nan)), 1.0)
    gx = np.minimum(g + 1, n - 1)
    left = np.where(any_in, np.where(g == j - 1, 0.0, np.log(c1 / o[gx]) / np.where(mv != 0, mv, np.nan)), 1.0)
    # trips fully inside a leg: entries in [i, j) whose exit is before j
    ent = np.flatnonzero(on & (prev == 0)); ext = np.flatnonzero((~on) & (prev != 0))
    ext = ext[ext > ent[0]] if ent.size else ext
    k = min(ent.size, ext.size); ent, ext = ent[:k], ext[:k]
    tr = cs[ext + 1] - cs[ent]
    neg = np.r_[0.0, np.cumsum(np.where(tr < 0, tr, 0.0))]
    negn = np.r_[0, np.cumsum(tr < 0)]
    a = np.searchsorted(ent, i, side="left")                                # first trip entering at or after i
    b = np.searchsorted(ext, j, side="left")                                # trips with exit before j
    b = np.maximum(b, a)
    return {"t0": t0, "t1": t1, "label": lab, "move": mv, "result": res, "part": part, "ceiling": part * mv,
            "bars": j - i, "cost": (cc[j] - cc[i]) * rate, "lag": lag, "left": left,
            "losers": negn[b] - negn[a], "losers_sum": neg[b] - neg[a]}


def summary(rows: list[dict]) -> dict:
    """Pool leg rows (one strategy at one timeframe, many coins) into its opportunity profile."""
    up = [r for r in rows if r["label"] == "up"]
    dn = [r for r in rows if r["label"] == "down"]
    ch = [r for r in rows if r["label"] == "chop"]
    U = sum(r["move"] for r in up)
    D = sum(r["move"] for r in dn)
    out = {"up_legs": len(up), "down_legs": len(dn), "chop_legs": len(ch)}
    if up:
        bars = sum(r["bars"] for r in up)
        out.update(
            up_capture=sum(r["result"] for r in up) / U if U else float("nan"),
            up_part=sum(r["part"] * r["bars"] for r in up) / bars,
            up_ceiling=sum(r["ceiling"] for r in up) / U if U else float("nan"),
            up_caught=float(np.mean([r["part"] > 0 for r in up])),
            up_lag=sum(r["lag"] * r["move"] for r in up) / U if U else float("nan"),
            up_left=sum(r["left"] * r["move"] for r in up) / U if U else float("nan"),
            up_losers=sum(r["losers"] for r in up),
        )
    if dn:
        out.update(down_taken=sum(r["result"] for r in dn) / D if D else float("nan"),
                   down_part=sum(r["part"] * r["bars"] for r in dn) / sum(r["bars"] for r in dn))
    if ch:
        out.update(chop_result=sum(r["result"] for r in ch), chop_cost=sum(r["cost"] for r in ch),
                   chop_part=sum(r["part"] * r["bars"] for r in ch) / sum(r["bars"] for r in ch))
    return out
