"""The horizon profile of a strategy, from its round trips.

How long a trip lasts is known only once it is over: a trend rule cuts losers short and lets
winners run by construction, so "short trips lose" describes the rule, it is not a filter anyone
can apply at entry. The profile says what kind of strategy it is.

Bands, in clock time held: under 2h, 2h to 1 day, 1 to 7 days, over 7 days.
  typical hold    median hours over all trips (count-weighted)
  money hold      median hours with each winning trip weighted by its gain: half of all
                  gains came from trips held at least this long
  winners/losers  median hours of each
  top tenth       share of the summed gains made by the best tenth of trips
  whipsaw rides   share of winners whose worst point came before their best and was at
                  least one ATR deep: winners that survived a shake-out first
  class           the band holding the largest share of the gains
"""
from __future__ import annotations

import numpy as np

BANDS = [("under 2h", 0, 2), ("2h-1d", 2, 24), ("1-7d", 24, 168), ("over 7d", 168, float("inf"))]


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    if x.size == 0 or w.sum() <= 0:
        return float("nan")
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def profile(hours: np.ndarray, net: np.ndarray, mae: np.ndarray | None = None, mfe_first: np.ndarray | None = None,
            atr_frac: np.ndarray | None = None) -> dict:
    hours = np.asarray(hours, float)
    net = np.asarray(net, float)
    n = net.size
    if n == 0:
        return {"trips": 0}
    win = net > 0
    gains = np.where(win, net, 0.0)
    out = {"trips": n, "win_rate": float(win.mean()), "expectancy": float(net.mean()),
           "avg_win": float(net[win].mean()) if win.any() else float("nan"),
           "avg_loss": float(net[~win].mean()) if (~win).any() else float("nan"),
           "typical_hold_h": float(np.median(hours)), "money_hold_h": weighted_median(hours, gains),
           "winners_hold_h": float(np.median(hours[win])) if win.any() else float("nan"),
           "losers_hold_h": float(np.median(hours[~win])) if (~win).any() else float("nan")}
    k = max(1, int(np.ceil(0.1 * n)))
    top = np.sort(net)[::-1][:k]
    out["top_tenth_share"] = float(top[top > 0].sum() / gains.sum()) if gains.sum() > 0 else float("nan")
    bands = []
    for name, lo, hi in BANDS:
        m = (hours >= lo) & (hours < hi)
        bands.append({"band": name, "trips": int(m.sum()), "wins": int((m & win).sum()), "sum": float(net[m].sum()),
                      "gain_share": float(gains[m].sum() / gains.sum()) if gains.sum() > 0 else float("nan")})
    out["bands"] = bands
    out["class"] = max(bands, key=lambda b: (b["gain_share"] if np.isfinite(b["gain_share"]) else -1))["band"]
    if mae is not None and mfe_first is not None and atr_frac is not None:
        deep = np.asarray(mae) <= -np.asarray(atr_frac)
        rides = win & ~np.asarray(mfe_first, bool) & deep
        out["whipsaw_rides"] = float(rides.sum() / win.sum()) if win.any() else float("nan")
    return out
