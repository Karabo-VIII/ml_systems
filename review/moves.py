"""The move finder: a fixed rule that cuts a price series into moves, for describing
what was available. It looks ahead by design (a turning point is known only after
the reversal), so nothing in strategy/ may import it.

Rule, the same for every coin and every scale:

  On the scale's closes, a zigzag with a reversal of K x ATR(22) of the scale's
  own bars. In a rise, the running highest close is the candidate peak; the peak
  is confirmed when a close falls K x ATR (ATR read at the peak bar) below it.
  Falls mirror. The first move starts once the closes have spanned K x ATR.

  Each leg runs from one turning close to the next. Its size in ATR units is
  |close_end - close_start| / the median ATR(22) over the leg's bars (the median,
  so a crash bar's ATR at a turning point does not shrink the next leg). Labels:
    up / down   size >= BIG x K ATR    a real move, whatever its path
    chop        otherwise              a swing that only just cleared the reversal,
                                       the back and forth of a range

  The last leg, still unconfirmed at the end of the data, is kept and flagged open.

Scales, named by what their legs last (ETH, BTC and DOGE 2020-22): 15m bars give
moves of about a day, 1h of a few days, 4h of one to three weeks, 1d of months.
K = 4 and BIG = 2 are declared, not fitted to any strategy's results.
"""
from __future__ import annotations

import numpy as np

K = 4.0
BIG = 2.0
ATR_N = 22
SCALES = {"day": "time_15m", "days": "time_1h", "weeks": "time_4h", "months": "time_1d"}


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = ATR_N) -> np.ndarray:
    """Wilder ATR, seeded by the mean of the first n true ranges (as strategy.indicators)."""
    pc = np.r_[np.nan, close[:-1]]
    tr = np.fmax(high - low, np.fmax(np.abs(high - pc), np.abs(low - pc)))
    tr[0] = high[0] - low[0]
    out = np.full(close.size, np.nan)
    if close.size < n:
        return out
    out[n - 1] = tr[:n].mean()
    a = 1.0 / n
    for t in range(n, close.size):
        out[t] = out[t - 1] + a * (tr[t] - out[t - 1])
    return out


def pivots(close: np.ndarray, a: np.ndarray, k: float = K) -> tuple[list[int], int]:
    """Turning closes of the zigzag, and the index of the last (unconfirmed) extreme."""
    s = int(np.argmax(np.isfinite(a)))
    piv: list[int] = []
    mode, hi, lo, ext = 0, s, s, s
    for t in range(s + 1, close.size):
        c = close[t]
        if mode == 0:
            if c > close[hi]:
                hi = t
            if c < close[lo]:
                lo = t
            if close[hi] - close[lo] >= k * a[t]:
                if hi > lo:
                    piv, mode, ext = [lo], 1, hi
                else:
                    piv, mode, ext = [hi], -1, lo
        elif mode == 1:
            if c >= close[ext]:
                ext = t
            elif close[ext] - c >= k * a[ext]:
                piv.append(ext)
                mode, ext = -1, t
        else:
            if c <= close[ext]:
                ext = t
            elif c - close[ext] >= k * a[ext]:
                piv.append(ext)
                mode, ext = 1, t
    return piv, ext


def legs(bars: dict, k: float = K, big: float = BIG) -> list[dict]:
    """The moves of one series: start and end close stamps, prices, bars, t, label."""
    c = bars["close"]
    a = atr(bars["high"], bars["low"], c)
    piv, ext = pivots(c, a, k)
    if not piv:
        return []
    marks = piv + ([ext] if ext > piv[-1] else [])
    out = []
    for j in range(len(marks) - 1):
        i0, i1 = marks[j], marks[j + 1]
        n = i1 - i0
        am = float(np.nanmedian(a[i0:i1 + 1]))
        size = abs(c[i1] - c[i0]) / am if am > 0 else 0.0
        label = "chop" if size < big * k else "up" if c[i1] > c[i0] else "down"
        out.append({"i0": int(i0), "i1": int(i1), "t0": int(bars["ts_ms"][i0]), "t1": int(bars["ts_ms"][i1]),
                    "c0": float(c[i0]), "c1": float(c[i1]), "move": float(c[i1] / c[i0] - 1.0), "bars": int(n),
                    "atr_median": am,
                    "size_atr": float(size), "label": label, "open": j == len(marks) - 2 and marks[-1] == ext and ext not in piv})
    return out
