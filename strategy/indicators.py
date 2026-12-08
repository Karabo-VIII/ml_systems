"""Indicator primitives for strategy/rules.py.

Every function is causal: the value at index t is computed from inputs at
indices <= t only. Warm-up values are NaN, never 0. Inputs and outputs are
one-dimensional float64 numpy arrays for one instrument in time order.

Rolling and exponential windows run in polars (a NaN input is treated as
missing, so one bad bar does not poison the rest of the series). Recursive
indicators that polars does not have are plain loops.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

# Windowed numpy indicators work on blocks of rows, sized so one block holds
# at most _BLOCK_CELLS window cells (about 32 MB of float64), whatever the
# window length. A fixed row count blew up memory on long windows.
_BLOCK_CELLS = 4_000_000


def _rows_per_block(width: int) -> int:
    return max(1, _BLOCK_CELLS // width)


def _ser(x: np.ndarray) -> pl.Series:
    return pl.Series(np.asarray(x, dtype=np.float64)).fill_nan(None)


def _out(s: pl.Series) -> np.ndarray:
    return np.asarray(s.to_numpy(), dtype=np.float64)


def sma(x: np.ndarray, n: int) -> np.ndarray:
    return _out(_ser(x).rolling_mean(window_size=n))


def rolling_sum(x: np.ndarray, n: int) -> np.ndarray:
    return _out(_ser(x).rolling_sum(window_size=n))


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    return _out(_ser(x).rolling_max(window_size=n))


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    return _out(_ser(x).rolling_min(window_size=n))


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    """Population standard deviation (ddof=0), the Bollinger convention."""
    return _out(_ser(x).rolling_std(window_size=n, ddof=0))


def rolling_quantile(x: np.ndarray, n: int, q: float) -> np.ndarray:
    return _out(_ser(x).rolling_quantile(quantile=q, interpolation="linear", window_size=n))


def _smoothed(x: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Exponential smoothing seeded by the plain mean of the first n values.

    The seed sits on the n-th defined bar; everything before it is warm-up.
    Seeding with the mean (the textbook and Wilder convention) leaves a much
    smaller start-up transient than seeding with the first value.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    fin = np.isfinite(x)
    if int(fin.sum()) < n:
        return out
    first = int(np.argmax(fin))
    seed_at = first + n - 1
    if seed_at >= x.size or not fin[first : seed_at + 1].all():
        return out
    y = x[seed_at:].copy()
    y[0] = x[first : seed_at + 1].mean()
    out[seed_at:] = _out(_ser(y).ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True))
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """Exponential average, alpha = 2/(n+1), seeded by the mean of the first n."""
    return _smoothed(x, n, 2.0 / (n + 1.0))


def rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder smoothing, alpha = 1/n, seeded by the mean of the first n."""
    return _smoothed(x, n, 1.0 / n)


def wma(x: np.ndarray, n: int) -> np.ndarray:
    """Linearly weighted average, weight n on the newest bar."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if x.size < n:
        return out
    w = np.arange(n, 0, -1, dtype=np.float64)  # w[j] multiplies x[t-j]
    out[n - 1 :] = np.convolve(x, w, mode="valid") / w.sum()
    return out


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """Value k bars ago (k >= 0). The first k values are NaN."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if k == 0:
        return x.copy()
    if k < x.size:
        out[k:] = x[:-k]
    return out


def diff(x: np.ndarray, k: int = 1) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) - shift(x, k)


def safe_div(a: np.ndarray, b: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """a / b where b is non-zero and both are finite; ``fill`` where b == 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(b)
    nz = ok & (b != 0)
    np.divide(a, b, out=out, where=nz)
    out[ok & (b == 0)] = fill
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    pc = shift(close, 1)
    tr = np.maximum(high - low, np.maximum(np.abs(high - pc), np.abs(low - pc)))
    tr[0] = high[0] - low[0]
    return tr


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    return rma(true_range(high, low, close), n)


def rsi(close: np.ndarray, n: int) -> np.ndarray:
    """Wilder RSI. 100 when there were no losses in the smoothing memory."""
    d = diff(close)
    gain = np.where(d > 0, d, 0.0)
    loss = np.where(d < 0, -d, 0.0)
    gain[~np.isfinite(d)] = np.nan
    loss[~np.isfinite(d)] = np.nan
    ag = rma(gain, n)
    al = rma(loss, n)
    rs = safe_div(ag, al, fill=np.inf)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[(ag == 0) & (al == 0)] = 50.0
    return out


def stoch_k(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    """Raw %K in [0, 100]; 50 when the n-bar range is zero."""
    hh = rolling_max(high, n)
    ll = rolling_min(low, n)
    return 100.0 * safe_div(close - ll, hh - ll, fill=0.5)


def typical(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    return (high + low + close) / 3.0


def rolling_mad(x: np.ndarray, n: int) -> np.ndarray:
    """Mean absolute deviation from the window's own mean (the CCI divisor)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    if x.size < n:
        return out
    rows = _rows_per_block(n)
    for start in range(0, x.size - n + 1, rows):
        stop = min(start + rows, x.size - n + 1)
        win = sliding_window_view(x[start : stop + n - 1], n)
        m = win.mean(axis=1, keepdims=True)
        out[start + n - 1 : stop + n - 1] = np.abs(win - m).mean(axis=1)
    return out


def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    tp = typical(high, low, close)
    return safe_div(tp - sma(tp, n), 0.015 * rolling_mad(tp, n), fill=0.0)


def bars_since_extreme(x: np.ndarray, n: int, kind: str) -> np.ndarray:
    """Bars since the highest (or lowest) value in the last n+1 bars.

    A tie resolves to the most recent bar.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    w = n + 1
    if x.size < w:
        return out
    rows = _rows_per_block(w)
    for start in range(0, x.size - w + 1, rows):
        stop = min(start + rows, x.size - w + 1)
        win = sliding_window_view(x[start : stop + w - 1], w)[:, ::-1]
        idx = np.argmax(win, axis=1) if kind == "max" else np.argmin(win, axis=1)
        bad = ~np.isfinite(win).all(axis=1)
        res = idx.astype(np.float64)
        res[bad] = np.nan
        out[start + w - 1 : stop + w - 1] = res
    return out


def linreg(y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling least-squares line of y on bar index over n bars.

    Returns (slope per bar, fitted value at the newest bar, residual standard
    deviation over the window).
    """
    y = np.asarray(y, dtype=np.float64)
    nan = np.full(y.shape, np.nan)
    if y.size < n:
        return nan, nan.copy(), nan.copy()
    x = np.arange(n, dtype=np.float64)
    sx = x.sum()
    sxx = (x * x).sum()
    den = n * sxx - sx * sx
    sy = rolling_sum(y, n)
    syy = rolling_sum(y * y, n)
    sxy = np.full(y.shape, np.nan)
    sxy[n - 1 :] = np.convolve(y, x[::-1], mode="valid")  # weight n-1 on newest
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    end = intercept + slope * (n - 1)
    sse = syy - intercept * sy - slope * sxy
    resid_sd = np.sqrt(np.maximum(sse, 0.0) / n)
    return slope, end, resid_sd


def kama(close: np.ndarray, er_n: int, fast: int, slow: int) -> np.ndarray:
    """Kaufman adaptive average. Seeded at the first bar with a full window."""
    close = np.asarray(close, dtype=np.float64)
    n = close.size
    out = np.full(n, np.nan)
    if n <= er_n:
        return out
    change = np.abs(close - shift(close, er_n))
    vol = rolling_sum(np.abs(diff(close)), er_n)
    er = safe_div(change, vol, fill=0.0)
    fa = 2.0 / (fast + 1.0)
    sa = 2.0 / (slow + 1.0)
    sc = (er * (fa - sa) + sa) ** 2
    prev = close[er_n]
    out[er_n] = prev
    for t in range(er_n + 1, n):
        s = sc[t]
        if s == s and close[t] == close[t]:
            prev = prev + s * (close[t] - prev)
        out[t] = prev
    return out


def supertrend_dir(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int, k: float) -> np.ndarray:
    """Supertrend direction: +1 up, -1 down, NaN in warm-up."""
    a = atr(high, low, close, n)
    hl2 = (high + low) / 2.0
    ub = hl2 + k * a
    lb = hl2 - k * a
    m = close.size
    out = np.full(m, np.nan)
    start = int(np.argmax(np.isfinite(a))) if np.isfinite(a).any() else m
    if start >= m:
        return out
    fu = ub[start]
    fl = lb[start]
    d = 1.0
    out[start] = d
    for t in range(start + 1, m):
        pc = close[t - 1]
        nu = ub[t] if (ub[t] < fu or pc > fu) else fu
        nl = lb[t] if (lb[t] > fl or pc < fl) else fl
        if d > 0:
            if close[t] < nl:
                d = -1.0
        else:
            if close[t] > nu:
                d = 1.0
        fu = nu
        fl = nl
        out[t] = d
    return out


def psar_dir(high: np.ndarray, low: np.ndarray, step: float, max_step: float) -> np.ndarray:
    """Wilder parabolic SAR direction: +1 up, -1 down. Bar 0 is warm-up.

    Starts long if the second bar's high is above the first, else short. The
    SAR may not enter the prior two bars' range.
    """
    m = high.size
    out = np.full(m, np.nan)
    if m < 3:
        return out
    up = high[1] >= high[0]
    sar = low[0] if up else high[0]
    ep = max(high[0], high[1]) if up else min(low[0], low[1])
    af = step
    out[1] = 1.0 if up else -1.0
    for t in range(2, m):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, low[t - 1], low[t - 2])
            if low[t] < sar:
                up = False
                sar = ep
                ep = low[t]
                af = step
            elif high[t] > ep:
                ep = high[t]
                af = min(af + step, max_step)
        else:
            sar = max(sar, high[t - 1], high[t - 2])
            if high[t] > sar:
                up = True
                sar = ep
                ep = high[t]
                af = step
            elif low[t] < ep:
                ep = low[t]
                af = min(af + step, max_step)
        out[t] = 1.0 if up else -1.0
    return out


def fisher(high: np.ndarray, low: np.ndarray, n: int) -> np.ndarray:
    """Ehlers Fisher transform of the median price over n bars."""
    hl2 = (high + low) / 2.0
    hh = rolling_max(hl2, n)
    ll = rolling_min(hl2, n)
    raw = safe_div(hl2 - ll, hh - ll, fill=0.5)
    m = hl2.size
    out = np.full(m, np.nan)
    v = 0.0
    f = 0.0
    for t in range(m):
        r = raw[t]
        if r != r:
            continue
        v = 0.33 * 2.0 * (r - 0.5) + 0.67 * v
        v = min(max(v, -0.999), 0.999)
        f = 0.5 * np.log((1.0 + v) / (1.0 - v)) + 0.5 * f
        out[t] = f
    return out


def latch(enter: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """On from an ``enter`` bar until an ``exit_`` bar. Exit wins a tie.

    Returns a boolean array. A bar where neither fires keeps the last state.
    """
    enter = np.asarray(enter, dtype=bool)
    exit_ = np.asarray(exit_, dtype=bool)
    n = enter.size
    idx = np.arange(n)
    ev = np.where(exit_ | enter, idx, -1)
    last = np.maximum.accumulate(ev)
    state_at = np.where(exit_, False, enter)
    out = np.zeros(n, dtype=bool)
    has = last >= 0
    out[has] = state_at[last[has]]
    return out


def hold_n(trigger: np.ndarray, n: int) -> np.ndarray:
    """True on a trigger bar and for the n-1 bars after it."""
    trigger = np.asarray(trigger, dtype=bool)
    idx = np.where(trigger, np.arange(trigger.size), -(10**9))
    last = np.maximum.accumulate(idx)
    return (np.arange(trigger.size) - last) < n
