"""The circular-shift null: is a rule's timing better than its own position
path placed anywhere else in the year?

For a held-position path ``held`` the engine's net return on bar t is

    net[t] = held[t-1] * gap[t] + held[t] * intra[t] - |held[t] - held[t-1]| * rate[t]

so the sum of net returns over a set of scored bars ``w`` is linear in
``held`` and in the trade path ``e = |held[t] - held[t-1]|``:

    S = sum_t held[t] * y[t]  -  sum_t e[t] * k[t]
    y[t] = w[t] * intra[t] + w[t+1] * gap[t+1]
    k[t] = w[t] * rate[t]

Shifting the position path by s bars (wrapping at the end) keeps every trade,
every hold length and the time in market, and changes only which returns the
positions meet. ``S(s)`` for every s comes from two FFT cross-correlations.
``S(0)`` is the real alignment. The p-value is the share of shifts that did
at least as well.

Only the bars where the rule is defined are used, so a warm-up period that
happens to sit on a falling month cannot pass as skill.
"""

from __future__ import annotations

import numpy as np

MIN_SHIFT_FRAC = 0.05
_SMOOTH_FROM = 2048


def fast_len(n: int) -> int:
    """Largest length <= n whose only prime factors are 2, 3 and 5.

    Series of 2048 bars or fewer are used as they are. Longer ones are trimmed
    at the start so the FFT stays fast: by well under one percent as a rule,
    and by a few percent at most just above 2048 bars (2100 bars trim to 2048).
    """
    if n <= _SMOOTH_FROM:
        return n
    m = n
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m -= 1


def circ_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """C[s] = sum_t a[(t - s) mod n] * b[t] for s = 0..n-1."""
    n = a.size
    return np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), n)


def window_terms(intra: np.ndarray, gap: np.ndarray, rate: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The return term y and the cost term k for one set of scored bars."""
    w = np.asarray(w, dtype=np.float64)
    y = w * intra
    y[:-1] += w[1:] * gap[1:]
    return y, w * rate


def shift_sums(held: np.ndarray, y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """S(s) for every circular shift s of the position path. S[0] is real."""
    held = np.asarray(held, dtype=np.float64)
    e = np.abs(np.diff(held, prepend=0.0))
    return circ_xcorr(held, y) - circ_xcorr(e, k)


def allowed_shifts(n: int) -> np.ndarray:
    lo = max(int(np.ceil(MIN_SHIFT_FRAC * n)), 1)
    hi = int(np.floor((1.0 - MIN_SHIFT_FRAC) * n))
    return np.arange(lo, hi + 1) if hi >= lo else np.arange(0)


def p_value(stat: np.ndarray, n_max: int | None = None) -> tuple[float, float, int]:
    """One-sided p-value of the real alignment against the shifted ones.

    ``stat`` is S (or a pooled T) indexed by shift. Returns (p, the null's
    median, the number of shifts used). NaN when there is nothing to shift.
    """
    n = stat.size if n_max is None else n_max
    shifts = allowed_shifts(n)
    if shifts.size == 0:
        return float("nan"), float("nan"), 0
    null = stat[shifts]
    real = stat[0]
    # FFT round-off makes exact ties differ in the last digits. A shift that
    # comes within one hundred-millionth of the real sum counts as a tie.
    tol = 1e-8 * max(1.0, float(np.max(np.abs(stat))))
    ge = int(np.sum(null >= real - tol))
    return (1.0 + ge) / (1.0 + shifts.size), float(np.median(null)), int(shifts.size)


def pooled(stats: list[np.ndarray]) -> np.ndarray:
    """Mean of several instruments' S(s) under one common shift.

    A shorter series wraps at its own length, so every instrument is moved by
    the same number of bars and their co-movement is kept.
    """
    n_max = max(s.size for s in stats)
    idx = np.arange(n_max)
    total = np.zeros(n_max)
    for s in stats:
        total += s if s.size == n_max else s[idx % s.size]
    return total / len(stats)
