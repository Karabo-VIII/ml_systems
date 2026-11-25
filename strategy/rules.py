"""The static rule library: one function per naive indicator rule.

A rule reads one instrument's bars and returns, for every bar t,

    state[t] in {+1, 0, -1}   +1 = the rule's bullish condition holds at the
                              close of bar t, -1 = its mirror-image bearish
                              condition holds, 0 = neither
    valid[t] in {True, False} False while any input of the rule is still in
                              warm-up; such bars are never scored

Both use bars 0..t only. The engine, not the rule, delays the decision by one
bar and fills it at the next open. A long-or-cash book holds ``state > 0``; a
long-short book holds ``state``.

"Naive" is binding here: a rule trades its own textbook definition and
nothing else. No filter, stop, or regime check is hidden inside a rule.
Settings are not in this file. They are declared in the run's registration
(``config/strategy_static_2020.yaml``).

Bars are a dict of float64 arrays: ``open``, ``high``, ``low``, ``close``,
``volume``, ``ts_ms`` (bar close), ``ts_open_ms``; crypto also carries
``buy_volume`` and ``sell_volume``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from strategy import indicators as ind

DAY_MS = 86_400_000

Bars = dict[str, np.ndarray]
RuleOut = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class RuleSpec:
    name: str
    family: str
    fn: Callable[..., RuleOut]
    needs: tuple[str, ...]
    doc: str


RULES: dict[str, RuleSpec] = {}

FAMILIES = ("trend_ma", "trend_osc", "breakout", "reversion", "volume", "control")


def rule(name: str, family: str, needs: tuple[str, ...] = ()):
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}")

    def deco(fn):
        RULES[name] = RuleSpec(name, family, fn, needs, (fn.__doc__ or "").strip())
        return fn

    return deco


def compute(name: str, params: dict, bars: Bars) -> RuleOut:
    """Run one registered rule. Raises KeyError for an unknown rule or a
    missing input column."""
    spec = RULES[name]
    for col in ("open", "high", "low", "close") + spec.needs:
        if col not in bars:
            raise KeyError(f"rule {name} needs column {col}")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        state, valid = spec.fn(bars, **params)
    state = np.asarray(state, dtype=np.int8)
    valid = np.asarray(valid, dtype=bool)
    state[~valid] = 0
    return state, valid


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _finite(*refs: np.ndarray) -> np.ndarray:
    ok = np.ones(refs[0].shape, dtype=bool)
    for r in refs:
        ok &= np.isfinite(r)
    return ok


def _sig(long_c: np.ndarray, short_c: np.ndarray, *refs: np.ndarray) -> RuleOut:
    """A stateless rule: the condition is read fresh on every bar."""
    valid = _finite(*refs)
    lc = np.asarray(long_c, dtype=bool) & valid
    sc = np.asarray(short_c, dtype=bool) & valid
    st = np.zeros(valid.shape, dtype=np.int8)
    st[lc & ~sc] = 1
    st[sc & ~lc] = -1
    return st, valid


def _latched(el, xl, es, xs, *refs: np.ndarray) -> RuleOut:
    """A stateful rule: in from an entry bar until an exit bar.

    The long and the short machine run separately and are netted.
    """
    valid = _finite(*refs)
    long_on = ind.latch(np.asarray(el, dtype=bool) & valid, np.asarray(xl, dtype=bool) & valid)
    short_on = ind.latch(np.asarray(es, dtype=bool) & valid, np.asarray(xs, dtype=bool) & valid)
    st = long_on.astype(np.int8) - short_on.astype(np.int8)
    return st, valid


def _ohlc(b: Bars):
    return b["open"], b["high"], b["low"], b["close"]


def _hma(x: np.ndarray, n: int) -> np.ndarray:
    half = max(n // 2, 1)
    return ind.wma(2.0 * ind.wma(x, half) - ind.wma(x, n), max(int(round(np.sqrt(n))), 1))


def _vwma(x: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    return ind.safe_div(ind.rolling_sum(x * v, n), ind.rolling_sum(v, n))


def _mfi(h, l, c, v, n: int) -> np.ndarray:
    tp = ind.typical(h, l, c)
    prev = ind.shift(tp, 1)
    mf = tp * v
    pos = np.where(tp > prev, mf, 0.0)
    neg = np.where(tp < prev, mf, 0.0)
    pos[~np.isfinite(prev)] = np.nan
    neg[~np.isfinite(prev)] = np.nan
    sp = ind.rolling_sum(pos, n)
    sn = ind.rolling_sum(neg, n)
    out = 100.0 - 100.0 / (1.0 + ind.safe_div(sp, sn, fill=np.inf))
    out[(sp == 0) & (sn == 0)] = 50.0
    return out


def _mf_multiplier(h, l, c) -> np.ndarray:
    return ind.safe_div((c - l) - (h - c), h - l, fill=0.0)


def _cross(fast: np.ndarray, slow: np.ndarray) -> RuleOut:
    return _sig(fast > slow, fast < slow, fast, slow)


# --------------------------------------------------------------------------
# trend: moving averages
# --------------------------------------------------------------------------

@rule("sma_cross", "trend_ma")
def sma_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Long while SMA(fast) is above SMA(slow); short while below."""
    c = b["close"]
    return _cross(ind.sma(c, fast), ind.sma(c, slow))


@rule("ema_cross", "trend_ma")
def ema_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Long while EMA(fast) is above EMA(slow); short while below."""
    c = b["close"]
    return _cross(ind.ema(c, fast), ind.ema(c, slow))


@rule("wma_cross", "trend_ma")
def wma_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Linearly weighted averages, fast over slow."""
    c = b["close"]
    return _cross(ind.wma(c, fast), ind.wma(c, slow))


@rule("hma_cross", "trend_ma")
def hma_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Hull averages, fast over slow."""
    c = b["close"]
    return _cross(_hma(c, fast), _hma(c, slow))


@rule("dema_cross", "trend_ma")
def dema_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Double exponential averages (2*EMA - EMA of EMA), fast over slow."""
    c = b["close"]

    def dema(n):
        e = ind.ema(c, n)
        return 2.0 * e - ind.ema(e, n)

    return _cross(dema(fast), dema(slow))


@rule("tema_cross", "trend_ma")
def tema_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Triple exponential averages (3E - 3EE + EEE), fast over slow."""
    c = b["close"]

    def tema(n):
        e1 = ind.ema(c, n)
        e2 = ind.ema(e1, n)
        e3 = ind.ema(e2, n)
        return 3.0 * e1 - 3.0 * e2 + e3

    return _cross(tema(fast), tema(slow))


@rule("zlema_cross", "trend_ma")
def zlema_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Zero-lag EMA: EMA of close + (close - close[(n-1)//2 bars ago])."""
    c = b["close"]

    def zl(n):
        lag = (n - 1) // 2
        return ind.ema(c + (c - ind.shift(c, lag)), n)

    return _cross(zl(fast), zl(slow))


@rule("vwma_cross", "trend_ma", needs=("volume",))
def vwma_cross(b: Bars, fast: int, slow: int) -> RuleOut:
    """Volume-weighted averages, fast over slow."""
    c, v = b["close"], b["volume"]
    return _cross(_vwma(c, v, fast), _vwma(c, v, slow))


@rule("kama_price", "trend_ma")
def kama_price(b: Bars, er: int, fast: int, slow: int) -> RuleOut:
    """Long while close is above the Kaufman adaptive average; short below."""
    c = b["close"]
    k = ind.kama(c, er, fast, slow)
    return _sig(c > k, c < k, k)


@rule("price_sma", "trend_ma")
def price_sma(b: Bars, n: int) -> RuleOut:
    """Long while close is above SMA(n); short while below."""
    c = b["close"]
    m = ind.sma(c, n)
    return _sig(c > m, c < m, m)


@rule("triple_ma", "trend_ma")
def triple_ma(b: Bars, fast: int, mid: int, slow: int) -> RuleOut:
    """Long while SMA fast > mid > slow; short while fast < mid < slow."""
    c = b["close"]
    f, m, s = ind.sma(c, fast), ind.sma(c, mid), ind.sma(c, slow)
    return _sig((f > m) & (m > s), (f < m) & (m < s), f, m, s)


@rule("golden_slope", "trend_ma")
def golden_slope(b: Bars, fast: int, slow: int, slope: int) -> RuleOut:
    """SMA fast above slow AND the slow average higher than ``slope`` bars
    ago; the mirror for short."""
    c = b["close"]
    f, s = ind.sma(c, fast), ind.sma(c, slow)
    s0 = ind.shift(s, slope)
    return _sig((f > s) & (s > s0), (f < s) & (s < s0), f, s, s0)


@rule("macd", "trend_ma")
def macd(b: Bars, fast: int, slow: int, signal: int) -> RuleOut:
    """Long while the MACD line is above its signal line; short below."""
    c = b["close"]
    line = ind.ema(c, fast) - ind.ema(c, slow)
    return _cross(line, ind.ema(line, signal))


@rule("trix", "trend_ma")
def trix(b: Bars, n: int) -> RuleOut:
    """Long while the triple-smoothed EMA is rising; short while falling."""
    c = b["close"]
    e3 = ind.ema(ind.ema(ind.ema(c, n), n), n)
    prev = ind.shift(e3, 1)
    return _sig(e3 > prev, e3 < prev, e3, prev)


@rule("roc", "trend_ma")
def roc(b: Bars, n: int) -> RuleOut:
    """Long while close is above close n bars ago; short while below."""
    c = b["close"]
    p = ind.shift(c, n)
    return _sig(c > p, c < p, p)


@rule("tsmom_va", "trend_ma")
def tsmom_va(b: Bars, n: int, th: float) -> RuleOut:
    """n-bar return divided by its expected size (one-bar return deviation
    times sqrt(n)): long above +th, short below -th."""
    c = b["close"]
    r1 = c / ind.shift(c, 1) - 1.0
    score = ind.safe_div(c / ind.shift(c, n) - 1.0, ind.rolling_std(r1, n) * np.sqrt(n))
    return _sig(score > th, score < -th, score)


@rule("linreg_slope", "trend_ma")
def linreg_slope(b: Bars, n: int) -> RuleOut:
    """Sign of the least-squares slope of close over n bars."""
    slope, _, _ = ind.linreg(b["close"], n)
    return _sig(slope > 0, slope < 0, slope)


@rule("supertrend", "trend_ma")
def supertrend(b: Bars, n: int, k: float) -> RuleOut:
    """Supertrend direction: ATR(n) bands at k multiples around the median."""
    _, h, l, c = _ohlc(b)
    d = ind.supertrend_dir(h, l, c, n, k)
    return _sig(d > 0, d < 0, d)


@rule("psar", "trend_ma")
def psar(b: Bars, step: float, max_step: float) -> RuleOut:
    """Wilder parabolic stop-and-reverse direction."""
    d = ind.psar_dir(b["high"], b["low"], step, max_step)
    return _sig(d > 0, d < 0, d)


@rule("ichimoku", "trend_ma")
def ichimoku(b: Bars, tenkan: int, kijun: int, senkou: int) -> RuleOut:
    """Long while close is above both cloud spans; short while below both.

    The spans drawn at bar t were computed ``kijun`` bars earlier, so the
    rule reads only past values.
    """
    _, h, l, c = _ohlc(b)
    ten = (ind.rolling_max(h, tenkan) + ind.rolling_min(l, tenkan)) / 2.0
    kij = (ind.rolling_max(h, kijun) + ind.rolling_min(l, kijun)) / 2.0
    span_a = ind.shift((ten + kij) / 2.0, kijun)
    span_b = ind.shift((ind.rolling_max(h, senkou) + ind.rolling_min(l, senkou)) / 2.0, kijun)
    top = np.maximum(span_a, span_b)
    bot = np.minimum(span_a, span_b)
    return _sig(c > top, c < bot, span_a, span_b)


# --------------------------------------------------------------------------
# trend: oscillators and directional indicators read in their trend form
# --------------------------------------------------------------------------

@rule("adx_trend", "trend_osc")
def adx_trend(b: Bars, n: int, th: float) -> RuleOut:
    """+DI above -DI with ADX above th is long; the mirror is short."""
    _, h, l, c = _ohlc(b)
    up = h - ind.shift(h, 1)
    dn = ind.shift(l, 1) - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdm[~np.isfinite(up)] = np.nan
    mdm[~np.isfinite(up)] = np.nan
    a = ind.atr(h, l, c, n)
    pdi = 100.0 * ind.safe_div(ind.rma(pdm, n), a, fill=0.0)
    mdi = 100.0 * ind.safe_div(ind.rma(mdm, n), a, fill=0.0)
    dx = 100.0 * ind.safe_div(np.abs(pdi - mdi), pdi + mdi, fill=0.0)
    adx = ind.rma(dx, n)
    return _sig((pdi > mdi) & (adx > th), (mdi > pdi) & (adx > th), pdi, mdi, adx)


@rule("aroon", "trend_osc")
def aroon(b: Bars, n: int) -> RuleOut:
    """Aroon-up above Aroon-down is long; below is short."""
    up = 100.0 * (n - ind.bars_since_extreme(b["high"], n, "max")) / n
    dn = 100.0 * (n - ind.bars_since_extreme(b["low"], n, "min")) / n
    return _sig(up > dn, up < dn, up, dn)


@rule("vortex", "trend_osc")
def vortex(b: Bars, n: int) -> RuleOut:
    """VI+ above VI- is long; below is short."""
    _, h, l, c = _ohlc(b)
    vmp = np.abs(h - ind.shift(l, 1))
    vmm = np.abs(l - ind.shift(h, 1))
    tr = ind.true_range(h, l, c)
    tr[0] = np.nan
    s = ind.rolling_sum(tr, n)
    vip = ind.safe_div(ind.rolling_sum(vmp, n), s)
    vim = ind.safe_div(ind.rolling_sum(vmm, n), s)
    return _sig(vip > vim, vip < vim, vip, vim)


@rule("kst", "trend_osc")
def kst(b: Bars, r1: int, r2: int, r3: int, r4: int, s1: int, s2: int, s3: int, s4: int, signal: int) -> RuleOut:
    """Know Sure Thing above its signal line is long; below is short."""
    c = b["close"]

    def part(r, s):
        return ind.sma(100.0 * (c / ind.shift(c, r) - 1.0), s)

    k = part(r1, s1) + 2.0 * part(r2, s2) + 3.0 * part(r3, s3) + 4.0 * part(r4, s4)
    return _cross(k, ind.sma(k, signal))


@rule("rsi_trend", "trend_osc")
def rsi_trend(b: Bars, n: int, hi: float, lo: float) -> RuleOut:
    """RSI above ``hi`` is long; below ``lo`` is short (momentum reading)."""
    r = ind.rsi(b["close"], n)
    return _sig(r > hi, r < lo, r)


@rule("stoch_trend", "trend_osc")
def stoch_trend(b: Bars, n: int, smooth: int, hi: float, lo: float) -> RuleOut:
    """Smoothed stochastic %K above ``hi`` is long; below ``lo`` is short."""
    k = ind.sma(ind.stoch_k(b["high"], b["low"], b["close"], n), smooth)
    return _sig(k > hi, k < lo, k)


@rule("cci_trend", "trend_osc")
def cci_trend(b: Bars, n: int, th: float) -> RuleOut:
    """CCI above +th is long; below -th is short."""
    x = ind.cci(b["high"], b["low"], b["close"], n)
    return _sig(x > th, x < -th, x)


@rule("ult_osc", "trend_osc")
def ult_osc(b: Bars, a: int, m: int, s: int) -> RuleOut:
    """Ultimate Oscillator above 50 is long; below 50 is short."""
    _, h, l, c = _ohlc(b)
    pc = ind.shift(c, 1)
    bp = c - np.minimum(l, pc)
    tr = np.maximum(h, pc) - np.minimum(l, pc)

    def avg(n):
        return ind.safe_div(ind.rolling_sum(bp, n), ind.rolling_sum(tr, n), fill=0.5)

    uo = 100.0 * (4.0 * avg(a) + 2.0 * avg(m) + avg(s)) / 7.0
    return _sig(uo > 50.0, uo < 50.0, uo)


@rule("tsi", "trend_osc")
def tsi(b: Bars, long_n: int, short_n: int) -> RuleOut:
    """True Strength Index above zero is long; below zero is short."""
    d = ind.diff(b["close"])
    num = ind.ema(ind.ema(d, long_n), short_n)
    den = ind.ema(ind.ema(np.abs(d), long_n), short_n)
    t = 100.0 * ind.safe_div(num, den, fill=0.0)
    return _sig(t > 0, t < 0, t)


@rule("awesome_osc", "trend_osc")
def awesome_osc(b: Bars, fast: int, slow: int) -> RuleOut:
    """SMA(fast) minus SMA(slow) of the median price: above zero is long."""
    hl2 = (b["high"] + b["low"]) / 2.0
    ao = ind.sma(hl2, fast) - ind.sma(hl2, slow)
    return _sig(ao > 0, ao < 0, ao)


@rule("elder_ray", "trend_osc")
def elder_ray(b: Bars, n: int) -> RuleOut:
    """Bull power (high - EMA) and bear power (low - EMA) both above zero is
    long; both below zero is short."""
    e = ind.ema(b["close"], n)
    bull = b["high"] - e
    bear = b["low"] - e
    return _sig((bull > 0) & (bear > 0), (bull < 0) & (bear < 0), e)


@rule("bop", "trend_osc")
def bop(b: Bars, n: int) -> RuleOut:
    """Balance of Power, (close - open)/(high - low), SMA(n): above zero long."""
    o, h, l, c = _ohlc(b)
    x = ind.sma(ind.safe_div(c - o, h - l, fill=0.0), n)
    return _sig(x > 0, x < 0, x)


@rule("fisher", "trend_osc")
def fisher(b: Bars, n: int) -> RuleOut:
    """Fisher transform above its previous value is long; below is short."""
    f = ind.fisher(b["high"], b["low"], n)
    prev = ind.shift(f, 1)
    return _sig(f > prev, f < prev, f, prev)


# --------------------------------------------------------------------------
# channels and breakouts
# --------------------------------------------------------------------------

@rule("donchian", "breakout")
def donchian(b: Bars, entry: int, exit: int) -> RuleOut:
    """Long on a close above the prior ``entry``-bar high, out on a close
    below the prior ``exit``-bar low. Short is the mirror."""
    _, h, l, c = _ohlc(b)
    eh = ind.shift(ind.rolling_max(h, entry), 1)
    el = ind.shift(ind.rolling_min(l, entry), 1)
    xh = ind.shift(ind.rolling_max(h, exit), 1)
    xl = ind.shift(ind.rolling_min(l, exit), 1)
    return _latched(c > eh, c < xl, c < el, c > xh, eh, el, xh, xl)


@rule("donchian_mid", "breakout")
def donchian_mid(b: Bars, n: int) -> RuleOut:
    """Long while close is above the middle of the n-bar high-low channel."""
    _, h, l, c = _ohlc(b)
    mid = (ind.rolling_max(h, n) + ind.rolling_min(l, n)) / 2.0
    return _sig(c > mid, c < mid, mid)


@rule("near_high", "breakout")
def near_high(b: Bars, n: int, pct: float) -> RuleOut:
    """Long while close is within ``pct`` of the n-bar closing high; short
    while within ``pct`` of the n-bar closing low."""
    c = b["close"]
    hi = ind.rolling_max(c, n)
    lo = ind.rolling_min(c, n)
    return _sig(c >= (1.0 - pct) * hi, c <= (1.0 + pct) * lo, hi, lo)


@rule("atr_channel", "breakout")
def atr_channel(b: Bars, n: int, k: float) -> RuleOut:
    """Enter long above SMA(n) + k*ATR(n), exit below SMA(n). Short mirrors."""
    _, h, l, c = _ohlc(b)
    m = ind.sma(c, n)
    a = ind.atr(h, l, c, n)
    return _latched(c > m + k * a, c < m, c < m - k * a, c > m, m, a)


@rule("keltner", "breakout")
def keltner(b: Bars, n: int, k: float) -> RuleOut:
    """Enter long above EMA(n) + k*ATR(n), exit below EMA(n). Short mirrors."""
    _, h, l, c = _ohlc(b)
    m = ind.ema(c, n)
    a = ind.atr(h, l, c, n)
    return _latched(c > m + k * a, c < m, c < m - k * a, c > m, m, a)


@rule("boll_ride", "breakout")
def boll_ride(b: Bars, n: int, k: float) -> RuleOut:
    """Enter long above the upper Bollinger band, exit below the middle.
    Short mirrors."""
    c = b["close"]
    m = ind.sma(c, n)
    sd = ind.rolling_std(c, n)
    return _latched(c > m + k * sd, c < m, c < m - k * sd, c > m, m, sd)


@rule("squeeze_break", "breakout")
def squeeze_break(b: Bars, n: int, k: float, look: int, arm: int) -> RuleOut:
    """Band width in its lowest quarter of the last ``look`` bars at any of
    the previous ``arm`` bars, then a close outside the band: enter with the
    break, exit at the middle band."""
    c = b["close"]
    m = ind.sma(c, n)
    sd = ind.rolling_std(c, n)
    width = ind.safe_div(2.0 * k * sd, m)
    q = ind.rolling_quantile(width, look, 0.25)
    squeezed = np.asarray(width <= q, dtype=bool) & np.isfinite(q)
    recent = ind.hold_n(squeezed, arm)
    armed = np.zeros(c.shape, dtype=bool)
    armed[1:] = recent[:-1]
    return _latched(armed & (c > m + k * sd), c < m, armed & (c < m - k * sd), c > m, m, sd, q)


@rule("linreg_chan", "breakout")
def linreg_chan(b: Bars, n: int, k: float) -> RuleOut:
    """Enter long when close is more than k residual deviations above the
    n-bar regression line, exit when it falls back below the line."""
    c = b["close"]
    _, end, sd = ind.linreg(c, n)
    return _latched(c > end + k * sd, c < end, c < end - k * sd, c > end, end, sd)


@rule("range_expansion", "breakout")
def range_expansion(b: Bars, n: int, k: float) -> RuleOut:
    """Enter long when the close-to-close move exceeds k times the prior
    bar's ATR(n), exit below SMA(n). Short mirrors."""
    _, h, l, c = _ohlc(b)
    a = ind.shift(ind.atr(h, l, c, n), 1)
    d = ind.diff(c)
    m = ind.sma(c, n)
    return _latched(d > k * a, c < m, d < -k * a, c > m, a, m)


@rule("pivot_trend", "breakout")
def pivot_trend(b: Bars) -> RuleOut:
    """Long while close is above the previous UTC day's pivot (H+L+C)/3."""
    _, h, l, c = _ohlc(b)
    day = (np.asarray(b["ts_ms"], dtype=np.int64) - 1) // DAY_MS
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    ends = np.r_[starts[1:] - 1, day.size - 1]
    piv_day = (np.maximum.reduceat(h, starts) + np.minimum.reduceat(l, starts) + c[ends]) / 3.0
    which = np.searchsorted(starts, np.arange(day.size), side="right") - 1
    prior = np.full(c.shape, np.nan)
    has = which >= 1
    prior[has] = piv_day[which[has] - 1]
    return _sig(c > prior, c < prior, prior)


@rule("fractal_break", "breakout")
def fractal_break(b: Bars, k: int) -> RuleOut:
    """Long on a close above the last confirmed fractal high (a high above
    the k bars on each side, known k bars later); out on a close below the
    last confirmed fractal low. Short mirrors."""
    _, h, l, c = _ohlc(b)

    def level(x: np.ndarray, kind: str) -> np.ndarray:
        ext = ind.rolling_max if kind == "max" else ind.rolling_min
        mid = ind.shift(x, k)                      # candidate bar, k bars ago
        after = ext(x, k)                          # the k bars after it
        before = ind.shift(ext(x, k), k + 1)       # the k bars before it
        conf = (mid > after) & (mid > before) if kind == "max" else (mid < after) & (mid < before)
        idx = np.where(conf, np.arange(x.size), -1)
        last = np.maximum.accumulate(idx)
        out = np.full(x.shape, np.nan)
        ok = last >= 0
        out[ok] = mid[last[ok]]
        return out

    fh = level(h, "max")
    fl = level(l, "min")
    return _latched(c > fh, c < fl, c < fl, c > fh, fh, fl)


# --------------------------------------------------------------------------
# mean reversion
# --------------------------------------------------------------------------

@rule("boll_fade", "reversion")
def boll_fade(b: Bars, n: int, k: float) -> RuleOut:
    """Buy a close below the lower Bollinger band, exit above the middle.
    Short a close above the upper band, exit below the middle."""
    c = b["close"]
    m = ind.sma(c, n)
    sd = ind.rolling_std(c, n)
    return _latched(c < m - k * sd, c > m, c > m + k * sd, c < m, m, sd)


@rule("rsi_revert", "reversion")
def rsi_revert(b: Bars, n: int, lo: float, hi: float, mid: float) -> RuleOut:
    """Buy RSI below ``lo``, exit above ``mid``. Short RSI above ``hi``."""
    r = ind.rsi(b["close"], n)
    return _latched(r < lo, r > mid, r > hi, r < mid, r)


@rule("rsi_dip_hold", "reversion")
def rsi_dip_hold(b: Bars, n: int, lo: float, hi: float, hold: int) -> RuleOut:
    """Buy RSI below ``lo`` and hold ``hold`` bars. Short RSI above ``hi``."""
    r = ind.rsi(b["close"], n)
    ok = np.isfinite(r)
    return _sig(ind.hold_n((r < lo) & ok, hold), ind.hold_n((r > hi) & ok, hold), r)


@rule("rsi_bounce", "reversion")
def rsi_bounce(b: Bars, n: int, lo: float, hi: float, mid: float) -> RuleOut:
    """Buy when RSI crosses back up through ``lo``; exit above ``mid`` or on
    a fall back below ``lo``. Short is the mirror at ``hi``."""
    r = ind.rsi(b["close"], n)
    p = ind.shift(r, 1)
    return _latched((p < lo) & (r >= lo), (r > mid) | (r < lo), (p > hi) & (r <= hi), (r < mid) | (r > hi), r, p)


@rule("stoch_fade", "reversion")
def stoch_fade(b: Bars, n: int, smooth: int, lo: float, hi: float) -> RuleOut:
    """Buy smoothed %K below ``lo``, exit above 50. Short above ``hi``."""
    k = ind.sma(ind.stoch_k(b["high"], b["low"], b["close"], n), smooth)
    return _latched(k < lo, k > 50.0, k > hi, k < 50.0, k)


@rule("cci_fade", "reversion")
def cci_fade(b: Bars, n: int, th: float) -> RuleOut:
    """Buy CCI below -th, exit above zero. Short CCI above +th."""
    x = ind.cci(b["high"], b["low"], b["close"], n)
    return _latched(x < -th, x > 0, x > th, x < 0, x)


@rule("mfi_fade", "reversion", needs=("volume",))
def mfi_fade(b: Bars, n: int, lo: float, hi: float) -> RuleOut:
    """Buy Money Flow Index below ``lo``, exit above 50. Short above ``hi``."""
    x = _mfi(b["high"], b["low"], b["close"], b["volume"], n)
    return _latched(x < lo, x > 50.0, x > hi, x < 50.0, x)


@rule("zscore_revert", "reversion")
def zscore_revert(b: Bars, n: int, z: float) -> RuleOut:
    """Buy close more than z deviations below SMA(n), exit above the SMA."""
    c = b["close"]
    m = ind.sma(c, n)
    sd = ind.rolling_std(c, n)
    s = ind.safe_div(c - m, sd, fill=0.0)
    return _latched(s < -z, s > 0, s > z, s < 0, m, sd)


@rule("rsi2_pullback", "reversion")
def rsi2_pullback(b: Bars, trend: int, rsi_n: int, lo: float, exit_n: int) -> RuleOut:
    """Connors RSI-2: above SMA(trend) and RSI(rsi_n) below ``lo`` buys;
    exit on a close above SMA(exit_n). Short is the mirror."""
    c = b["close"]
    t = ind.sma(c, trend)
    r = ind.rsi(c, rsi_n)
    x = ind.sma(c, exit_n)
    return _latched((c > t) & (r < lo), c > x, (c < t) & (r > 100.0 - lo), c < x, t, r, x)


@rule("ibs_revert", "reversion")
def ibs_revert(b: Bars, lo: float, hi: float) -> RuleOut:
    """Internal bar strength (close - low)/(high - low): buy below ``lo``,
    exit above ``hi``. Short above ``hi``, exit below ``lo``."""
    _, h, l, c = _ohlc(b)
    x = ind.safe_div(c - l, h - l, fill=0.5)
    return _latched(x < lo, x > hi, x > hi, x < lo, x)


@rule("streak_revert", "reversion")
def streak_revert(b: Bars, k: int) -> RuleOut:
    """Buy after k down closes in a row, exit on the first up close. Short
    after k up closes in a row."""
    d = ind.diff(b["close"])
    dn = ind.rolling_sum(np.where(np.isfinite(d), (d < 0).astype(float), np.nan), k)
    up = ind.rolling_sum(np.where(np.isfinite(d), (d > 0).astype(float), np.nan), k)
    return _latched(dn == k, d > 0, up == k, d < 0, dn, up)


# --------------------------------------------------------------------------
# volume and flow
# --------------------------------------------------------------------------

@rule("obv_trend", "volume", needs=("volume",))
def obv_trend(b: Bars, n: int) -> RuleOut:
    """On-balance volume above its SMA(n) is long; below is short."""
    d = ind.diff(b["close"])
    obv = np.cumsum(np.where(np.isfinite(d), np.sign(d), 0.0) * b["volume"])
    return _cross(obv, ind.sma(obv, n))


@rule("mfi_trend", "volume", needs=("volume",))
def mfi_trend(b: Bars, n: int, hi: float, lo: float) -> RuleOut:
    """Money Flow Index above ``hi`` is long; below ``lo`` is short."""
    x = _mfi(b["high"], b["low"], b["close"], b["volume"], n)
    return _sig(x > hi, x < lo, x)


@rule("cmf", "volume", needs=("volume",))
def cmf(b: Bars, n: int, th: float) -> RuleOut:
    """Chaikin Money Flow above +th is long; below -th is short."""
    v = b["volume"]
    x = ind.safe_div(ind.rolling_sum(_mf_multiplier(b["high"], b["low"], b["close"]) * v, n), ind.rolling_sum(v, n), fill=0.0)
    return _sig(x > th, x < -th, x)


@rule("chaikin_osc", "volume", needs=("volume",))
def chaikin_osc(b: Bars, fast: int, slow: int) -> RuleOut:
    """EMA(fast) minus EMA(slow) of the accumulation/distribution line."""
    ad = np.cumsum(_mf_multiplier(b["high"], b["low"], b["close"]) * b["volume"])
    return _cross(ind.ema(ad, fast), ind.ema(ad, slow))


@rule("force_index", "volume", needs=("volume",))
def force_index(b: Bars, n: int) -> RuleOut:
    """EMA(n) of (change in close times volume) above zero is long."""
    f = ind.ema(ind.diff(b["close"]) * b["volume"], n)
    return _sig(f > 0, f < 0, f)


@rule("emv", "volume", needs=("volume",))
def emv(b: Bars, n: int) -> RuleOut:
    """Ease of Movement, SMA(n), above zero is long."""
    h, l, v = b["high"], b["low"], b["volume"]
    mid_move = (h + l) / 2.0 - (ind.shift(h, 1) + ind.shift(l, 1)) / 2.0
    x = ind.sma(ind.safe_div(mid_move * (h - l), v, fill=0.0), n)
    return _sig(x > 0, x < 0, x)


@rule("pvt_trend", "volume", needs=("volume",))
def pvt_trend(b: Bars, n: int) -> RuleOut:
    """Price-volume trend above its SMA(n) is long; below is short."""
    c = b["close"]
    r = c / ind.shift(c, 1) - 1.0
    pvt = np.cumsum(np.where(np.isfinite(r), r, 0.0) * b["volume"])
    return _cross(pvt, ind.sma(pvt, n))


@rule("vwap_trend", "volume", needs=("volume",))
def vwap_trend(b: Bars, n: int) -> RuleOut:
    """Close above the n-bar volume-weighted average price is long."""
    c = b["close"]
    vw = _vwma(ind.typical(b["high"], b["low"], c), b["volume"], n)
    return _sig(c > vw, c < vw, vw)


@rule("cvd_trend", "volume", needs=("buy_volume", "sell_volume"))
def cvd_trend(b: Bars, n: int) -> RuleOut:
    """Cumulative (buy minus sell) volume above its SMA(n) is long."""
    cvd = np.cumsum(np.nan_to_num(b["buy_volume"] - b["sell_volume"]))
    return _cross(cvd, ind.sma(cvd, n))


@rule("taker_ratio", "volume", needs=("buy_volume", "sell_volume"))
def taker_ratio(b: Bars, n: int) -> RuleOut:
    """EMA(n) of buy volume over total volume: above one half is long."""
    bv, sv = b["buy_volume"], b["sell_volume"]
    x = ind.ema(ind.safe_div(bv, bv + sv, fill=0.5), n)
    return _sig(x > 0.5, x < 0.5, x)


# --------------------------------------------------------------------------
# controls: rules with no skill by construction
# --------------------------------------------------------------------------

@rule("dow_weekday", "control")
def dow_weekday(b: Bars) -> RuleOut:
    """Long on bars that open Monday to Friday (UTC), short at the weekend.
    A calendar rule with no market input; kept as a known no-skill control."""
    ts_open = np.asarray(b["ts_open_ms"] if "ts_open_ms" in b else b["ts_ms"] - 1, dtype=np.int64)
    wd = (ts_open // DAY_MS + 3) % 7  # 1970-01-01 was a Thursday; Monday = 0
    ones = np.ones(wd.shape)
    return _sig(wd <= 4, wd >= 5, ones)


@rule("coin_flip", "control")
def coin_flip(b: Bars, mean_hold: int, seed: int) -> RuleOut:
    """Flips between long and short at random with a mean hold of
    ``mean_hold`` bars. Reads no market data. The random stream is indexed by
    bar position, so a shorter history gives the same early decisions."""
    n = b["close"].size
    flips = np.random.default_rng(seed).random(n) < 1.0 / mean_hold
    on = (np.cumsum(flips) % 2) == 0
    return _sig(on, ~on, np.ones(n))
