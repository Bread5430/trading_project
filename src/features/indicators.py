"""Technical indicator primitives, implemented with numpy/pandas only.

All functions take/return pandas Series (or a DataFrame of OHLCV) and are
computed causally (no look-ahead): every value at time t uses only data up to
and including t. SMA and raw price/volume levels are intentionally NOT exposed
as model features (see ``families.py``); EMA is used for trend slope only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA), used by RSI / ATR / ADX."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


# --------------------------------------------------------------------------- #
# Momentum / oscillators
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(100.0).where(avg_loss.notna(), np.nan)


def stochastic_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    ll = low.rolling(period).min()
    hh = high.rolling(period).max()
    rng = (hh - ll).replace(0.0, np.nan)
    return 100.0 * (close - ll) / rng


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    rng = (hh - ll).replace(0.0, np.nan)
    return -100.0 * (hh - close) / rng


def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma_tp = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0.0, np.nan))


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    return 100.0 * (close / close.shift(period) - 1.0)


# --------------------------------------------------------------------------- #
# Trend / regime
# --------------------------------------------------------------------------- #
def macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line - signal_line


def ema_slope(close: pd.Series, span: int = 20, lookback: int = 5) -> pd.Series:
    """Normalized slope of an EMA (fractional change over `lookback` days)."""
    e = ema(close, span)
    return (e - e.shift(lookback)) / e.shift(lookback)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    tr = _true_range(high, low, close)
    atr_ = _wilder(tr, period)
    plus_di = 100.0 * _wilder(plus_dm, period) / atr_.replace(0.0, np.nan)
    minus_di = 100.0 * _wilder(minus_dm, period) / atr_.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_ = _wilder(dx, period)
    return pd.DataFrame({"adx": adx_, "plus_di": plus_di, "minus_di": minus_di})


def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> pd.Series:
    """Aroon oscillator (up - down), range [-100, 100]."""
    def _since_high(x: np.ndarray) -> float:
        return float(np.argmax(x[::-1]))

    def _since_low(x: np.ndarray) -> float:
        return float(np.argmin(x[::-1]))

    days_since_high = high.rolling(period + 1).apply(_since_high, raw=True)
    days_since_low = low.rolling(period + 1).apply(_since_low, raw=True)
    aroon_up = 100.0 * (period - days_since_high) / period
    aroon_down = 100.0 * (period - days_since_low) / period
    return aroon_up - aroon_down


# --------------------------------------------------------------------------- #
# Volatility
# --------------------------------------------------------------------------- #
def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr


def atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR normalized by price (stationary across instruments/time)."""
    atr_ = _wilder(_true_range(high, low, close), period)
    return atr_ / close


def bollinger(close: pd.Series, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    ma = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    width = (upper - lower) / ma.replace(0.0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame({"bb_width": width, "bb_pct_b": pct_b})


def keltner_pos(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    mid = ema(close, period)
    rng = _wilder(_true_range(high, low, close), period)
    return (close - mid) / (2.0 * rng).replace(0.0, np.nan)


def donchian_width(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return (hh - ll) / close


def realized_vol(close: pd.Series, period: int = 20) -> pd.Series:
    ret = np.log(close / close.shift(1))
    return ret.rolling(period).std(ddof=0) * np.sqrt(252.0)


# --------------------------------------------------------------------------- #
# Mean reversion
# --------------------------------------------------------------------------- #
def price_zscore(close: pd.Series, span: int = 20) -> pd.Series:
    """Z-score of price relative to an EMA, scaled by rolling std."""
    e = ema(close, span)
    resid = close - e
    sd = resid.rolling(span).std(ddof=0)
    return resid / sd.replace(0.0, np.nan)


def return_autocorr(close: pd.Series, period: int = 20, lag: int = 1) -> pd.Series:
    ret = close.pct_change()

    def _ac(x: np.ndarray) -> float:
        if np.std(x[:-lag]) == 0 or np.std(x[lag:]) == 0:
            return 0.0
        return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])

    return ret.rolling(period).apply(_ac, raw=True)


# --------------------------------------------------------------------------- #
# Volume-derived (uses volume only via derived indicators, never raw volume)
# --------------------------------------------------------------------------- #
def obv_slope(close: pd.Series, volume: pd.Series, lookback: int = 10) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * volume).cumsum()
    # Normalize by rolling volume so the feature is stationary/comparable.
    denom = volume.rolling(lookback).sum().replace(0.0, np.nan)
    return (obv - obv.shift(lookback)) / denom


def mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    tp = (high + low + close) / 3.0
    raw_flow = tp * volume
    pos_flow = raw_flow.where(tp > tp.shift(1), 0.0)
    neg_flow = raw_flow.where(tp < tp.shift(1), 0.0)
    pos = pos_flow.rolling(period).sum()
    neg = neg_flow.rolling(period).sum().replace(0.0, np.nan)
    mfr = pos / neg
    return 100.0 - (100.0 / (1.0 + mfr))


def chaikin_money_flow(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    mfv = mfm * volume
    return mfv.rolling(period).sum() / volume.rolling(period).sum().replace(0.0, np.nan)


def ad_slope(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, lookback: int = 10) -> pd.Series:
    rng = (high - low).replace(0.0, np.nan)
    mfm = ((close - low) - (high - close)) / rng
    ad = (mfm * volume).cumsum()
    denom = volume.rolling(lookback).sum().replace(0.0, np.nan)
    return (ad - ad.shift(lookback)) / denom
