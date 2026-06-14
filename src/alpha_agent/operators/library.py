"""Vectorized cross-sectional & time-series operators.

Convention
----------
Every operator takes and returns a ``pandas.DataFrame`` indexed by date
(rows) with symbols as columns. This is the natural panel shape for
cross-sectional alpha research and matches Qlib's wide-format features.

- Cross-sectional ops act along ``axis=1`` (across symbols, per date).
- Time-series ops act along ``axis=0`` (across dates, per symbol) and only
  ever look *backwards* (rolling windows) to avoid look-ahead leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Frame = pd.DataFrame


# --------------------------------------------------------------------------
# cross-sectional
# --------------------------------------------------------------------------
def cs_rank(x: Frame) -> Frame:
    """Per-date percentile rank in [0, 1] across symbols."""
    return x.rank(axis=1, pct=True)


def cs_zscore(x: Frame) -> Frame:
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def cs_demean(x: Frame) -> Frame:
    return x.sub(x.mean(axis=1), axis=0)


# --------------------------------------------------------------------------
# element-wise
# --------------------------------------------------------------------------
def op_log(x: Frame) -> Frame:
    return np.log(x.where(x > 0))


def op_abs(x: Frame) -> Frame:
    return x.abs()


def op_sign(x: Frame) -> Frame:
    return np.sign(x)


def op_neg(x: Frame) -> Frame:
    return -x


# --------------------------------------------------------------------------
# binary (auto-aligned on index/columns)
# --------------------------------------------------------------------------
def op_add(x: Frame, y: Frame) -> Frame:
    return x.add(y)


def op_sub(x: Frame, y: Frame) -> Frame:
    return x.sub(y)


def op_mul(x: Frame, y: Frame) -> Frame:
    return x.mul(y)


def op_div(x: Frame, y: Frame) -> Frame:
    return x.div(y.replace(0.0, np.nan))


# --------------------------------------------------------------------------
# time-series (look-back only)
# --------------------------------------------------------------------------
def ts_mean(x: Frame, d: int) -> Frame:
    return x.rolling(window=d, min_periods=d).mean()


def ts_std(x: Frame, d: int) -> Frame:
    return x.rolling(window=d, min_periods=d).std()


def ts_sum(x: Frame, d: int) -> Frame:
    return x.rolling(window=d, min_periods=d).sum()


def ts_delta(x: Frame, d: int) -> Frame:
    return x.diff(d)


def ts_pct_change(x: Frame, d: int) -> Frame:
    return x.pct_change(d)


def ts_argmax(x: Frame, d: int) -> Frame:
    """Offset (0..d-1) of the max within the trailing window; newest = d-1."""
    return x.rolling(window=d, min_periods=d).apply(np.argmax, raw=True)


def ts_argmin(x: Frame, d: int) -> Frame:
    return x.rolling(window=d, min_periods=d).apply(np.argmin, raw=True)


def ts_rank(x: Frame, d: int) -> Frame:
    """Rolling time-series percentile rank of the latest value in [0, 1]."""
    def _last_rank(arr: np.ndarray) -> float:
        return (arr <= arr[-1]).mean()

    return x.rolling(window=d, min_periods=d).apply(_last_rank, raw=True)


def ts_corr(x: Frame, y: Frame, d: int) -> Frame:
    """Rolling Pearson correlation between two panels, per symbol."""
    x, y = x.align(y, join="inner")
    return x.rolling(window=d, min_periods=d).corr(y)


def ts_cov(x: Frame, y: Frame, d: int) -> Frame:
    x, y = x.align(y, join="inner")
    return x.rolling(window=d, min_periods=d).cov(y)


# --------------------------------------------------------------------------
# breadth / streak (market-state inspired, see regime.py)
# --------------------------------------------------------------------------
def cs_breadth(x: Frame) -> Frame:
    """Per-date fraction of symbols with a positive value, broadcast back to
    every symbol. Turns a cross-sectional condition (e.g. limit-up flag) into
    a market-breadth time series usable inside expressions.
    """
    frac = (x > 0).sum(axis=1) / x.notna().sum(axis=1).replace(0, np.nan)
    return pd.DataFrame(
        np.repeat(frac.to_numpy()[:, None], x.shape[1], axis=1),
        index=x.index,
        columns=x.columns,
    )


def ts_consecutive(x: Frame) -> Frame:
    """Per-symbol run-length of consecutive positive values ending at each date.

    Resets to 0 whenever the value is <= 0 or missing. Models "consecutive
    limit-up boards" / streak-style breadth signals.
    """
    pos = (x > 0).astype(float)
    pos = pos.where(x.notna(), 0.0)
    # cumulative count that resets at each zero, computed column-wise
    out = pos.copy()
    arr = pos.to_numpy(copy=True)
    for j in range(arr.shape[1]):
        run = 0.0
        col = arr[:, j]
        for i in range(col.shape[0]):
            run = run + 1.0 if col[i] > 0 else 0.0
            col[i] = run
    out.iloc[:, :] = arr
    return out
