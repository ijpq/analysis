"""Market regime / timing layer.

The cross-sectional alpha search (search.py) ranks symbols *within* each day.
This module adds a second, orthogonal layer: whole-market state indicators
(derivatives sentiment, liquidity, breadth) used for position gating and for
*conditioning* factor evaluation by regime.

Indicators here are ``date -> scalar`` time series (one value for the whole
market), distinct from per-symbol factors. They are inspired by common
A-share dashboards:

- derivatives sentiment : IH/IF basis, option PCR, implied vol / iVX
- liquidity / flow      : total turnover, margin-buy ratio, main-capital inflow
- breadth / emotion     : limit-up ratio, blow-up rate, advance/decline ratio

By default a synthetic-but-structured set is derived from the price panel so
the layer is runnable offline. Wire real feeds into the loaders marked TODO.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Dataset


@dataclass
class RegimeIndicators:
    """Whole-market ``date -> scalar`` indicator series."""

    turnover: pd.Series          # total market turnover (amount sum)
    breadth_up: pd.Series        # fraction of symbols up vs prior close
    advance_decline: pd.Series   # up-count / down-count
    realized_vol: pd.Series      # market realized volatility (proxy for IV/iVX)
    dispersion: pd.Series        # cross-sectional return dispersion

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "turnover": self.turnover,
                "breadth_up": self.breadth_up,
                "advance_decline": self.advance_decline,
                "realized_vol": self.realized_vol,
                "dispersion": self.dispersion,
            }
        )


def compute_indicators(ds: Dataset, vol_window: int = 20) -> RegimeIndicators:
    """Derive market-state indicators from the price/volume panel.

    Real deployments should replace/augment these with true derivatives and
    flow feeds (see ``load_external_indicators``).
    """
    close = ds.panel["close"]
    ret = close.pct_change()

    turnover = ds.panel.get("amount")
    turnover = turnover.sum(axis=1) if turnover is not None else close.sum(axis=1)

    up = (ret > 0).sum(axis=1)
    down = (ret < 0).sum(axis=1)
    valid = ret.notna().sum(axis=1).replace(0, np.nan)
    breadth_up = up / valid
    advance_decline = up / down.replace(0, np.nan)

    realized_vol = ret.std(axis=1).rolling(vol_window, min_periods=1).mean()
    dispersion = ret.std(axis=1)

    return RegimeIndicators(
        turnover=turnover,
        breadth_up=breadth_up,
        advance_decline=advance_decline,
        realized_vol=realized_vol,
        dispersion=dispersion,
    )


def load_external_indicators(*_args, **_kwargs) -> pd.DataFrame | None:
    """Placeholder for real derivatives/flow feeds.

    Intended sources (date-indexed scalar columns):
      - IH/IF basis, IH/IF open-interest change
      - 50ETF / 300ETF option PCR (volume & open-interest)
      - implied volatility / China VIX (iVX)
      - total market turnover, margin-buy ratio
      - main-capital net inflow of index heavyweights
    Return a date-indexed DataFrame, or None when unavailable.
    """
    return None  # TODO: wire Tushare/AkShare/exchange feeds here


def label_regime(
    indicators: RegimeIndicators,
    vol_quantile: float = 0.7,
    breadth_quantile: float = 0.5,
) -> pd.Series:
    """Classify each date into a coarse regime using *adaptive* quantile
    thresholds (not hard-coded magic numbers).

    Returns a Series of {"risk_on", "neutral", "risk_off"}.
    """
    df = indicators.to_frame().dropna()
    if df.empty:
        return pd.Series(dtype=object)
    vol_hi = df["realized_vol"].quantile(vol_quantile)
    breadth_mid = df["breadth_up"].quantile(breadth_quantile)

    def _label(row) -> str:
        if row["realized_vol"] >= vol_hi and row["breadth_up"] < breadth_mid:
            return "risk_off"
        if row["realized_vol"] < vol_hi and row["breadth_up"] >= breadth_mid:
            return "risk_on"
        return "neutral"

    return df.apply(_label, axis=1)


def evaluate_by_regime(factor: pd.DataFrame, ds: Dataset, **kwargs):
    """Compute RankIC of a factor *within each regime* to test robustness.

    Returns dict[regime -> mean RankIC]. This complements walk-forward
    validation by slicing on market state rather than on time.
    """
    from .evaluator import daily_rank_ic

    regimes = label_regime(compute_indicators(ds), **kwargs)
    ic = daily_rank_ic(factor, ds.fwd_ret)
    ic, reg = ic.align(regimes, join="inner")
    out: dict[str, float] = {}
    for name in ("risk_on", "neutral", "risk_off"):
        sel = ic[reg == name]
        if len(sel):
            out[name] = float(sel.mean())
    return out
