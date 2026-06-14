"""Factor evaluation + anti-overfitting guardrails.

Metrics are all cross-sectional and computed daily:
  - RankIC   : Spearman corr(factor_t, fwd_ret_{t+1}) across symbols
  - ICIR     : mean(RankIC) / std(RankIC), annualized
  - LS Sharpe: annualized Sharpe of a top-minus-bottom quantile portfolio

Guardrails:
  - in-sample / out-of-sample split + IS->OOS decay
  - walk-forward (rolling) RankIC for stability
  - incremental IC vs an existing factor pool (orthogonality / novelty)
  - deflated Sharpe ratio for multiple-testing awareness
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252


@dataclass
class FactorMetrics:
    rank_ic: float
    rank_ic_std: float
    icir: float
    ls_sharpe: float
    ls_ret_ann: float
    coverage: float
    n_days: int

    def as_dict(self) -> dict:
        return asdict(self)


def daily_rank_ic(factor: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Spearman RankIC per date (vectorized via rank + Pearson on ranks)."""
    f, y = factor.align(fwd, join="inner")
    fr = f.rank(axis=1)
    yr = y.rank(axis=1)
    fr = fr.where(y.notna())
    yr = yr.where(f.notna())
    fc = fr.sub(fr.mean(axis=1), axis=0)
    yc = yr.sub(yr.mean(axis=1), axis=0)
    cov = (fc * yc).sum(axis=1)
    denom = np.sqrt((fc**2).sum(axis=1) * (yc**2).sum(axis=1))
    ic = cov / denom.replace(0.0, np.nan)
    valid = (f.notna() & y.notna()).sum(axis=1) >= 5
    return ic.where(valid).dropna()


def long_short_returns(factor: pd.DataFrame, fwd: pd.DataFrame, q: float = 0.2) -> pd.Series:
    """Daily return of an equal-weight top-quantile minus bottom-quantile book."""
    f, y = factor.align(fwd, join="inner")
    out = {}
    for dt in f.index:
        row = f.loc[dt]
        ret = y.loc[dt]
        mask = row.notna() & ret.notna()
        row, ret = row[mask], ret[mask]
        n = len(row)
        if n < 10:
            continue
        k = max(1, int(n * q))
        order = row.sort_values()
        shorts = order.index[:k]
        longs = order.index[-k:]
        out[dt] = ret[longs].mean() - ret[shorts].mean()
    return pd.Series(out, dtype=float)


def compute_metrics(factor: pd.DataFrame, fwd: pd.DataFrame, q: float = 0.2) -> FactorMetrics:
    ic = daily_rank_ic(factor, fwd)
    ls = long_short_returns(factor, fwd, q=q)
    mean_ic = float(ic.mean()) if len(ic) else 0.0
    std_ic = float(ic.std(ddof=1)) if len(ic) > 1 else 0.0
    icir = float(mean_ic / std_ic * np.sqrt(ANN)) if std_ic > 0 else 0.0
    if len(ls) > 1 and ls.std(ddof=1) > 0:
        sharpe = float(ls.mean() / ls.std(ddof=1) * np.sqrt(ANN))
        ret_ann = float(ls.mean() * ANN)
    else:
        sharpe = ret_ann = 0.0
    f, y = factor.align(fwd, join="inner")
    coverage = float((f.notna() & y.notna()).sum(axis=1).mean() / max(1, f.shape[1]))
    return FactorMetrics(mean_ic, std_ic, icir, sharpe, ret_ann, coverage, int(len(ic)))


@dataclass
class Evaluation:
    is_metrics: FactorMetrics
    oos_metrics: FactorMetrics
    full_metrics: FactorMetrics
    walkforward_ic: list[float]
    ic_decay: float
    deflated_sharpe: float
    ic_series: pd.Series

    def summary(self) -> dict:
        return {
            "is": self.is_metrics.as_dict(),
            "oos": self.oos_metrics.as_dict(),
            "full": self.full_metrics.as_dict(),
            "ic_decay": self.ic_decay,
            "deflated_sharpe": self.deflated_sharpe,
            "walkforward_ic_mean": float(np.mean(self.walkforward_ic))
            if self.walkforward_ic else 0.0,
        }


def evaluate(
    factor: pd.DataFrame,
    fwd: pd.DataFrame,
    oos_frac: float = 0.4,
    n_folds: int = 5,
    n_trials: int = 1,
) -> Evaluation:
    """Full evaluation with IS/OOS split, walk-forward and deflated Sharpe."""
    f, y = factor.align(fwd, join="inner")
    dates = f.index
    if len(dates) < 20:
        empty = FactorMetrics(0, 0, 0, 0, 0, 0, 0)
        return Evaluation(empty, empty, empty, [], 0.0, 0.0, pd.Series(dtype=float))

    split = int(len(dates) * (1 - oos_frac))
    is_dates, oos_dates = dates[:split], dates[split:]

    is_m = compute_metrics(f.loc[is_dates], y.loc[is_dates])
    oos_m = compute_metrics(f.loc[oos_dates], y.loc[oos_dates])
    full_m = compute_metrics(f, y)
    ic_series = daily_rank_ic(f, y)

    # walk-forward rolling RankIC
    wf = []
    fold = max(1, len(dates) // n_folds)
    for i in range(n_folds):
        seg = dates[i * fold:(i + 1) * fold]
        if len(seg) < 10:
            continue
        wf.append(float(daily_rank_ic(f.loc[seg], y.loc[seg]).mean()))

    decay = is_m.rank_ic - oos_m.rank_ic
    dsr = deflated_sharpe_ratio(full_m.ls_sharpe, full_m.n_days, n_trials)
    return Evaluation(is_m, oos_m, full_m, wf, decay, dsr, ic_series)


def deflated_sharpe_ratio(sharpe_ann: float, n_obs: int, n_trials: int) -> float:
    """Probability the strategy's true Sharpe > 0 after correcting for the
    number of trials (Bailey & Lopez de Prado). Daily Sharpe assumed."""
    if n_obs < 10 or n_trials < 1:
        return 0.0
    sr = sharpe_ann / np.sqrt(ANN)  # per-period
    if n_trials > 1:
        emax = (1 - np.euler_gamma) * stats.norm.ppf(1 - 1.0 / n_trials) + \
            np.euler_gamma * stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
        sr0 = emax / np.sqrt(n_obs)
    else:
        sr0 = 0.0
    z = (sr - sr0) * np.sqrt(n_obs - 1)
    return float(stats.norm.cdf(z))


def incremental_ic(new_ic: pd.Series, pool_ics: list[pd.Series]) -> float:
    """Novelty = 1 - max |corr(new IC series, each pooled IC series)|.

    A simple, fast orthogonality proxy on the *timing* of the signal.
    Production systems should also regress the factor's exposure on the pool
    and re-score on the residual.
    """
    if not pool_ics:
        return 1.0
    best = 0.0
    for prev in pool_ics:
        a, b = new_ic.align(prev, join="inner")
        if len(a) < 5:
            continue
        c = a.corr(b)
        if pd.notna(c):
            best = max(best, abs(float(c)))
    return 1.0 - best
