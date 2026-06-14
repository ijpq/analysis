"""Pluggable data backend.

``load_dataset`` returns:
    panel   : dict[field -> DataFrame(date x symbol)]
    fwd_ret : DataFrame(date x symbol) of next-period simple returns (the label)

Backends:
- :func:`load_synthetic` : deterministic synthetic market with an embedded,
  recoverable signal (short-term reversal + volume-confirmed momentum). Lets
  the full loop run with zero external data.
- :func:`load_qlib`      : real features via Qlib when installed and a data
  bundle exists (e.g. ~/.qlib/qlib_data/cn_data).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume", "vwap", "amount")


@dataclass
class Dataset:
    panel: dict[str, pd.DataFrame]
    fwd_ret: pd.DataFrame

    @property
    def dates(self) -> pd.Index:
        return self.fwd_ret.index

    @property
    def symbols(self) -> pd.Index:
        return self.fwd_ret.columns


def load_dataset(source: str = "auto", **kwargs) -> Dataset:
    if source in ("qlib", "auto"):
        ds = load_qlib(**_filter(kwargs, load_qlib))
        if ds is not None:
            return ds
        if source == "qlib":
            raise RuntimeError("Qlib backend requested but unavailable (see logs).")
    return load_synthetic(**_filter(kwargs, load_synthetic))


def _filter(kwargs: dict, fn) -> dict:
    import inspect

    allowed = set(inspect.signature(fn).parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def load_synthetic(n_symbols: int = 60, n_days: int = 500, seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    quality = rng.normal(0, 1, n_symbols)          # latent cross-sectional alpha
    log_price = np.log(rng.uniform(10, 100, n_symbols))
    prev_ret = np.zeros(n_symbols)

    rows_close, rows_open, rows_high = [], [], []
    rows_low, rows_vol, rows_vwap = [], [], []
    for _ in range(n_days):
        # embedded signal: mean-revert on yesterday's move + quality drift
        drift = 0.0006 * quality - 0.06 * prev_ret
        shock = rng.normal(0, 0.02, n_symbols)
        ret = drift + shock
        prev_ret = ret

        o = np.exp(log_price)
        log_price = log_price + ret
        c = np.exp(log_price)
        hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n_symbols)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n_symbols)))
        vol = np.maximum(
            1.0,
            1e6 * (1 + 0.5 * quality) * (1 + 4 * np.abs(ret) + rng.normal(0, 0.1, n_symbols)),
        )
        vwap = (o + c + hi + lo) / 4.0

        rows_open.append(o)
        rows_close.append(c)
        rows_high.append(hi)
        rows_low.append(lo)
        rows_vol.append(vol)
        rows_vwap.append(vwap)

    def _df(rows):
        return pd.DataFrame(np.vstack(rows), index=dates, columns=symbols)

    panel = {
        "open": _df(rows_open), "high": _df(rows_high), "low": _df(rows_low),
        "close": _df(rows_close), "volume": _df(rows_vol), "vwap": _df(rows_vwap),
    }
    panel["amount"] = panel["vwap"] * panel["volume"]
    fwd = _forward_return(panel["close"])
    return Dataset(panel=panel, fwd_ret=fwd)


def _forward_return(close: pd.DataFrame) -> pd.DataFrame:
    return close.shift(-1) / close - 1.0


def load_qlib(
    provider_uri: str = "~/.qlib/qlib_data/cn_data",
    region: str = "cn",
    market: str = "csi300",
    n_symbols: int | None = 100,
    start_time: str = "2018-01-01",
    end_time: str = "2020-12-31",
) -> Dataset | None:
    """Load OHLCV from Qlib; returns None if Qlib or its data is unavailable."""
    import os.path as _osp

    if not _osp.isdir(_osp.expanduser(provider_uri)):
        # no local data bundle -> let callers fall back without paying init cost
        return None
    try:
        import qlib
        from qlib.constant import REG_CN, REG_US
        from qlib.data import D
    except Exception:
        return None
    try:
        qlib.init(
            provider_uri=provider_uri,
            region=REG_CN if region == "cn" else REG_US,
        )
        insts = D.instruments(market=market)
        syms = D.list_instruments(insts, as_list=True)
        if n_symbols:
            syms = syms[:n_symbols]
        fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap"]
        df = D.features(syms, fields, start_time=start_time, end_time=end_time)
        df.columns = [c.strip("$") for c in df.columns]
        # MultiIndex (instrument, datetime) -> wide DataFrames per field
        panel: dict[str, pd.DataFrame] = {}
        for f in df.columns:
            wide = df[f].unstack(level=0).sort_index()
            panel[f] = wide
        panel["amount"] = panel["vwap"] * panel["volume"]
        fwd = _forward_return(panel["close"])
        return Dataset(panel=panel, fwd_ret=fwd)
    except Exception:
        return None
