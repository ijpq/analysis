"""Operator registry: maps DSL op names -> callables + arity metadata.

The registry is the single source of truth shared by the expression
evaluator (to dispatch) and the agent/mutator (to know what is legal to
generate). Adding a new operator here makes it available everywhere.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import library as L


@dataclass(frozen=True)
class OpSpec:
    name: str
    fn: Callable
    n_frames: int   # number of DataFrame operands
    n_windows: int  # number of trailing integer-window args


# unary element-wise / cross-sectional: f(frame)
_UNARY = {
    "cs_rank": L.cs_rank,
    "cs_zscore": L.cs_zscore,
    "cs_demean": L.cs_demean,
    "log": L.op_log,
    "abs": L.op_abs,
    "sign": L.op_sign,
    "neg": L.op_neg,
    "cs_breadth": L.cs_breadth,
    "ts_consecutive": L.ts_consecutive,
}

# binary element-wise: f(frame, frame)
_BINARY = {
    "add": L.op_add,
    "sub": L.op_sub,
    "mul": L.op_mul,
    "div": L.op_div,
}

# time-series unary: f(frame, window)
_TS_UNARY = {
    "ts_mean": L.ts_mean,
    "ts_std": L.ts_std,
    "ts_sum": L.ts_sum,
    "ts_delta": L.ts_delta,
    "ts_pct_change": L.ts_pct_change,
    "ts_argmax": L.ts_argmax,
    "ts_argmin": L.ts_argmin,
    "ts_rank": L.ts_rank,
}

# time-series binary: f(frame, frame, window)
_TS_BINARY = {
    "ts_corr": L.ts_corr,
    "ts_cov": L.ts_cov,
}

REGISTRY: dict[str, OpSpec] = {}
for _n, _f in _UNARY.items():
    REGISTRY[_n] = OpSpec(_n, _f, 1, 0)
for _n, _f in _BINARY.items():
    REGISTRY[_n] = OpSpec(_n, _f, 2, 0)
for _n, _f in _TS_UNARY.items():
    REGISTRY[_n] = OpSpec(_n, _f, 1, 1)
for _n, _f in _TS_BINARY.items():
    REGISTRY[_n] = OpSpec(_n, _f, 2, 1)

UNARY_OPS = tuple(_UNARY)
BINARY_OPS = tuple(_BINARY)
TS_UNARY_OPS = tuple(_TS_UNARY)
TS_BINARY_OPS = tuple(_TS_BINARY)
ALL_OPS = tuple(REGISTRY)
