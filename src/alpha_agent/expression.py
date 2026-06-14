"""Alpha expression AST: S-expression DSL + safe evaluator.

A factor is a JSON-serializable nested list (S-expression), e.g.::

    ["neg",
     ["ts_corr",
      ["cs_rank", ["ts_delta", ["log", ["field", "volume"]], 2]],
      ["cs_rank", ["div", ["sub", ["field", "close"], ["field", "open"]],
                          ["field", "open"]]],
      6]]

This is the structure the evolutionary/LLM agent mutates. Evaluation runs
purely through the operator registry (no ``eval``/``exec``/imports) -> the
"sandbox". Malformed trees raise :class:`EvalError`, whose message is fed
back to the agent for self-correction.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from .operators.registry import REGISTRY

FIELDS = ("open", "high", "low", "close", "volume", "vwap", "amount")

AST = list  # alias for readability


class EvalError(Exception):
    """Malformed AST or dimension/type misuse; surfaced to the agent."""


def _field(name: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if name not in panel:
        raise EvalError(f"unknown field: {name!r} (have {sorted(panel)})")
    return panel[name]


def evaluate(node: Any, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate an AST against a dict of wide-format field DataFrames."""
    if not isinstance(node, list) or not node:
        raise EvalError(f"node must be a non-empty list, got {node!r}")

    head = node[0]
    if not isinstance(head, str):
        raise EvalError(f"operator name must be a string, got {head!r}")

    if head == "field":
        if len(node) != 2 or not isinstance(node[1], str):
            raise EvalError('field expects exactly one string: ["field", "close"]')
        return _field(node[1], panel)

    spec = REGISTRY.get(head)
    if spec is None:
        raise EvalError(f"unknown operator: {head!r}")

    expected = 1 + spec.n_frames + spec.n_windows
    if len(node) != expected:
        raise EvalError(
            f"{head} expects {spec.n_frames} expr(s) and {spec.n_windows} "
            f"window(s) (arity {expected - 1}), got {len(node) - 1}"
        )

    frame_args = [evaluate(node[1 + i], panel) for i in range(spec.n_frames)]
    window_args = []
    for j in range(spec.n_windows):
        w = node[1 + spec.n_frames + j]
        if not isinstance(w, int) or isinstance(w, bool):
            raise EvalError(f"{head} window must be an int, got {w!r}")
        if w < 1:
            raise EvalError(f"{head} window must be >= 1, got {w}")
        window_args.append(w)

    try:
        out = spec.fn(*frame_args, *window_args)
    except EvalError:
        raise
    except Exception as exc:  # numeric / alignment failure -> feedback signal
        raise EvalError(f"{head} runtime error: {type(exc).__name__}: {exc}") from exc

    if not isinstance(out, pd.DataFrame):
        out = pd.DataFrame(out)
    return out


def to_str(node: Any) -> str:
    """Human-readable rendering of an AST."""
    if not isinstance(node, list):
        return repr(node)
    if node[0] == "field":
        return str(node[1])
    return f"{node[0]}({', '.join(to_str(a) for a in node[1:])})"


def depth(node: Any) -> int:
    if not isinstance(node, list):
        return 0
    return 1 + max((depth(a) for a in node[1:]), default=0)


def size(node: Any) -> int:
    if not isinstance(node, list):
        return 0
    return 1 + sum(size(a) for a in node[1:])


def iter_subexprs(node: Any, path: tuple[int, ...] = ()):
    """Yield ``(path, subnode)`` for every list node (for mutation)."""
    if isinstance(node, list) and node and isinstance(node[0], str):
        yield path, node
        for i, child in enumerate(node[1:], start=1):
            yield from iter_subexprs(child, path + (i,))
