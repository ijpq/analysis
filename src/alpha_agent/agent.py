"""The mining agent: proposes seed factors and mutates/crosses them.

Two interchangeable backends:
  - :class:`RuleAgent` : deterministic AST rewriter (mutation + crossover).
    Emulates an LLM's edits with zero network -> the loop runs fully offline.
  - :class:`LLMAgent`  : calls an OpenAI-compatible chat API for semantic
    mutation, with automatic fallback to :class:`RuleAgent` on any failure.

Both expose: ``seed() -> list[AST]`` and ``mutate(parent, feedback) -> AST``.
"""
from __future__ import annotations

import copy
import json
import os
import random
from typing import Any

from . import expression as X
from .operators.registry import (
    BINARY_OPS,
    TS_BINARY_OPS,
    TS_UNARY_OPS,
    UNARY_OPS,
)

FIELDS = ("open", "high", "low", "close", "volume", "vwap", "amount")
WINDOWS = (2, 3, 5, 10, 20, 30, 60)

SEED_FACTORS: list[Any] = [
    ["neg", ["cs_rank", ["ts_delta", ["field", "close"], 1]]],           # ST reversal
    ["cs_rank", ["ts_delta", ["field", "close"], 20]],                   # momentum
    ["neg", ["ts_corr", ["field", "open"], ["field", "volume"], 10]],    # vol divergence
    ["neg", ["ts_corr",
             ["cs_rank", ["ts_delta", ["log", ["field", "volume"]], 2]],
             ["cs_rank", ["div", ["sub", ["field", "close"], ["field", "open"]],
                          ["field", "open"]]],
             6]],
    ["cs_rank", ["div", ["ts_std", ["field", "close"], 20], ["field", "close"]]],  # inv-vol
]


class RuleAgent:
    def __init__(self, seed: int = 0, max_depth: int = 6):
        self.rng = random.Random(seed)
        self.max_depth = max_depth

    # ------------------------------------------------------------------ API
    def seed(self) -> list[Any]:
        return [copy.deepcopy(s) for s in SEED_FACTORS]

    def mutate(self, parent: Any, feedback: dict | None = None) -> Any:
        feedback = feedback or {}
        if feedback.get("error"):
            return self._simplify(parent)
        mate = feedback.get("mate")
        ops = ["swap_field", "tweak_window", "wrap_unary", "replace_op", "negate"]
        if mate is not None:
            ops.append("crossover")
        for _ in range(8):
            strat = self.rng.choice(ops)
            child = getattr(self, f"_{strat}")(copy.deepcopy(parent), mate)
            if X.depth(child) <= self.max_depth:
                return child
        return self._simplify(parent)

    # ----------------------------------------------------------- mutations
    def _subexprs(self, node):
        return list(X.iter_subexprs(node))

    def _set_at(self, root, path, value):
        if not path:
            return value
        cur = root
        for p in path[:-1]:
            cur = cur[p]
        cur[path[-1]] = value
        return root

    def _swap_field(self, node, mate=None):
        fields = [(p, s) for p, s in self._subexprs(node) if s[0] == "field"]
        if not fields:
            return node
        p, s = self.rng.choice(fields)
        newf = self.rng.choice([f for f in FIELDS if f != s[1]])
        return self._set_at(node, p, ["field", newf])

    def _tweak_window(self, node, mate=None):
        cands = [(p, s) for p, s in self._subexprs(node)
                 if s[0] in TS_UNARY_OPS + TS_BINARY_OPS]
        if not cands:
            return node
        p, s = self.rng.choice(cands)
        s2 = copy.deepcopy(s)
        s2[-1] = self.rng.choice(WINDOWS)
        return self._set_at(node, p, s2)

    def _wrap_unary(self, node, mate=None):
        p, s = self.rng.choice(self._subexprs(node))
        op = self.rng.choice(UNARY_OPS)
        return self._set_at(node, p, [op, copy.deepcopy(s)])

    def _replace_op(self, node, mate=None):
        # swap a binary op for another binary op (same arity)
        cands = [(p, s) for p, s in self._subexprs(node) if s[0] in BINARY_OPS]
        if not cands:
            return self._wrap_unary(node)
        p, s = self.rng.choice(cands)
        s2 = copy.deepcopy(s)
        s2[0] = self.rng.choice([o for o in BINARY_OPS if o != s[0]])
        return self._set_at(node, p, s2)

    def _negate(self, node, mate=None):
        return ["neg", copy.deepcopy(node)]

    def _crossover(self, node, mate):
        if mate is None:
            return node
        pa, _ = self.rng.choice(self._subexprs(node))
        _, sb = self.rng.choice(self._subexprs(mate))
        return self._set_at(node, pa, copy.deepcopy(sb))

    def _simplify(self, node):
        subs = [s for _, s in self._subexprs(node) if 1 <= X.depth(s) <= 3]
        return copy.deepcopy(self.rng.choice(subs)) if subs else copy.deepcopy(SEED_FACTORS[0])


class LLMAgent(RuleAgent):
    SYSTEM = (
        "You are a quantitative researcher mining cross-sectional alpha factors. "
        "Return ONLY one JSON S-expression (a nested list) and nothing else on the "
        "final line.\n"
        f"Unary ops: {list(UNARY_OPS)}.\n"
        f"Binary ops (two exprs): {list(BINARY_OPS)}.\n"
        f"Time-series ops (expr, int_window): {list(TS_UNARY_OPS)}.\n"
        f"Time-series binary (expr, expr, int_window): {list(TS_BINARY_OPS)}.\n"
        f"Fields: ['field', name] with name in {list(FIELDS)}.\n"
        'Example: ["neg", ["cs_rank", ["ts_delta", ["field", "close"], 1]]]'
    )

    def __init__(self, seed: int = 0, model: str | None = None, max_depth: int = 6):
        super().__init__(seed, max_depth)
        self.model = model or os.environ.get("ALPHA_LLM_MODEL", "gpt-4o-mini")
        self._client = None
        if os.environ.get("OPENAI_API_KEY"):
            try:
                from openai import OpenAI

                self._client = OpenAI()
            except Exception:
                self._client = None

    def mutate(self, parent: Any, feedback: dict | None = None) -> Any:
        if self._client is None:
            return super().mutate(parent, feedback)
        try:
            prompt = self._prompt(parent, feedback or {})
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.8,
                messages=[
                    {"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            ast = self._parse(resp.choices[0].message.content)
            if ast is not None and X.depth(ast) <= self.max_depth:
                return ast
        except Exception:
            pass
        return super().mutate(parent, feedback)

    def _prompt(self, parent, feedback):
        lines = ["Parent factor:", json.dumps(parent)]
        if feedback.get("error"):
            lines += ["It FAILED:", str(feedback["error"]),
                      "Return a corrected factor."]
        else:
            lines += ["OOS metrics:", json.dumps(feedback.get("metrics", {})),
                      f"Novelty (1=new): {feedback.get('incremental_ic', 1.0):.2f}",
                      "Propose an improved, economically-motivated variant. Reason "
                      "briefly, then output the JSON S-expression on the LAST line."]
        return "\n".join(lines)

    @staticmethod
    def _parse(text: str) -> Any | None:
        for line in reversed((text or "").splitlines()):
            line = line.strip().strip("`").removeprefix("json").strip()
            if line.startswith("["):
                try:
                    return json.loads(line)
                except Exception:
                    continue
        try:
            return json.loads(text)
        except Exception:
            return None


def make_agent(seed: int = 0, backend: str = "auto") -> RuleAgent:
    if backend == "rule":
        return RuleAgent(seed=seed)
    if backend == "llm" or (backend == "auto" and os.environ.get("OPENAI_API_KEY")):
        return LLMAgent(seed=seed)
    return RuleAgent(seed=seed)
