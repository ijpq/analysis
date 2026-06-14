"""Evolutionary search loop tying the whole pipeline together.

Maps 1:1 to the architecture diagram:
    Context  -> data.load_dataset + operators
    Generate -> agent.seed / agent.mutate
    Sandbox  -> expression.evaluate (raises EvalError)
    Evaluate -> evaluator.evaluate (RankIC/ICIR/Sharpe + guardrails)
    Feedback -> error traceback OR metrics -> agent (self-reflection)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import expression as X
from .agent import RuleAgent, make_agent
from .data import Dataset
from .evaluator import Evaluation, evaluate, incremental_ic

log = logging.getLogger("alpha_agent.search")


@dataclass
class Candidate:
    ast: Any
    evaluation: Evaluation | None = None
    error: str | None = None
    novelty: float = 1.0

    @property
    def fitness(self) -> float:
        if self.evaluation is None:
            return -1e9
        oos = self.evaluation.oos_metrics.rank_ic
        # reward OOS IC, novelty, and penalize IS->OOS overfit decay
        return oos * (0.5 + 0.5 * self.novelty) - 0.5 * max(0.0, self.evaluation.ic_decay)


@dataclass
class SearchConfig:
    generations: int = 8
    population: int = 12
    elite: int = 4
    accept_oos_ic: float = 0.02
    accept_novelty: float = 0.3
    oos_frac: float = 0.4
    seed: int = 0
    backend: str = "auto"


@dataclass
class SearchResult:
    pool: list[Candidate] = field(default_factory=list)
    best: Candidate | None = None
    history: list[dict] = field(default_factory=list)


class EvolutionarySearch:
    def __init__(self, dataset: Dataset, config: SearchConfig | None = None,
                 agent: RuleAgent | None = None):
        self.ds = dataset
        self.cfg = config or SearchConfig()
        self.agent = agent or make_agent(seed=self.cfg.seed, backend=self.cfg.backend)
        self.pool: list[Candidate] = []
        self.pool_ics: list[pd.Series] = []

    # ----------------------------------------------------------- internals
    def _evaluate_one(self, ast: Any) -> Candidate:
        try:
            factor = X.evaluate(ast, self.ds.panel)        # sandbox
        except X.EvalError as exc:
            return Candidate(ast=ast, error=str(exc))
        ev = evaluate(factor, self.ds.fwd_ret, oos_frac=self.cfg.oos_frac,
                      n_trials=max(1, self.cfg.generations * self.cfg.population))
        nov = incremental_ic(ev.ic_series, self.pool_ics)
        return Candidate(ast=ast, evaluation=ev, novelty=nov)

    def _maybe_accept(self, cand: Candidate) -> bool:
        if cand.evaluation is None:
            return False
        m = cand.evaluation.oos_metrics
        if m.rank_ic >= self.cfg.accept_oos_ic and cand.novelty >= self.cfg.accept_novelty:
            self.pool.append(cand)
            self.pool_ics.append(cand.evaluation.ic_series)
            return True
        return False

    # ---------------------------------------------------------------- main
    def run(self) -> SearchResult:
        result = SearchResult()
        population = self.agent.seed()
        best: Candidate | None = None

        for gen in range(self.cfg.generations):
            scored = [self._evaluate_one(ast) for ast in population]
            valid = [c for c in scored if c.evaluation is not None]
            valid.sort(key=lambda c: c.fitness, reverse=True)

            for c in valid:
                if self._maybe_accept(c):
                    break

            if valid and (best is None or valid[0].fitness > best.fitness):
                best = valid[0]

            n_err = sum(1 for c in scored if c.error)
            top = valid[0] if valid else None
            log.info(
                "gen %d | valid=%d err=%d | best OOS RankIC=%.4f ICIR=%.2f pool=%d",
                gen, len(valid), n_err,
                top.evaluation.oos_metrics.rank_ic if top else 0.0,
                top.evaluation.oos_metrics.icir if top else 0.0,
                len(self.pool),
            )
            result.history.append({
                "gen": gen,
                "best_oos_ic": top.evaluation.oos_metrics.rank_ic if top else 0.0,
                "errors": n_err,
                "pool": len(self.pool),
            })

            population = self._next_generation(scored, valid)

        result.pool = self.pool
        result.best = best
        return result

    def _next_generation(self, scored, valid):
        elites = valid[: self.cfg.elite] or scored[:2]
        parents = [c.ast for c in elites]
        err_map = {id(c.ast): c.error for c in scored if c.error}
        nxt = []
        for i in range(self.cfg.population):
            parent = parents[i % len(parents)]
            fb: dict = {}
            if err_map.get(id(parent)):
                fb = {"error": err_map[id(parent)]}
            else:
                src = next((c for c in elites if c.ast is parent), None)
                if src and src.evaluation is not None:
                    fb = {
                        "metrics": src.evaluation.oos_metrics.as_dict(),
                        "incremental_ic": src.novelty,
                    }
                if len(parents) >= 2:
                    fb["mate"] = parents[(i + 1) % len(parents)]
            nxt.append(self.agent.mutate(parent, fb))
        return nxt
