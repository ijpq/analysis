"""LLM + evolutionary closed-loop cross-sectional alpha factor mining."""
from __future__ import annotations

from .agent import LLMAgent, RuleAgent, make_agent
from .data import Dataset, load_dataset, load_qlib, load_synthetic
from .evaluator import Evaluation, FactorMetrics, compute_metrics, evaluate
from .expression import EvalError, to_str
from .expression import evaluate as eval_expr
from .regime import (
    RegimeIndicators,
    compute_indicators,
    evaluate_by_regime,
    label_regime,
)
from .search import (
    Candidate,
    EvolutionarySearch,
    SearchConfig,
    SearchResult,
)

__version__ = "0.1.0"

__all__ = [
    "Dataset", "load_dataset", "load_qlib", "load_synthetic",
    "EvalError", "eval_expr", "to_str",
    "FactorMetrics", "Evaluation", "compute_metrics", "evaluate",
    "RuleAgent", "LLMAgent", "make_agent",
    "EvolutionarySearch", "SearchConfig", "SearchResult", "Candidate",
    "RegimeIndicators", "compute_indicators", "label_regime", "evaluate_by_regime",
    "__version__",
]
