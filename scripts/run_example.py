"""Minimal programmatic example of the mining loop."""
from __future__ import annotations

import logging

from alpha_agent.data import load_dataset
from alpha_agent.expression import to_str
from alpha_agent.search import EvolutionarySearch, SearchConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ds = load_dataset("synthetic", n_symbols=60, n_days=500, seed=7)
    cfg = SearchConfig(generations=6, population=10, backend="rule", seed=7)
    result = EvolutionarySearch(ds, cfg).run()

    print("\nAccepted pool:")
    for c in result.pool:
        m = c.evaluation.oos_metrics
        print(f"  {to_str(c.ast):55s} OOS RankIC={m.rank_ic:+.4f} novelty={c.novelty:.2f}")


if __name__ == "__main__":
    main()