from alpha_agent import expression as X
from alpha_agent.agent import RuleAgent
from alpha_agent.data import load_synthetic
from alpha_agent.search import EvolutionarySearch, SearchConfig


def test_rule_agent_mutations_stay_valid():
    ds = load_synthetic(n_symbols=20, n_days=120, seed=0)
    agent = RuleAgent(seed=0)
    n_ok = 0
    for ast in agent.seed():
        for _ in range(20):
            child = agent.mutate(ast, {})
            try:
                X.evaluate(child, ds.panel)
                n_ok += 1
            except X.EvalError:
                pass
    # the vast majority of rule-based mutations should be evaluable
    assert n_ok > 50


def test_agent_self_corrects_on_error():
    agent = RuleAgent(seed=0)
    bad = ["ts_delta", ["field", "close"]]  # malformed
    fixed = agent.mutate(bad, {"error": "ts_delta expects window"})
    assert X.depth(fixed) >= 1


def test_search_runs_and_finds_pool():
    ds = load_synthetic(n_symbols=25, n_days=180, seed=1)
    cfg = SearchConfig(generations=3, population=6, backend="rule", seed=1)
    res = EvolutionarySearch(ds, cfg).run()
    assert res.best is not None
    assert res.best.evaluation.oos_metrics.rank_ic > 0.0
