
from alpha_agent.data import load_synthetic
from alpha_agent.evaluator import (
    compute_metrics,
    daily_rank_ic,
    deflated_sharpe_ratio,
    evaluate,
    incremental_ic,
)


def _signal_factor(ds):
    # the synthetic market embeds short-term reversal: -delta(close,1)
    return -ds.panel["close"].diff(1)


def test_embedded_signal_has_positive_ic():
    ds = load_synthetic(n_symbols=40, n_days=300, seed=5)
    ic = daily_rank_ic(_signal_factor(ds), ds.fwd_ret)
    assert ic.mean() > 0.0


def test_metrics_fields():
    ds = load_synthetic(n_symbols=30, n_days=200, seed=1)
    m = compute_metrics(_signal_factor(ds), ds.fwd_ret)
    assert m.n_days > 0
    assert 0.0 <= m.coverage <= 1.0


def test_evaluate_splits_is_oos():
    ds = load_synthetic(n_symbols=30, n_days=200, seed=1)
    ev = evaluate(_signal_factor(ds), ds.fwd_ret, oos_frac=0.4)
    assert ev.is_metrics.n_days > 0 and ev.oos_metrics.n_days > 0
    assert len(ev.walkforward_ic) >= 1


def test_incremental_ic_detects_duplicate():
    ds = load_synthetic(n_symbols=30, n_days=200, seed=2)
    ic = daily_rank_ic(_signal_factor(ds), ds.fwd_ret)
    # identical series -> zero novelty
    assert incremental_ic(ic, [ic]) < 1e-6
    # empty pool -> full novelty
    assert incremental_ic(ic, []) == 1.0


def test_deflated_sharpe_monotonic_in_trials():
    a = deflated_sharpe_ratio(2.0, 250, 1)
    b = deflated_sharpe_ratio(2.0, 250, 1000)
    assert a >= b
