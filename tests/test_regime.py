from alpha_agent.data import load_synthetic
from alpha_agent.regime import (
    compute_indicators,
    evaluate_by_regime,
    label_regime,
)


def test_compute_indicators_shapes():
    ds = load_synthetic(n_symbols=30, n_days=120, seed=1)
    ind = compute_indicators(ds)
    frame = ind.to_frame()
    assert {"turnover", "breadth_up", "advance_decline",
            "realized_vol", "dispersion"} <= set(frame.columns)
    assert len(frame) == len(ds.dates)


def test_label_regime_values():
    ds = load_synthetic(n_symbols=30, n_days=200, seed=2)
    labels = label_regime(compute_indicators(ds))
    assert set(labels.unique()) <= {"risk_on", "neutral", "risk_off"}


def test_evaluate_by_regime_runs():
    ds = load_synthetic(n_symbols=30, n_days=200, seed=3)
    factor = -ds.panel["close"].diff(1)
    by = evaluate_by_regime(factor, ds)
    assert isinstance(by, dict)
    for v in by.values():
        assert isinstance(v, float)
