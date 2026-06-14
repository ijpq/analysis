import numpy as np
import pandas as pd
import pytest

from alpha_agent import expression as X
from alpha_agent.data import load_synthetic


@pytest.fixture(scope="module")
def panel():
    return load_synthetic(n_symbols=20, n_days=120, seed=3).panel


def test_field_access(panel):
    out = X.evaluate(["field", "close"], panel)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == panel["close"].shape


def test_cs_rank_in_unit_interval(panel):
    out = X.evaluate(["cs_rank", ["field", "close"]], panel)
    vals = out.to_numpy()
    vals = vals[~np.isnan(vals)]
    assert vals.min() >= 0.0 and vals.max() <= 1.0


def test_ts_delta_shifts(panel):
    out = X.evaluate(["ts_delta", ["field", "close"], 1], panel)
    # first row is NaN (no prior obs)
    assert out.iloc[0].isna().all()


def test_unknown_field_raises(panel):
    with pytest.raises(X.EvalError):
        X.evaluate(["field", "nope"], panel)


def test_unknown_operator_raises(panel):
    with pytest.raises(X.EvalError):
        X.evaluate(["frobnicate", ["field", "close"]], panel)


def test_arity_mismatch_raises(panel):
    with pytest.raises(X.EvalError):
        X.evaluate(["ts_delta", ["field", "close"]], panel)  # missing window


def test_bad_window_raises(panel):
    with pytest.raises(X.EvalError):
        X.evaluate(["ts_mean", ["field", "close"], 0], panel)
    with pytest.raises(X.EvalError):
        X.evaluate(["ts_mean", ["field", "close"], "x"], panel)


def test_to_str_roundtrip():
    ast = ["neg", ["cs_rank", ["ts_delta", ["field", "close"], 1]]]
    assert X.to_str(ast) == "neg(cs_rank(ts_delta(close, 1)))"


def test_no_lookahead_in_ts_ops(panel):
    # ts ops must only depend on past rows: truncating future rows must not
    # change earlier outputs.
    full = X.evaluate(["ts_mean", ["field", "close"], 5], panel)
    half = X.evaluate(["ts_mean", ["field", "close"], 5],
                      {k: v.iloc[:60] for k, v in panel.items()})
    pd.testing.assert_frame_equal(full.iloc[:60], half, check_freq=False)
