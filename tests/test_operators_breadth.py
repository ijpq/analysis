import numpy as np
import pandas as pd

from alpha_agent import expression as X
from alpha_agent.operators import library as L


def _panel_from(df: pd.DataFrame) -> dict:
    return {"close": df, "volume": df}


def test_cs_breadth_fraction():
    df = pd.DataFrame(
        [[1.0, -1.0, 2.0, np.nan]],
        index=pd.bdate_range("2024-01-01", periods=1),
        columns=list("ABCD"),
    )
    out = L.cs_breadth(df)
    # 2 positives out of 3 non-na = 0.6667, broadcast to all columns
    assert np.allclose(out.iloc[0].dropna().to_numpy(), 2 / 3)


def test_ts_consecutive_resets_on_nonpositive():
    df = pd.DataFrame(
        {"A": [1.0, 1.0, -1.0, 1.0, 1.0]},
        index=pd.bdate_range("2024-01-01", periods=5),
    )
    out = L.ts_consecutive(df)
    assert list(out["A"]) == [1.0, 2.0, 0.0, 1.0, 2.0]


def test_new_ops_via_expression():
    df = pd.DataFrame(
        np.random.default_rng(0).normal(size=(10, 4)),
        index=pd.bdate_range("2024-01-01", periods=10),
        columns=list("ABCD"),
    )
    panel = _panel_from(df)
    out = X.evaluate(["cs_breadth", ["field", "close"]], panel)
    assert out.shape == df.shape
    out2 = X.evaluate(["ts_consecutive", ["field", "close"]], panel)
    assert (out2.to_numpy() >= 0).all()
