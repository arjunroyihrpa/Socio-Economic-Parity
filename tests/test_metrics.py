import pandas as pd

from separity import calculate_metrics, calculate_ppr


def test_calculate_ppr():
    df = pd.DataFrame({"pred": [1, 0, 1, 1]})
    assert calculate_ppr(df, "pred", 1) == 0.75


def test_calculate_metrics():
    df = pd.DataFrame({"y_true": [1, 1, 0, 0], "y_pred": [1, 0, 1, 0]})
    metrics = calculate_metrics(df, classes=(1, 0))
    assert metrics == {"PPR": 0.5, "TPR": 0.5, "FPR": 0.5}
