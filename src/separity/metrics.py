"""Common classification and fairness metric helpers."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def calculate_ppr(data: pd.DataFrame, ypred_col: str = "y_true", pos_class: object = 1) -> float:
    """Calculate the positive prediction rate for a dataframe column."""
    if ypred_col not in data.columns:
        raise ValueError(f"Column '{ypred_col}' not found in dataframe.")
    total = len(data)
    if total == 0:
        return 0.0
    return float((data[ypred_col] == pos_class).sum() / total)

def calculate_continuous_ppr(
    group_underprivileged: pd.DataFrame,
    overall_data: pd.DataFrame,
    col_ypred: str,
    x_c: str,
    period: list[int],
    raw: bool = False
) -> pd.DataFrame:

    prs = []
    visited = set()

    for i in range(min(period), max(period) + 1):
        q = overall_data[x_c].quantile(i / 100)

        subset = group_underprivileged[group_underprivileged[x_c] >= q]

        if subset.empty:
            ppr = float("nan")
        else:
            ppr = calculate_ppr(subset, ypred_col=col_ypred)

        if raw:
            if q not in visited:
                prs.append((q, ppr))
                visited.add(q)
        else:
            prs.append((100 - i, ppr))

    col_name = "Top p%"
    return pd.DataFrame(prs, columns=[col_name, "PPR"])

def calculate_metrics(
    data: pd.DataFrame,
    ypred_col: str = "y_pred",
    ytrue_col: str = "y_true",
    classes: Sequence[object] = (1, 0),
) -> dict[str, float]:
    """Calculate PPR, TPR, and FPR.

    Parameters
    ----------
    data:
        DataFrame containing prediction and ground-truth columns.
    ypred_col:
        Prediction column name.
    ytrue_col:
        Ground-truth column name.
    classes:
        Sequence whose first element is treated as the positive class.
    """
    if ytrue_col not in data.columns or ypred_col not in data.columns:
        raise ValueError("DataFrame must contain y_true and y_pred columns.")
    if not classes:
        raise ValueError("classes must contain at least one positive-class value.")

    positive_class = classes[0]
    total = len(data)
    if total == 0:
        return {"PPR": 0.0, "TPR": 0.0, "FPR": 0.0}

    positive_predictions = (data[ypred_col] == positive_class).sum()
    true_positives = ((data[ytrue_col] == positive_class) & (data[ypred_col] == positive_class)).sum()
    false_positives = ((data[ytrue_col] != positive_class) & (data[ypred_col] == positive_class)).sum()
    actual_positives = (data[ytrue_col] == positive_class).sum()
    actual_negatives = (data[ytrue_col] != positive_class).sum()

    return {
        "PPR": float(positive_predictions / total),
        "TPR": float(true_positives / actual_positives) if actual_positives else 0.0,
        "FPR": float(false_positives / actual_negatives) if actual_negatives else 0.0,
    }
