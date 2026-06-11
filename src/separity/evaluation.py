"""Evaluation helpers for socio-economic parity."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


class SEParityDifference:
    """Evaluate weighted socio-economic parity differences for predictions."""

    def __init__(
        self,
        tau: float | None = None,
        lambda_e: float | None = None,
        *,
        f_privilege=None,
        f_effort=None,
        f_a=None,
    ) -> None:
        self.tau = 0.5 if tau is None else tau
        self.lambda_e = lambda_e
        self.f_privilege = f_privilege
        self.f_effort = f_effort
        self.f_a = f_a

    def _utilities(self, y_true: pd.Series) -> np.ndarray:
        utilities = np.vstack(
            [np.zeros(y_true.shape, dtype=np.float64), np.ones(y_true.shape, dtype=np.float64)]
        ).T

        if self.f_privilege is None or self.f_effort is None:
            return utilities

        privilege = pd.Series(self.f_privilege, index=y_true.index).astype(float)
        effort = pd.Series(self.f_effort, index=y_true.index).astype(float).replace(0, np.nan)
        low_privilege = privilege < privilege.quantile(self.tau)

        if self.f_a is not None:
            groups = pd.Series(self.f_a, index=y_true.index)
            for group in groups.dropna().unique():
                group_mask = groups == group
                self._update_utilities(utilities, effort, low_privilege & group_mask, group_mask)
        else:
            self._update_utilities(utilities, effort, low_privilege, pd.Series(True, index=y_true.index))
        return utilities

    def _update_utilities(self, utilities, effort, update_mask, baseline_mask) -> None:
        baseline_effort = effort.loc[baseline_mask]
        if baseline_effort.dropna().empty:
            return
        baseline = (
            baseline_effort.quantile(self.lambda_e)
            if self.lambda_e is not None
            else baseline_effort.mean()
        )
        values = 1 + (baseline_effort - baseline) / baseline_effort
        values = values.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=1.0)
        selected = values.index.intersection(values.index[update_mask.loc[values.index]])
        utilities[selected.to_numpy(), 1] = values.loc[selected].to_numpy(dtype=float)

    def evaluate(
        self,
        y_pred,
        y_true,
        sensitive_features,
        agg: Literal["worst_case", "mean"] = "worst_case",
    ) -> dict[str, object]:
        """Return weighted parity differences across sensitive groups."""
        y_pred = pd.Series(y_pred).astype(float).reset_index(drop=True)
        y_true = pd.Series(y_true).reset_index(drop=True)
        sensitive = pd.Series(sensitive_features).reset_index(drop=True)
        utilities = self._utilities(y_true)

        total_weight = utilities[:, 1].sum()
        overall_rate = float(np.dot(utilities[:, 1], y_pred) / total_weight) if total_weight else 0.0

        group_differences = {}
        for group in sensitive.dropna().unique():
            mask = sensitive == group
            weight = utilities[mask.to_numpy(), 1].sum()
            group_rate = (
                float(np.dot(utilities[mask.to_numpy(), 1], y_pred[mask]) / weight) if weight else 0.0
            )
            group_differences[str(group)] = abs(overall_rate - group_rate)

        values = list(group_differences.values())
        parity_difference = max(values) if agg == "worst_case" and values else float(np.mean(values)) if values else 0.0
        return {
            "parity_difference": float(parity_difference),
            "overall_positive_rate": overall_rate,
            "weighted_positive_diff": group_differences,
        }
