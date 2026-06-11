"""Fairlearn-compatible socio-economic parity constraint."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.reductions import UtilityParity
from fairlearn.reductions._moments.moment import _ALL
from fairlearn.reductions._moments.utility_parity import _merge_event_and_control_columns
from fairlearn.utils._input_validation import _validate_and_reformat_input


class SEParity(UtilityParity):
    r"""Socio-economic parity moment for reduction-based fair classification.

    The constraint follows the Fairlearn ``UtilityParity`` interface and can be
    passed to ``fairlearn.reductions.ExponentiatedGradient``.

    The positive-class utility is increased for low-privilege examples according
    to an effort feature. This encourages the learner to account for effort among
    socio-economically underprivileged samples.

    Parameters
    ----------
    tau:
        Quantile threshold for the privilege feature. Samples below this quantile
        are treated as low-privilege. Defaults to ``0.5``.
    lambda_e:
        Quantile threshold for the effort feature. If omitted, the mean effort is
        used as the baseline.
    f_privilege:
        Name of the privilege feature in ``X``.
    f_effort:
        Name of the effort feature in ``X``.
    f_a:
        Optional feature name used to compute group-specific effort baselines.
    """

    short_name = "SocioEconomicParity"

    def __init__(
        self,
        tau: float | None = None,
        lambda_e: float | None = None,
        *,
        f_privilege: str | None = None,
        f_effort: str | None = None,
        f_a: str | None = None,
    ) -> None:
        super().__init__()
        self.tau = 0.5 if tau is None else tau
        self.lambda_e = lambda_e
        self.f_privilege = f_privilege
        self.f_effort = f_effort
        self.f_a = f_a

    def load_data(self, X, y, *, sensitive_features, control_features=None):  # noqa: D401
        """Load data into the Fairlearn moment."""
        X_df = pd.DataFrame(X).reset_index(drop=True)
        y_series = pd.Series(y).reset_index(drop=True)

        _, y_train, sf_train, cf_train = _validate_and_reformat_input(
            X_df,
            y_series,
            enforce_binary_labels=True,
            sensitive_features=sensitive_features,
            control_features=control_features,
        )

        utilities = np.vstack(
            [
                np.zeros(y_train.shape, dtype=np.float64),
                np.ones(y_train.shape, dtype=np.float64),
            ]
        ).T

        if self.f_privilege is not None and self.f_effort is not None:
            self._apply_socioeconomic_utilities(X_df, utilities)

        base_event = pd.Series(data=_ALL, index=y_train.index)
        event = _merge_event_and_control_columns(base_event, cf_train)
        super().load_data(X_df, y_train, event=event, utilities=utilities, sensitive_features=sf_train)

    def _apply_socioeconomic_utilities(self, X: pd.DataFrame, utilities: np.ndarray) -> None:
        if self.f_privilege not in X.columns:
            raise ValueError(f"Privilege feature '{self.f_privilege}' not found in X.")
        if self.f_effort not in X.columns:
            raise ValueError(f"Effort feature '{self.f_effort}' not found in X.")

        low_privilege = X[self.f_privilege] < X[self.f_privilege].quantile(self.tau)

        if self.f_a is not None:
            if self.f_a not in X.columns:
                raise ValueError(f"Grouping feature '{self.f_a}' not found in X.")
            for group_value in X[self.f_a].dropna().unique():
                group_mask = X[self.f_a] == group_value
                self._update_utility_for_mask(X, utilities, low_privilege & group_mask, group_mask)
        else:
            self._update_utility_for_mask(X, utilities, low_privilege, pd.Series(True, index=X.index))

    def _update_utility_for_mask(
        self,
        X: pd.DataFrame,
        utilities: np.ndarray,
        update_mask: pd.Series,
        baseline_mask: pd.Series,
    ) -> None:
        effort = X.loc[baseline_mask, self.f_effort].astype(float)
        effort = effort.replace(0, np.nan)
        if effort.dropna().empty:
            return

        baseline = effort.quantile(self.lambda_e) if self.lambda_e is not None else effort.mean()
        values = 1 + (effort - baseline) / effort
        values = values.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=1.0)
        selected = values.index.intersection(X.index[update_mask])
        utilities[selected.to_numpy(), 1] = values.loc[selected].to_numpy(dtype=float)
