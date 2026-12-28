"""Conditional fairness audits for binary model predictions."""

import math

import numpy as np
import pandas as pd

from normative_analytics.types import StatisticalAlert


def _validate_aligned_binary_series(
    series: tuple[pd.Series, ...],
    names: tuple[str, ...],
) -> None:
    expected_index = series[0].index
    for values, name in zip(series, names, strict=True):
        if not values.index.equals(expected_index):
            raise ValueError(f"{name} must be aligned with the other input series")
        if bool(values.isna().any()):
            raise ValueError(f"{name} must not contain null values")
    for values, name in zip(series[:-1], names[:-1], strict=True):
        if not bool(values.isin([0, 1]).all()):
            raise ValueError(f"{name} must contain only binary labels 0 and 1")


def _validate_threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")


class FairnessAuditor:
    """Compute conditional fairness disparities without combining criteria."""

    @staticmethod
    def audit_demographic_parity(
        y_pred: pd.Series,
        protected_attr: pd.Series,
        threshold: float = 0.10,
    ) -> StatisticalAlert:
        """Measure the range of positive prediction rates across protected groups."""
        _validate_threshold(threshold)
        _validate_aligned_binary_series(
            (y_pred, protected_attr),
            ("y_pred", "protected_attr"),
        )
        rates = y_pred.groupby(protected_attr, observed=True).mean()
        if len(rates) < 2:
            disparity = float(np.nan)
            is_triggered = False
        else:
            disparity = float(rates.max() - rates.min())
            is_triggered = bool(disparity > threshold)
        return StatisticalAlert(
            detector_name="fairness",
            metric_name="demographic_parity_difference",
            value=disparity,
            is_triggered=is_triggered,
            details={"positive_prediction_rates": rates.to_dict()},
        )

    @staticmethod
    def audit_equalized_odds(
        y_true: pd.Series,
        y_pred: pd.Series,
        protected_attr: pd.Series,
        threshold: float = 0.10,
    ) -> StatisticalAlert:
        """Audit post-hoc TPR/FPR disparities across groups.

        Demographic parity and equalized odds are audited independently. When
        base rates differ across groups, Barocas, Hardt, and Narayanan describe
        an impossibility result that can preclude satisfying both criteria
        simultaneously.
        """
        _validate_threshold(threshold)
        _validate_aligned_binary_series(
            (y_true, y_pred, protected_attr),
            ("y_true", "y_pred", "protected_attr"),
        )
        groups = protected_attr.unique()
        true_positive_rates: list[float] = []
        false_positive_rates: list[float] = []

        for group in groups:
            group_mask = protected_attr == group
            group_true = y_true.loc[group_mask]
            group_pred = y_pred.loc[group_mask]
            positives = group_true == 1
            negatives = group_true == 0
            positive_count = int(positives.sum())
            negative_count = int(negatives.sum())
            true_positive_rates.append(
                float((group_pred[positives] == 1).mean())
                if positive_count > 0
                else float(np.nan)
            )
            false_positive_rates.append(
                float((group_pred[negatives] == 1).mean())
                if negative_count > 0
                else float(np.nan)
            )

        delta_tpr = _finite_range(true_positive_rates)
        delta_fpr = _finite_range(false_positive_rates)
        if not math.isfinite(delta_tpr) or not math.isfinite(delta_fpr):
            disparity = float(np.nan)
            is_triggered = False
        else:
            disparity = max(delta_tpr, delta_fpr)
            is_triggered = bool(disparity > threshold)

        return StatisticalAlert(
            detector_name="fairness",
            metric_name="equalized_odds_difference",
            value=disparity,
            is_triggered=is_triggered,
            details={
                "delta_tpr": delta_tpr,
                "delta_fpr": delta_fpr,
                "true_positive_rates": tuple(true_positive_rates),
                "false_positive_rates": tuple(false_positive_rates),
            },
        )


def _finite_range(values: list[float]) -> float:
    """Return max-minus-min only when all group rates are defined."""
    if not values or not all(math.isfinite(value) for value in values):
        return float(np.nan)
    return float(max(values) - min(values))
