"""Statistical diagnostic detectors for the decoupled alert channel."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from scipy.stats import wasserstein_distance

from normative_analytics.types import StatisticalAlert


def _validate_columns(columns: Sequence[str], frame: pd.DataFrame) -> tuple[str, ...]:
    """Validate and freeze a non-empty set of requested column names."""
    normalized = tuple(columns)
    if not normalized or any(not column for column in normalized):
        raise ValueError("At least one non-empty column name is required")
    missing = [column for column in normalized if column not in frame.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    return normalized


def _numeric_values(series: pd.Series, column: str) -> np.ndarray:
    """Convert a column to finite numeric values, excluding non-finite entries."""
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Column '{column}' must contain numeric values") from error
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    return values[np.isfinite(values)]


def _validate_threshold(threshold: float, name: str) -> None:
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")


def compute_benford_mad(
    series: pd.Series, column: str
) -> tuple[float, int, dict[str, int]]:
    """Compute first-significant-digit Nigrini MAD for positive finite values."""
    values = _numeric_values(series, column)
    positive_values = values[values > 0]
    n_valid = int(positive_values.size)
    if n_valid == 0:
        return (
            float(np.nan),
            0,
            {str(digit): 0 for digit in range(1, 10)},
        )
    expected = np.log10(1.0 + 1.0 / np.arange(1, 10))
    counts = np.zeros(9, dtype=np.int64)
    for value in positive_values:
        scientific = np.format_float_scientific(
            value,
            unique=True,
            trim="-",
        )
        leading_digit = int(scientific[0])
        counts[leading_digit - 1] += 1
    observed = counts / n_valid
    mad = float(np.mean(np.abs(observed - expected)))
    first_digit_counts = {
        str(digit): int(counts[digit - 1]) for digit in range(1, 10)
    }
    return mad, n_valid, first_digit_counts


@dataclass(frozen=True, slots=True)
class NigriniBenfordDetector:
    """Measure first-significant-digit conformity using Nigrini MAD.

    When ``baseline_mad`` is supplied, alerts also track relative drift
    ``delta_mad = abs(mad - baseline_mad[column])`` and trigger when
    ``delta_mad > delta_threshold`` instead of relying solely on fixed
    absolute conformity bands. Note that ``delta_threshold = 0.005`` is a
    heuristic relative calibration choice against the clean baseline.
    """

    columns: Sequence[str]
    threshold: float = 0.015
    baseline_mad: dict[str, float] | None = None
    delta_threshold: float = 0.005

    def __post_init__(self) -> None:
        if not self.columns or any(not column for column in self.columns):
            raise ValueError("At least one non-empty column name is required")
        _validate_threshold(self.threshold, "threshold")
        _validate_threshold(self.delta_threshold, "delta_threshold")
        object.__setattr__(self, "columns", tuple(self.columns))

    def __call__(self, df: pd.DataFrame) -> list[StatisticalAlert]:
        """Return one first-digit MAD alert for each configured column."""
        columns = _validate_columns(self.columns, df)
        alerts: list[StatisticalAlert] = []

        for column in columns:
            mad, n_valid, first_digit_counts = compute_benford_mad(df[column], column)
            delta_mad: float | None = None

            if n_valid == 0:
                conformity_band = "undefined"
                is_triggered = False
            else:
                if mad < 0.006:
                    conformity_band = "close"
                elif mad < 0.012:
                    conformity_band = "acceptable"
                elif mad <= 0.015:
                    conformity_band = "marginally_acceptable"
                else:
                    conformity_band = "nonconformity"

                if (
                    self.baseline_mad is not None
                    and column in self.baseline_mad
                    and math.isfinite(self.baseline_mad[column])
                ):
                    delta_mad = float(abs(mad - self.baseline_mad[column]))
                    is_triggered = bool(delta_mad > self.delta_threshold)
                else:
                    is_triggered = bool(mad > self.threshold)

            details: dict[str, object] = {
                "column": column,
                "conformity_band": conformity_band,
                "n_valid": n_valid,
                "first_digit_counts": first_digit_counts,
            }
            if delta_mad is not None:
                details["delta_mad"] = delta_mad
            if self.baseline_mad is not None and column in self.baseline_mad:
                details["baseline_mad"] = float(self.baseline_mad[column])

            alerts.append(
                StatisticalAlert(
                    detector_name="nigrini_benford",
                    metric_name=f"{column}_first_digit_mad",
                    value=mad,
                    is_triggered=is_triggered,
                    details=details,
                )
            )
        return alerts


@dataclass(frozen=True, slots=True)
class _WassersteinReference:
    values: np.ndarray
    iqr: float
    standard_deviation: float


class WassersteinDriftDetector:
    """Measure normalized one-dimensional Wasserstein distribution drift."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        columns: Sequence[str],
        threshold: float = 0.25,
    ) -> None:
        _validate_threshold(threshold, "threshold")
        self.columns = _validate_columns(columns, reference_df)
        self.threshold = threshold
        self._references: dict[str, _WassersteinReference] = {}

        for column in self.columns:
            values = _numeric_values(reference_df[column], column)
            if values.size == 0:
                raise ValueError(
                    f"Reference column '{column}' has no finite numeric values"
                )
            iqr = float(np.percentile(values, 75) - np.percentile(values, 25))
            standard_deviation = (
                float(np.std(values, ddof=1)) if values.size >= 2 else float(np.nan)
            )
            self._references[column] = _WassersteinReference(
                values=values.copy(),
                iqr=iqr,
                standard_deviation=standard_deviation,
            )

    def __call__(self, df: pd.DataFrame) -> list[StatisticalAlert]:
        """Return normalized Wasserstein distance alerts for configured columns."""
        columns = _validate_columns(self.columns, df)
        alerts: list[StatisticalAlert] = []

        for column in columns:
            reference = self._references[column]
            current = _numeric_values(df[column], column)
            normalizer_name = "iqr"
            normalizer = reference.iqr
            if normalizer == 0.0:
                normalizer_name = "std"
                normalizer = reference.standard_deviation

            if (
                current.size == 0
                or not math.isfinite(normalizer)
                or normalizer == 0.0
            ):
                value = float(np.nan)
                is_triggered = False
                normalizer_name = "constant_or_empty"
            else:
                distance = wasserstein_distance(reference.values, current)
                value = float(distance / normalizer)
                is_triggered = bool(value > self.threshold)

            alerts.append(
                StatisticalAlert(
                    detector_name="wasserstein_drift",
                    metric_name=f"{column}_normalized_wasserstein",
                    value=value,
                    is_triggered=is_triggered,
                    details={
                        "column": column,
                        "normalizer": normalizer_name,
                        "n_reference": int(reference.values.size),
                        "n_current": int(current.size),
                    },
                )
            )
        return alerts


class ECODOutlierDetector:
    """Use ECOD to flag multivariate outliers relative to a clean reference."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        feature_columns: Sequence[str],
        contamination: float = 0.05,
        max_outlier_rate_threshold: float = 0.10,
    ) -> None:
        if not math.isfinite(max_outlier_rate_threshold) or not (
            0.0 <= max_outlier_rate_threshold <= 1.0
        ):
            raise ValueError("max_outlier_rate_threshold must be in [0, 1]")
        if not math.isfinite(contamination) or not 0.0 < contamination <= 0.5:
            raise ValueError("contamination must be in (0, 0.5]")
        self.feature_columns = _validate_columns(feature_columns, reference_df)
        self.max_outlier_rate_threshold = max_outlier_rate_threshold
        reference = reference_df.loc[:, self.feature_columns].dropna()
        if reference.empty:
            raise ValueError(
                "ECOD reference data must contain at least one complete row"
            )
        try:
            reference_values = reference.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("ECOD features must contain numeric values") from error
        if not bool(np.isfinite(reference_values).all()):
            raise ValueError("ECOD reference features must contain only finite values")

        self._model = ECOD(contamination=contamination)
        self._model.fit(reference_values)

    def __call__(self, df: pd.DataFrame) -> list[StatisticalAlert]:
        """Return the outlier rate among rows complete across all ECOD features."""
        _validate_columns(self.feature_columns, df)
        features = df.loc[:, self.feature_columns]
        current = features.replace([np.inf, -np.inf], np.nan).dropna()
        n_non_finite_dropped = int(len(features) - len(current))
        if current.empty:
            return [
                StatisticalAlert(
                    detector_name="ecod",
                    metric_name="outlier_rate",
                    value=float(np.nan),
                    is_triggered=False,
                    details={
                        "n_samples": 0,
                        "n_outliers": 0,
                        "n_non_finite_dropped": n_non_finite_dropped,
                    },
                )
            ]

        try:
            current_values = current.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("ECOD features must contain numeric values") from error
        if not bool(np.isfinite(current_values).all()):
            raise ValueError("ECOD features must contain only finite values")

        predictions = self._model.predict(current_values)
        n_outliers = int(np.count_nonzero(predictions == 1))
        outlier_rate = n_outliers / len(current)
        return [
            StatisticalAlert(
                detector_name="ecod",
                metric_name="outlier_rate",
                value=float(outlier_rate),
                is_triggered=bool(
                    outlier_rate > self.max_outlier_rate_threshold
                ),
                details={
                    "n_samples": len(current),
                    "n_outliers": n_outliers,
                    "n_non_finite_dropped": n_non_finite_dropped,
                },
            )
        ]
