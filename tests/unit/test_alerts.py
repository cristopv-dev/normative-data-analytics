"""Unit tests for statistical alerts and conditional fairness audits."""

import numpy as np
import pandas as pd
import pytest

from normative_analytics.alerts.fairness import FairnessAuditor
from normative_analytics.alerts.statistical import (
    ECODOutlierDetector,
    NigriniBenfordDetector,
    WassersteinDriftDetector,
)
from normative_analytics.engine import evaluate
from normative_analytics.types import HardRule, RuleSet, SoftRule


def _benford_like_values() -> list[float]:
    values: list[float] = []
    for digit in range(1, 10):
        count = round(np.log10(1.0 + 1.0 / digit) * 10_000)
        values.extend(
            float(digit * (10 ** (index % 6))) for index in range(count)
        )
    return values


def _ecod_reference() -> pd.DataFrame:
    values = np.linspace(-2.0, 2.0, 200)
    return pd.DataFrame({"x": values, "y": values**2})


def test_nigrini_detects_benford_conformity() -> None:
    df = pd.DataFrame({"amount": _benford_like_values()})

    alert = NigriniBenfordDetector(["amount"])(df)[0]

    assert alert.value < 0.006
    assert alert.is_triggered is False
    assert alert.details["conformity_band"] == "close"
    assert alert.details["n_valid"] == len(df)


def test_nigrini_extracts_leading_one_from_exact_powers_of_ten() -> None:
    df = pd.DataFrame({"amount": [10.0, 100.0, 1000.0]})

    alert = NigriniBenfordDetector(["amount"])(df)[0]

    assert alert.details["first_digit_counts"]["1"] == 3
    assert sum(alert.details["first_digit_counts"].values()) == 3


def test_nigrini_flags_uniform_first_digits() -> None:
    df = pd.DataFrame({"amount": [float(digit * 10**exponent)
                                  for exponent in range(3)
                                  for digit in range(1, 10)]})

    alert = NigriniBenfordDetector(["amount"])(df)[0]

    assert alert.value > 0.015
    assert alert.is_triggered is True
    assert alert.details["conformity_band"] == "nonconformity"


def test_nigrini_returns_nan_when_no_positive_values_exist() -> None:
    df = pd.DataFrame({"amount": [0.0, -1.0, np.nan, np.inf]})

    alert = NigriniBenfordDetector(["amount"])(df)[0]

    assert np.isnan(alert.value)
    assert alert.is_triggered is False
    assert alert.details["conformity_band"] == "undefined"
    assert alert.details["n_valid"] == 0


@pytest.mark.parametrize("threshold", [0.0, -0.01, np.nan, np.inf])
def test_nigrini_requires_finite_positive_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        NigriniBenfordDetector(["amount"], threshold=threshold)


def test_nigrini_rejects_empty_or_missing_columns() -> None:
    with pytest.raises(ValueError):
        NigriniBenfordDetector([])
    with pytest.raises(ValueError):
        NigriniBenfordDetector(["missing"])(pd.DataFrame({"value": [1]}))


def test_wasserstein_is_zero_for_identical_distribution() -> None:
    reference = pd.DataFrame({"value": np.arange(1.0, 102.0)})
    detector = WassersteinDriftDetector(reference, ["value"])

    alert = detector(reference)[0]

    assert alert.value == 0.0
    assert alert.is_triggered is False
    assert alert.details["normalizer"] == "iqr"


def test_wasserstein_detects_shifted_distribution() -> None:
    reference = pd.DataFrame({"value": np.arange(1.0, 102.0)})
    current = pd.DataFrame({"value": np.arange(1001.0, 1102.0)})
    detector = WassersteinDriftDetector(reference, ["value"], threshold=0.25)

    alert = detector(current)[0]

    assert alert.value > 0.25
    assert alert.is_triggered is True


def test_wasserstein_uses_standard_deviation_when_iqr_is_zero() -> None:
    reference = pd.DataFrame({"value": [0.0] * 9 + [10.0]})
    current = pd.DataFrame({"value": [10.0, 10.0]})
    detector = WassersteinDriftDetector(reference, ["value"])

    alert = detector(current)[0]

    assert alert.details["normalizer"] == "std"
    assert np.isfinite(alert.value)
    assert alert.is_triggered


@pytest.mark.parametrize(
    "reference",
    [
        pd.DataFrame({"value": [2.0]}),
        pd.DataFrame({"value": [2.0, 2.0, 2.0]}),
    ],
)
def test_wasserstein_constant_or_singleton_reference_returns_nan(
    reference: pd.DataFrame,
) -> None:
    detector = WassersteinDriftDetector(reference, ["value"])

    alert = detector(pd.DataFrame({"value": [3.0, 4.0]}))[0]

    assert np.isnan(alert.value)
    assert alert.is_triggered is False
    assert alert.details["normalizer"] == "constant_or_empty"


def test_wasserstein_empty_current_sample_returns_nan() -> None:
    detector = WassersteinDriftDetector(
        pd.DataFrame({"value": [1.0, 2.0, 3.0]}),
        ["value"],
    )

    alert = detector(pd.DataFrame({"value": [np.nan, np.inf]}))[0]

    assert np.isnan(alert.value)
    assert alert.is_triggered is False
    assert alert.details["normalizer"] == "constant_or_empty"


def test_ecod_detects_increased_outlier_rate() -> None:
    reference = _ecod_reference()
    detector = ECODOutlierDetector(
        reference,
        ["x", "y"],
        max_outlier_rate_threshold=0.10,
    )
    current = pd.DataFrame(
        {"x": [100.0, 200.0, 300.0], "y": [10_000.0, 40_000.0, 90_000.0]}
    )

    alert = detector(current)[0]

    assert alert.value == 1.0
    assert alert.is_triggered is True
    assert alert.details["n_outliers"] == 3


def test_ecod_returns_nan_when_current_has_no_complete_rows() -> None:
    detector = ECODOutlierDetector(_ecod_reference(), ["x", "y"])
    current = pd.DataFrame({"x": [np.nan, 1.0], "y": [2.0, np.nan]})

    alert = detector(current)[0]

    assert np.isnan(alert.value)
    assert alert.is_triggered is False
    assert alert.details["n_samples"] == 0


def test_ecod_rejects_empty_clean_reference() -> None:
    with pytest.raises(ValueError):
        ECODOutlierDetector(
            pd.DataFrame({"x": [np.nan], "y": [np.nan]}),
            ["x", "y"],
        )


def test_statistical_detectors_run_only_on_survivors_and_do_not_change_scores() -> None:
    reference = _ecod_reference().assign(value=np.linspace(1.0, 4.0, 200))
    nigrini = NigriniBenfordDetector(["amount"])
    wasserstein = WassersteinDriftDetector(reference, ["value"])
    ecod = ECODOutlierDetector(reference, ["x", "y"])
    df = pd.DataFrame(
        {
            "amount": [10.0, 999.0, 100.0, 1000.0],
            "value": [1.0, 10_000.0, 2.0, 3.0],
            "x": [0.0, 100.0, 0.1, 0.2],
            "y": [0.0, 10_000.0, 0.01, 0.04],
        },
        index=["keep-a", "quarantine", "keep-b", "keep-c"],
    )

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(
            [True, False, True, True],
            index=frame.index,
            dtype=bool,
        )

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        applicable = pd.Series(True, index=frame.index, dtype=bool)
        compliant = frame["value"] < 10.0
        return applicable, compliant

    result = evaluate(
        df,
        RuleSet(
            hard_rules=(HardRule("keep_valid", "Keep valid rows", hard_check),),
            soft_rules=(SoftRule("value_limit", "Value limit", 1.0, soft_check),),
        ),
        alert_detectors=(nigrini, wasserstein, ecod),
    )

    assert result.q == 0.25
    assert result.ncs == pytest.approx(1.0)
    assert len(result.alerts) == 3
    nigrini_alert, wasserstein_alert, ecod_alert = result.alerts
    assert nigrini_alert.details["n_valid"] == 3
    assert wasserstein_alert.details["n_current"] == 3
    assert ecod_alert.details["n_samples"] == 3


def test_demographic_parity_exactly_equal_rates() -> None:
    y_pred = pd.Series([0, 1, 0, 1])
    groups = pd.Series(["a", "a", "b", "b"])

    alert = FairnessAuditor.audit_demographic_parity(y_pred, groups)

    assert alert.value == 0.0
    assert alert.is_triggered is False


def test_demographic_parity_detects_group_disparity() -> None:
    y_pred = pd.Series([1, 1, 0, 0])
    groups = pd.Series(["a", "a", "b", "b"])

    alert = FairnessAuditor.audit_demographic_parity(
        y_pred,
        groups,
        threshold=0.10,
    )

    assert alert.value == 1.0
    assert alert.is_triggered is True


def test_equalized_odds_reports_maximum_tpr_fpr_gap() -> None:
    y_true = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = pd.Series([1, 0, 1, 0, 1, 1, 0, 0])
    groups = pd.Series(["a"] * 4 + ["b"] * 4)

    alert = FairnessAuditor.audit_equalized_odds(y_true, y_pred, groups)

    assert alert.value == pytest.approx(0.5)
    assert alert.is_triggered is True
    assert alert.details["delta_tpr"] == pytest.approx(0.5)
    assert alert.details["delta_fpr"] == pytest.approx(0.5)


@pytest.mark.parametrize("reverse", [False, True])
def test_equalized_odds_missing_group_positives_returns_nan_deterministically(
    reverse: bool,
) -> None:
    y_true = pd.Series([0, 0, 1, 0])
    y_pred = pd.Series([0, 1, 1, 0])
    groups = pd.Series(["a", "a", "b", "b"])
    if reverse:
        y_true = y_true.iloc[::-1].reset_index(drop=True)
        y_pred = y_pred.iloc[::-1].reset_index(drop=True)
        groups = groups.iloc[::-1].reset_index(drop=True)

    alert = FairnessAuditor.audit_equalized_odds(y_true, y_pred, groups)

    assert np.isnan(alert.value)
    assert alert.is_triggered is False
    assert np.isnan(alert.details["delta_tpr"])


def test_fairness_auditor_rejects_misaligned_or_nonbinary_inputs() -> None:
    with pytest.raises(ValueError):
        FairnessAuditor.audit_demographic_parity(
            pd.Series([0, 1], index=[0, 1]),
            pd.Series(["a", "b"], index=[1, 2]),
        )
    with pytest.raises(ValueError):
        FairnessAuditor.audit_demographic_parity(
            pd.Series([0, 2]),
            pd.Series(["a", "b"]),
        )


def test_ecod_handles_infinite_values_without_raising() -> None:
    reference = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [2.0, 4.0, 5.0, 4.0, 5.0, 7.0],
        }
    )
    detector = ECODOutlierDetector(
        reference_df=reference,
        feature_columns=("x", "y"),
    )
    current = pd.DataFrame(
        {
            "x": [1.5, np.inf, 3.5],
            "y": [2.5, 4.0, -np.inf],
        }
    )

    alerts = detector(current)

    assert len(alerts) == 1
    assert alerts[0].details["n_samples"] == 1
    assert alerts[0].details["n_non_finite_dropped"] == 2
    assert np.isfinite(alerts[0].value)
