"""Unit tests for Taiwan credit rules with nullable pandas dtypes."""

from __future__ import annotations

import pandas as pd

from normative_analytics.alerts.statistical import NigriniBenfordDetector
from normative_analytics.benchmarks.taiwan_credit import (
    TAIWAN_CREDIT_FEATURES,
    build_taiwan_credit_alert_detectors,
    build_taiwan_credit_ruleset,
)
from normative_analytics.engine import evaluate


def _make_nullable_frame() -> pd.DataFrame:
    data: dict[str, pd.Series] = {
        "LIMIT_BAL": pd.Series([100000, pd.NA, 50000], dtype="Int64"),
        "SEX": pd.Series([1, 2, 1], dtype="Int64"),
        "EDUCATION": pd.Series([2, 2, 1], dtype="Int64"),
        "MARRIAGE": pd.Series([1, 2, 1], dtype="Int64"),
        "AGE": pd.Series([35, 40, pd.NA], dtype="Int64"),
        "PAY_0": pd.Series([0, 0, 0], dtype="Int64"),
        "PAY_2": pd.Series([0, 0, 0], dtype="Int64"),
        "PAY_3": pd.Series([0, 0, 0], dtype="Int64"),
        "PAY_4": pd.Series([0, 0, 0], dtype="Int64"),
        "PAY_5": pd.Series([0, 0, 0], dtype="Int64"),
        "PAY_6": pd.Series([0, 0, 0], dtype="Int64"),
        "BILL_AMT1": pd.Series([2000.0, 1000.0, 500.0], dtype="Float64"),
        "BILL_AMT2": pd.Series([1500.0, 1000.0, 500.0], dtype="Float64"),
        "BILL_AMT3": pd.Series([1000.0, 1000.0, 500.0], dtype="Float64"),
        "BILL_AMT4": pd.Series([1000.0, 1000.0, 500.0], dtype="Float64"),
        "BILL_AMT5": pd.Series([1000.0, 1000.0, 500.0], dtype="Float64"),
        "BILL_AMT6": pd.Series([1000.0, 1000.0, 500.0], dtype="Float64"),
        "PAY_AMT1": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
        "PAY_AMT2": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
        "PAY_AMT3": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
        "PAY_AMT4": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
        "PAY_AMT5": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
        "PAY_AMT6": pd.Series([500.0, 200.0, 100.0], dtype="Float64"),
    }
    assert tuple(data.keys()) == TAIWAN_CREDIT_FEATURES
    return pd.DataFrame(data)


def test_nullable_int64_float64_quarantines_na_rows() -> None:
    df = _make_nullable_frame()
    result = evaluate(df, build_taiwan_credit_ruleset())

    assert not result.rejected
    assert result.n_total == 3
    assert result.n_quarantined == 2
    assert result.quarantine_mask is not None
    assert result.quarantine_mask.tolist() == [False, True, True]


def test_benford_relative_delta_mad_does_not_trigger_on_baseline() -> None:
    df = pd.DataFrame({"PAY_AMT1": [100.0, 200.0, 300.0, 150.0, 250.0]})
    base_detector = NigriniBenfordDetector(columns=("PAY_AMT1",))
    base_alert = base_detector(df)[0]

    rel_detector = NigriniBenfordDetector(
        columns=("PAY_AMT1",),
        baseline_mad={"PAY_AMT1": base_alert.value},
        delta_threshold=0.005,
    )
    rel_alert = rel_detector(df)[0]

    assert rel_alert.details["delta_mad"] == 0.0
    assert rel_alert.is_triggered is False


def test_build_alert_detectors_use_relative_benford_opt_in() -> None:
    df = _make_nullable_frame().astype(float)
    detectors = build_taiwan_credit_alert_detectors(
        df, use_relative_benford=True
    )
    benford = detectors[0]
    assert isinstance(benford, NigriniBenfordDetector)
    assert benford.baseline_mad is not None
    assert set(benford.baseline_mad.keys()) == {
        f"PAY_AMT{i}" for i in range(1, 7)
    }
