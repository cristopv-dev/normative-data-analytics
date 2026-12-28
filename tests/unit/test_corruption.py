"""Unit tests for controlled Taiwan credit corruption."""

import numpy as np
import pandas as pd
import pytest

from normative_analytics.benchmarks.corruption import (
    CorruptionConfig,
    inject_corruption,
)
from normative_analytics.benchmarks.taiwan_credit import (
    TAIWAN_CREDIT_FEATURES,
    build_taiwan_credit_ruleset,
)
from normative_analytics.engine import evaluate


def _clean_frame(n_rows: int = 12) -> pd.DataFrame:
    data: dict[str, list[int | float]] = {
        "LIMIT_BAL": [50_000.0 + index * 1_000 for index in range(n_rows)],
        "SEX": [1 + index % 2 for index in range(n_rows)],
        "EDUCATION": [1 + index % 4 for index in range(n_rows)],
        "MARRIAGE": [1 + index % 3 for index in range(n_rows)],
        "AGE": [30 + index for index in range(n_rows)],
        "PAY_0": [0] * n_rows,
        "PAY_2": [0] * n_rows,
        "PAY_3": [0] * n_rows,
        "PAY_4": [0] * n_rows,
        "PAY_5": [0] * n_rows,
        "PAY_6": [0] * n_rows,
        "BILL_AMT1": [2_000.0] * n_rows,
        "BILL_AMT2": [1_000.0 + index * 100 for index in range(n_rows)],
        "BILL_AMT3": [1_500.0] * n_rows,
        "BILL_AMT4": [1_200.0 + index for index in range(n_rows)],
        "BILL_AMT5": [900.0 + index for index in range(n_rows)],
        "BILL_AMT6": [700.0 + index for index in range(n_rows)],
        "PAY_AMT1": [100.0] * n_rows,
        "PAY_AMT2": [50.0] * n_rows,
        "PAY_AMT3": [50.0] * n_rows,
        "PAY_AMT4": [25.0] * n_rows,
        "PAY_AMT5": [25.0] * n_rows,
        "PAY_AMT6": [10.0] * n_rows,
        "DEFAULT": [index % 2 for index in range(n_rows)],
    }
    frame = pd.DataFrame(data)
    assert set(TAIWAN_CREDIT_FEATURES).issubset(frame.columns)
    return frame


@pytest.mark.parametrize(
    "rate",
    [-0.01, 1.01, np.nan, np.inf, -np.inf],
)
def test_corruption_config_rejects_rates_outside_unit_interval(
    rate: float,
) -> None:
    with pytest.raises(ValueError):
        CorruptionConfig(hard_rate=rate)


def test_injection_is_deterministic_non_mutating_and_preserves_target() -> None:
    frame = _clean_frame()
    original = frame.copy(deep=True)
    config = CorruptionConfig(
        hard_rate=0.25,
        soft_high_rate=0.25,
        soft_low_rate=0.25,
        unmodeled_blindspot_rate=0.25,
    )

    first = inject_corruption(frame, config, seed=51)
    second = inject_corruption(frame, config, seed=51)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_series_equal(first["DEFAULT"], original["DEFAULT"])


def test_high_severity_corruption_is_relative_to_each_record() -> None:
    frame = _clean_frame()
    corrupted = inject_corruption(
        frame,
        CorruptionConfig(soft_high_rate=1.0),
        seed=7,
    )

    w4_rows = (corrupted["PAY_0"] == 2) & (
        corrupted["PAY_AMT1"] >= corrupted["BILL_AMT2"]
    )
    w5_rows = (
        (corrupted["PAY_2"] >= 1)
        & (corrupted["PAY_0"] == corrupted["PAY_2"] + 2)
    )
    assert int(w4_rows.sum()) == len(frame) // 2
    assert int(w5_rows.sum()) == len(frame) - len(frame) // 2
    assert (
        corrupted.loc[w4_rows, "PAY_AMT1"]
        == frame.loc[w4_rows, "BILL_AMT2"]
    ).all()
    assert (
        corrupted.loc[w5_rows, "PAY_AMT1"]
        == frame.loc[w5_rows, "PAY_AMT1"]
    ).all()


def test_unmodeled_blindspot_does_not_trigger_registered_rules() -> None:
    frame = _clean_frame()
    corrupted = inject_corruption(
        frame,
        CorruptionConfig(unmodeled_blindspot_rate=1.0),
        seed=23,
    )
    rule_set = build_taiwan_credit_ruleset()

    baseline = evaluate(frame, rule_set)
    result = evaluate(corrupted, rule_set)

    assert result.q == 0.0
    assert result.violations == ()
    assert result.rule_compliance == baseline.rule_compliance
    assert not corrupted[
        ["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    ].equals(frame[["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]])
    pd.testing.assert_series_equal(corrupted["DEFAULT"], frame["DEFAULT"])
