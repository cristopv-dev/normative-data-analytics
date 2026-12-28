"""Integration checks for the clean Taiwan credit baseline."""

from pathlib import Path
from urllib.error import URLError

import pytest
from sklearn.datasets._openml import OpenMLError

from normative_analytics.benchmarks.taiwan_credit import (
    TAIWAN_CREDIT_FEATURES,
    TAIWAN_CREDIT_TARGET,
    build_taiwan_credit_alert_detectors,
    build_taiwan_credit_ruleset,
    load_taiwan_credit,
)
from normative_analytics.engine import evaluate


def _has_openml_cache(data_dir: Path) -> bool:
    if not data_dir.exists():
        return False
    return any(
        path.is_file()
        and path.name != ".gitkeep"
        and ("42477" in str(path) or "openml" in str(path).lower())
        for path in data_dir.rglob("*")
    )


@pytest.mark.integration
def test_taiwan_credit_clean_training_baseline() -> None:
    data_dir = Path("data/raw")
    try:
        train_df, test_df = load_taiwan_credit(data_dir=data_dir)
    except (OpenMLError, URLError, TimeoutError, ConnectionError, OSError) as error:
        if not _has_openml_cache(data_dir):
            pytest.skip(f"OpenML dataset download is unavailable: {error}")
        raise

    assert len(train_df) == 24_000
    assert len(test_df) == 6_000
    assert list(train_df.loc[:, TAIWAN_CREDIT_FEATURES].columns) == list(
        TAIWAN_CREDIT_FEATURES
    )
    assert TAIWAN_CREDIT_TARGET in train_df.columns
    assert TAIWAN_CREDIT_TARGET in test_df.columns
    assert set(train_df[TAIWAN_CREDIT_TARGET].unique()) == {0, 1}
    assert set(test_df[TAIWAN_CREDIT_TARGET].unique()) == {0, 1}
    assert abs(
        train_df[TAIWAN_CREDIT_TARGET].mean()
        - test_df[TAIWAN_CREDIT_TARGET].mean()
    ) < 1e-4

    ruleset = build_taiwan_credit_ruleset()
    detectors = build_taiwan_credit_alert_detectors(train_df)
    result = evaluate(train_df, ruleset, detectors)

    assert result.rejected is False
    assert result.q == 0.0
    assert result.n_quarantined == 0
    assert result.ncs == pytest.approx(0.9890764935790061, abs=1e-12)
    assert result.rule_compliance == pytest.approx(
        {
            "soft_documented_education": 0.9879583333333334,
            "soft_documented_marriage": 0.9980416666666667,
            "soft_utilization_ceiling": 0.9946666666666667,
            "soft_payment_status_consistency": 0.9690582542341336,
            "soft_delinquency_progression": 1.0,
        },
        abs=1e-12,
    )
    assert len(result.alerts) == 11
    assert all(
        alert.detector_name == "nigrini_benford"
        for alert in result.alerts[:6]
    )
    assert all(
        alert.detector_name == "wasserstein_drift"
        for alert in result.alerts[6:10]
    )
    assert result.alerts[10].detector_name == "ecod"
    assert [alert.value for alert in result.alerts[:6]] == pytest.approx(
        [
            0.01871060292875728,
            0.02058794033789553,
            0.01724527017737558,
            0.011435406665061787,
            0.012524780753334831,
            0.012777352620003053,
        ],
        abs=1e-12,
    )
    assert [alert.value for alert in result.alerts[6:10]] == [0.0] * 4
    assert result.alerts[10].value == 0.05
    assert [alert.is_triggered for alert in result.alerts[:6]] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
