"""Unit tests for the generic normative evaluation engine."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from normative_analytics.engine import evaluate
from normative_analytics.types import (
    HardRule,
    RuleSet,
    SchemaRule,
    SoftRule,
    StatisticalAlert,
)


def test_schema_rejection_stops_all_lower_tiers() -> None:
    hard_invoked = False
    soft_invoked = False
    alert_invoked = False

    def hard_check(df: pd.DataFrame) -> pd.Series:
        nonlocal hard_invoked
        hard_invoked = True
        return pd.Series(True, index=df.index, dtype=bool)

    def soft_check(
        df: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        nonlocal soft_invoked
        soft_invoked = True
        return (
            pd.Series(True, index=df.index, dtype=bool),
            pd.Series(True, index=df.index, dtype=bool),
        )

    def alert_detector(df: pd.DataFrame) -> Sequence[StatisticalAlert]:
        nonlocal alert_invoked
        alert_invoked = True
        return ()

    rule_set = RuleSet(
        schema_rules=(
            SchemaRule("required_columns", "A required column is missing",
                       lambda df: "value" in df.columns),
        ),
        hard_rules=(HardRule("positive", "Value must be positive", hard_check),),
        soft_rules=(SoftRule("quality", "Quality threshold", 1.0, soft_check),),
    )

    result = evaluate(pd.DataFrame({"other": [1]}), rule_set, (alert_detector,))

    assert result.rejected
    assert np.isnan(result.q)
    assert np.isnan(result.ncs)
    assert result.quarantine_mask is None
    assert result.alerts == ()
    assert len(result.violations) == 1
    assert result.violations[0].tier == "schema"
    assert not hard_invoked
    assert not soft_invoked
    assert not alert_invoked


def test_empty_batch_returns_nan_scores() -> None:
    result = evaluate(
        pd.DataFrame({"value": pd.Series(dtype=float)}),
        RuleSet(),
    )

    assert not result.rejected
    assert result.n_total == 0
    assert np.isnan(result.q)
    assert np.isnan(result.ncs)
    assert result.quarantine_mask is not None
    assert result.quarantine_mask.dtype == bool
    assert len(result.quarantine_mask) == 0
    assert result.violations == ()
    assert result.alerts == ()


def test_total_quarantine_returns_nan_ncs_not_zero() -> None:
    df = pd.DataFrame({"value": [1, 2, 3]}, index=[11, 13, 17])

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(False, index=frame.index, dtype=bool)

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        raise AssertionError("Soft rules must not run when U is empty")

    rule_set = RuleSet(
        hard_rules=(HardRule("all_fail", "All records fail", hard_check),),
        soft_rules=(SoftRule("never_used", "Never used", 1.0, soft_check),),
    )

    result = evaluate(df, rule_set)

    assert result.q == 1.0
    assert np.isnan(result.ncs)
    assert result.ncs != 0.0
    assert len(result.violations) == 3


def test_no_applicable_soft_rule_returns_nan_ncs() -> None:
    df = pd.DataFrame({"value": [1, 2]}, index=[5, 9])

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        applicable = pd.Series(False, index=frame.index, dtype=bool)
        compliant = pd.Series(False, index=frame.index, dtype=bool)
        return applicable, compliant

    rule_set = RuleSet(
        soft_rules=(SoftRule("not_applicable", "No applicability", 2.0, soft_check),),
    )

    result = evaluate(df, rule_set)

    assert result.q == 0.0
    assert np.isnan(result.ncs)
    assert result.applicable_soft_rules == ()
    assert result.rule_compliance == {}


def test_exact_q_rule_compliance_and_weighted_ncs() -> None:
    df = pd.DataFrame(
        {"value": [10, 20, 30, 40]},
        index=[101, 205, 309, 412],
    )

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(
            [True, False, True, True],
            index=frame.index,
            dtype=bool,
        )

    def soft_one(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        applicable = pd.Series(
            [True, False, True],
            index=frame.index,
            dtype=bool,
        )
        compliant = pd.Series(
            [True, True, True],
            index=frame.index,
            dtype=bool,
        )
        return applicable, compliant

    def soft_two(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        applicable = pd.Series(
            [True, True, True],
            index=frame.index,
            dtype=bool,
        )
        compliant = pd.Series(
            [False, True, True],
            index=frame.index,
            dtype=bool,
        )
        return applicable, compliant

    rule_set = RuleSet(
        hard_rules=(HardRule("range", "Record outside range", hard_check),),
        soft_rules=(
            SoftRule("partial_applicability", "Partial applicability", 1.0, soft_one),
            SoftRule("majority_compliance", "Majority compliance", 2.0, soft_two),
        ),
    )

    result = evaluate(df, rule_set)

    assert result.q == 0.25
    assert result.n_quarantined == 1
    assert result.rule_compliance == pytest.approx(
        {"partial_applicability": 1.0, "majority_compliance": 2 / 3}
    )
    assert result.applicable_soft_rules == (
        "partial_applicability",
        "majority_compliance",
    )
    assert result.ncs == pytest.approx(7 / 9)


@pytest.mark.parametrize("weight", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_soft_rule_weight_must_be_finite_and_positive(weight: float) -> None:
    with pytest.raises(ValueError):
        SoftRule("bad", "Invalid weight", weight, lambda df: (
            pd.Series(True, index=df.index, dtype=bool),
            pd.Series(True, index=df.index, dtype=bool),
        ))


def test_duplicate_rule_names_across_tiers_are_rejected() -> None:
    def always_true(df: pd.DataFrame) -> bool:
        return True

    def hard_check(df: pd.DataFrame) -> pd.Series:
        return pd.Series(True, index=df.index, dtype=bool)

    def soft_check(
        df: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        return (
            pd.Series(True, index=df.index, dtype=bool),
            pd.Series(True, index=df.index, dtype=bool),
        )

    with pytest.raises(ValueError):
        RuleSet(
            schema_rules=(SchemaRule("duplicate", "Schema", always_true),),
            hard_rules=(HardRule("duplicate", "Hard", hard_check),),
            soft_rules=(SoftRule("different", "Soft", 1.0, soft_check),),
        )


@pytest.mark.parametrize(
    "mask",
    [
        pd.Series([1, 1], dtype="int64"),
        pd.Series([True, None], dtype="object"),
        pd.Series([True, True], index=[20, 30], dtype=bool),
    ],
)
def test_hard_mask_validation(mask: pd.Series) -> None:
    df = pd.DataFrame({"value": [1, 2]}, index=[10, 20])

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return mask

    rule_set = RuleSet(
        hard_rules=(HardRule("bad_mask", "Bad hard mask", hard_check),),
    )

    with pytest.raises(ValueError):
        evaluate(df, rule_set)


@pytest.mark.parametrize(
    "applicable, compliant",
    [
        (
            pd.Series([1, 1], index=[10, 20], dtype="int64"),
            pd.Series([True, True], index=[10, 20], dtype=bool),
        ),
        (
            pd.Series([True, None], index=[10, 20], dtype="object"),
            pd.Series([True, True], index=[10, 20], dtype=bool),
        ),
        (
            pd.Series([True, True], index=[30, 40], dtype=bool),
            pd.Series([True, True], index=[10, 20], dtype=bool),
        ),
        (
            pd.Series([True, True], index=[10, 20], dtype=bool),
            pd.Series([True, None], index=[10, 20], dtype="object"),
        ),
    ],
)
def test_soft_mask_validation(
    applicable: pd.Series,
    compliant: pd.Series,
) -> None:
    df = pd.DataFrame({"value": [1, 2]}, index=[10, 20])

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        return applicable, compliant

    rule_set = RuleSet(
        soft_rules=(SoftRule("bad_mask", "Bad soft mask", 1.0, soft_check),),
    )

    with pytest.raises(ValueError):
        evaluate(df, rule_set)


def test_alert_detector_receives_copy_of_survivors_only() -> None:
    df = pd.DataFrame(
        {"value": [1, 50, 3]},
        index=["a", "b", "c"],
    )

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(
            [True, False, True],
            index=frame.index,
            dtype=bool,
        )

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        return (
            pd.Series(True, index=frame.index, dtype=bool),
            pd.Series(True, index=frame.index, dtype=bool),
        )

    observed: pd.DataFrame | None = None

    def alert_detector(frame: pd.DataFrame) -> Sequence[StatisticalAlert]:
        nonlocal observed
        observed = frame
        frame.loc[:, "value"] = -1
        return (
            StatisticalAlert(
                detector_name="test",
                metric_name="mutation",
                value=1.0,
                is_triggered=True,
                details={},
            ),
        )

    rule_set = RuleSet(
        hard_rules=(HardRule("hard", "Hard rule", hard_check),),
        soft_rules=(SoftRule("soft", "Soft rule", 1.0, soft_check),),
    )

    result = evaluate(df, rule_set, (alert_detector,))

    assert observed is not None
    assert observed is not df
    assert observed.index.tolist() == ["a", "c"]
    assert df["value"].tolist() == [1, 50, 3]
    assert result.q == pytest.approx(1 / 3)
    assert result.ncs == pytest.approx(1.0)
    assert len(result.alerts) == 1


def test_nullable_boolean_mask_from_int64_na_quarantines_row() -> None:
    df = pd.DataFrame(
        {"age": pd.Series([25, pd.NA, 40], index=["r1", "r2", "r3"], dtype="Int64")},
        index=["r1", "r2", "r3"],
    )
    rule_set = RuleSet(
        hard_rules=(
            HardRule("adult_age", "Age >= 18", lambda frame: frame["age"] >= 18),
        ),
    )

    result = evaluate(df, rule_set)

    assert not result.rejected
    assert result.n_quarantined == 1
    assert result.quarantine_mask is not None
    assert result.quarantine_mask.tolist() == [False, True, False]
