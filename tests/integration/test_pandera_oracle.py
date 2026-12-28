"""Integration tests using Pandera as a deterministic-rule verification oracle."""

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from normative_analytics.engine import evaluate
from normative_analytics.types import HardRule, RuleSet, SchemaRule, SoftRule


@pytest.mark.integration
def test_pandera_collects_schema_failures_and_engine_rejects_batch() -> None:
    df = pd.DataFrame({"value": [-1, 0, 2]}, index=[101, 205, 309])
    schema = pa.DataFrameSchema(
        {
            "value": pa.Column(
                int,
                checks=pa.Check(
                    lambda series: series > 0,
                    name="positive_value",
                ),
                nullable=False,
            )
        }
    )
    with pytest.raises(pa.errors.SchemaErrors) as error:
        schema.validate(df, lazy=True)

    failed_indices = set(
        error.value.failure_cases.loc[
            error.value.failure_cases["check"] == "positive_value",
            "index",
        ].tolist()
    )
    result = evaluate(
        df,
        RuleSet(
            schema_rules=(
                SchemaRule(
                    "positive_value",
                    "Every value must be positive",
                    lambda frame: bool((frame["value"] > 0).all()),
                ),
            )
        ),
    )

    assert failed_indices == {101, 205}
    assert result.rejected is True
    assert np.isnan(result.q)
    assert np.isnan(result.ncs)
    assert result.quarantine_mask is None
    assert [
        (violation.tier, violation.rule_name) for violation in result.violations
    ] == [("schema", "positive_value")]


@pytest.mark.integration
def test_pandera_oracle_matches_hard_quarantine_and_soft_compliance() -> None:
    df = pd.DataFrame(
        {
            "hard_value": [1, -1, 2, 3],
            "cohort": ["premium", "premium", "standard", "premium"],
            "quality": [4, 2, 100, 8],
        },
        index=[101, 205, 309, 412],
    )
    schema = pa.DataFrameSchema(
        {
            "hard_value": pa.Column(int, nullable=False),
            "cohort": pa.Column(str, nullable=False),
            "quality": pa.Column(int, nullable=False),
        },
        checks=[
            pa.Check(
                lambda frame: frame["hard_value"] >= 0,
                name="hard_nonnegative",
            ),
            pa.Check(
                lambda frame: frame["cohort"].ne("premium")
                | frame["quality"].le(5),
                name="premium_quality",
            ),
        ],
    )
    with pytest.raises(pa.errors.SchemaErrors) as error:
        schema.validate(df, lazy=True)

    failures = error.value.failure_cases
    hard_failure_indices = set(
        failures.loc[
            failures["check"] == "hard_nonnegative",
            "index",
        ].tolist()
    )
    soft_failure_indices = set(
        failures.loc[
            failures["check"] == "premium_quality",
            "index",
        ].tolist()
    )

    def hard_check(frame: pd.DataFrame) -> pd.Series:
        return frame["hard_value"] >= 0

    def soft_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        applicable = frame["cohort"] == "premium"
        compliant = frame["quality"] <= 5
        return applicable, compliant

    result = evaluate(
        df,
        RuleSet(
            hard_rules=(
                HardRule(
                    "hard_nonnegative",
                    "Hard values must be non-negative",
                    hard_check,
                ),
            ),
            soft_rules=(
                SoftRule(
                    "premium_quality",
                    "Premium quality must not exceed five",
                    1.0,
                    soft_check,
                ),
            ),
        ),
    )

    assert hard_failure_indices == {205}
    assert soft_failure_indices == {412}
    assert {
        violation.row_index
        for violation in result.violations
        if violation.tier == "hard"
    } == hard_failure_indices
    assert result.quarantine_mask is not None
    assert result.quarantine_mask.to_dict() == {
        101: False,
        205: True,
        309: False,
        412: False,
    }
    assert result.q == 0.25
    surviving_applicable_indices = set(
        df.index[
            ~result.quarantine_mask & (df["cohort"] == "premium")
        ].tolist()
    )
    soft_failures_among_survivors = (
        soft_failure_indices & surviving_applicable_indices
    )
    expected_compliance = 1.0 - (
        len(soft_failures_among_survivors) / len(surviving_applicable_indices)
    )
    assert result.rule_compliance["premium_quality"] == expected_compliance
