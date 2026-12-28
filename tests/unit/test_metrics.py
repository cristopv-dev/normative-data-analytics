"""Unit tests for theoretical compliance and stability metrics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from normative_analytics.engine import evaluate
from normative_analytics.metrics import (
    compute_unweighted_compliance,
    monte_carlo_weight_sensitivity,
    partial_spearman_correlation,
    partial_spearman_multi_control,
    rule_redundancy_matrix,
)
from normative_analytics.types import HardRule, RuleSet, SchemaRule, SoftRule


def test_unweighted_compliance_differs_from_weighted_ncs() -> None:
    df = pd.DataFrame({"first": [True, False], "second": [True, True]})

    def first_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        return (
            pd.Series(True, index=frame.index, dtype=bool),
            frame["first"],
        )

    def second_check(
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        return (
            pd.Series(True, index=frame.index, dtype=bool),
            frame["second"],
        )

    result = evaluate(
        df,
        RuleSet(
            soft_rules=(
                SoftRule("first", "First rule", 3.0, first_check),
                SoftRule("second", "Second rule", 1.0, second_check),
            )
        ),
    )

    assert result.ncs == pytest.approx(0.625)
    assert compute_unweighted_compliance(result) == pytest.approx(0.75)


def test_unweighted_compliance_returns_nan_for_undefined_results() -> None:
    rejected = evaluate(
        pd.DataFrame({"value": [1]}),
        RuleSet(
            schema_rules=(SchemaRule("reject", "Reject batch", lambda frame: False),)
        ),
    )
    empty_rules = evaluate(pd.DataFrame({"value": [1]}), RuleSet())

    assert np.isnan(compute_unweighted_compliance(rejected))
    assert np.isnan(compute_unweighted_compliance(empty_rules))


def test_partial_spearman_removes_shared_control_association() -> None:
    rng = np.random.default_rng(16)
    control = np.arange(1.0, 51.0)
    x = control + rng.normal(0.0, 4.0, size=len(control))
    y = control + rng.normal(0.0, 4.0, size=len(control))

    rho, _ = partial_spearman_correlation(
        x.tolist(),
        y.tolist(),
        control.tolist(),
    )
    raw_rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))

    assert raw_rho > 0.5
    assert abs(rho) < abs(raw_rho)


def test_partial_spearman_uses_n_minus_three_degrees_of_freedom() -> None:
    x = [1, 2, 3, 4, 5, 6]
    y = [1, 3, 2, 6, 4, 5]
    control = [2, 4, 1, 6, 3, 5]

    rho, p_value = partial_spearman_correlation(x, y, control)

    assert np.isfinite(rho)
    assert abs(rho) < 1.0
    statistic = rho * np.sqrt((len(x) - 3) / (1.0 - rho**2))
    assert p_value == pytest.approx(
        2.0 * t.sf(abs(statistic), df=len(x) - 3)
    )


def test_partial_spearman_perfect_residual_correlation_has_zero_p_value() -> None:
    x = [1, 2, 3, 4, 5, 6]
    y = [1, 2, 3, 4, 5, 6]
    control = [2, 4, 1, 6, 3, 5]

    rho, p_value = partial_spearman_correlation(x, y, control)

    assert rho == pytest.approx(1.0)
    assert p_value == 0.0


def test_partial_spearman_filters_nan_and_requires_four_rows() -> None:
    rho, p_value = partial_spearman_correlation(
        [1.0, 2.0, 3.0, np.nan],
        [4.0, 3.0, 2.0, 1.0],
        [1.0, 2.0, 3.0, 4.0],
    )

    assert np.isnan(rho)
    assert np.isnan(p_value)


def test_partial_spearman_validates_input_lengths() -> None:
    with pytest.raises(ValueError):
        partial_spearman_correlation([1, 2], [1], [1, 2])


def _sensitivity_batches() -> list[dict[str, float]]:
    return [
        {"critical": 0.15, "routine": 0.90},
        {"critical": 0.25, "routine": 0.70},
        {"critical": 0.40, "routine": 0.80},
        {"critical": 0.65, "routine": 0.45},
        {"critical": 0.80, "routine": 0.60},
        {"critical": 0.95, "routine": 0.20},
    ]


def test_monte_carlo_sensitivity_is_deterministic_and_returns_metrics() -> None:
    batches = _sensitivity_batches()
    weights = {"critical": 4.0, "routine": 1.0}

    first = monte_carlo_weight_sensitivity(
        batches,
        weights,
        n_draws=100,
        seed=17,
    )
    second = monte_carlo_weight_sensitivity(
        batches,
        weights,
        n_draws=100,
        seed=17,
    )

    assert first == second
    assert set(first) == {"median_rho", "p05_rho", "min_rho", "mean_rho"}
    assert all(-1.0 <= value <= 1.0 for value in first.values())


@pytest.mark.parametrize("delta", [1.0, -0.1, np.nan])
def test_monte_carlo_rejects_invalid_delta(delta: float) -> None:
    with pytest.raises(ValueError):
        monte_carlo_weight_sensitivity(
            _sensitivity_batches(),
            {"critical": 1.0, "routine": 1.0},
            delta=delta,
        )


@pytest.mark.parametrize("weight", [0.0, -1.0, np.nan, np.inf])
def test_monte_carlo_rejects_invalid_weights(weight: float) -> None:
    with pytest.raises(ValueError):
        monte_carlo_weight_sensitivity(
            _sensitivity_batches(),
            {"critical": weight, "routine": 1.0},
        )


def test_monte_carlo_requires_three_finite_batch_scores() -> None:
    with pytest.raises(ValueError):
        monte_carlo_weight_sensitivity(
            [{"rule": 0.1}, {"rule": 0.5}, {}],
            {"rule": 1.0},
        )


def test_monte_carlo_rejects_constant_base_ncs() -> None:
    with pytest.raises(ValueError):
        monte_carlo_weight_sensitivity(
            [{"rule": 0.5}, {"rule": 0.5}, {"rule": 0.5}],
            {"rule": 1.0},
        )


def test_rule_redundancy_matrix_identifies_identical_rules() -> None:
    df = pd.DataFrame({"value": [1, 2, 3, 4]})

    def first_check(frame: pd.DataFrame) -> pd.Series:
        return frame["value"] > 2

    def second_check(frame: pd.DataFrame) -> pd.Series:
        return frame["value"] >= 3

    matrix = rule_redundancy_matrix(
        df,
        RuleSet(
            hard_rules=(
                HardRule("first", "First threshold", first_check),
                HardRule("second", "Equivalent threshold", second_check),
            )
        ),
    )

    assert matrix.loc["first", "second"] == pytest.approx(1.0)


def test_rule_redundancy_matrix_coerces_nullable_boolean_masks_with_na() -> None:
    df = pd.DataFrame({"value": pd.Series([1, pd.NA, 3, 4], dtype="Int64")})

    def first_check(frame: pd.DataFrame) -> pd.Series:
        return frame["value"] > 2

    def second_check(frame: pd.DataFrame) -> pd.Series:
        return frame["value"] >= 3

    matrix = rule_redundancy_matrix(
        df,
        RuleSet(
            hard_rules=(
                HardRule("first", "First threshold", first_check),
                HardRule("second", "Equivalent threshold", second_check),
            )
        ),
    )

    assert matrix.loc["first", "second"] == pytest.approx(1.0)


def test_partial_spearman_multi_control_returns_expected_df() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]
    c1 = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    c2 = [4.0, 3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0]

    rho, p_value, df = partial_spearman_multi_control(x, y, (c1, c2))

    assert df == len(x) - 4
    assert -1.0 <= rho <= 1.0
    assert 0.0 <= p_value <= 1.0
