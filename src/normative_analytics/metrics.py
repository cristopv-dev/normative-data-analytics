"""Evaluation metrics for normative compliance and rule-set stability."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t

from normative_analytics.types import AuditResult, RuleSet


def compute_unweighted_compliance(result: AuditResult) -> float:
    """Compute mean per-rule compliance over the applicable soft rules."""
    if result.rejected or np.isnan(result.ncs) or not result.rule_compliance:
        return float(np.nan)
    return float(np.mean(tuple(result.rule_compliance.values())))


def partial_spearman_correlation(
    x: Sequence[float],
    y: Sequence[float],
    control: Sequence[float],
) -> tuple[float, float]:
    """Compute partial Spearman correlation and its t-distribution p-value."""
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    control_values = np.asarray(control, dtype=np.float64)
    if not (len(x_values) == len(y_values) == len(control_values)):
        raise ValueError("x, y, and control must have equal lengths")

    valid = ~(
        np.isnan(x_values) | np.isnan(y_values) | np.isnan(control_values)
    )
    x_values = x_values[valid]
    y_values = y_values[valid]
    control_values = control_values[valid]
    n_observations = len(x_values)
    if n_observations < 4:
        return float(np.nan), float(np.nan)

    x_ranks = rankdata(x_values)
    y_ranks = rankdata(y_values)
    control_ranks = rankdata(control_values)
    design = np.column_stack((np.ones(n_observations), control_ranks))
    x_coefficients, *_ = np.linalg.lstsq(design, x_ranks, rcond=None)
    y_coefficients, *_ = np.linalg.lstsq(design, y_ranks, rcond=None)
    x_residuals = x_ranks - design @ x_coefficients
    y_residuals = y_ranks - design @ y_coefficients

    if np.ptp(x_residuals) == 0.0 or np.ptp(y_residuals) == 0.0:
        return float(np.nan), float(np.nan)

    rho = float(np.corrcoef(x_residuals, y_residuals)[0, 1])
    degrees_of_freedom = n_observations - 3
    if abs(rho) >= 1.0:
        p_value = 0.0
    else:
        statistic = rho * math.sqrt(
            degrees_of_freedom / (1.0 - rho**2)
        )
        p_value = float(2.0 * t.sf(abs(statistic), df=degrees_of_freedom))
    return rho, float(p_value)


def _weighted_score(
    compliances: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """Compute one weighted NCS over rules present in the compliance mapping."""
    unknown_rules = set(compliances).difference(weights)
    if unknown_rules:
        raise ValueError(
            f"No base weight is defined for rules: {sorted(unknown_rules)}"
        )
    applicable_rules = tuple(compliances)
    if not applicable_rules:
        return float(np.nan)

    values = np.asarray(
        [compliances[rule_name] for rule_name in applicable_rules],
        dtype=np.float64,
    )
    if not bool(np.isfinite(values).all()) or bool(
        ((values < 0.0) | (values > 1.0)).any()
    ):
        raise ValueError("Rule compliances must be finite values in [0, 1]")
    applicable_weights = np.asarray(
        [weights[rule_name] for rule_name in applicable_rules],
        dtype=np.float64,
    )
    return float(np.average(values, weights=applicable_weights))


def monte_carlo_weight_sensitivity(
    batch_rule_compliances: Sequence[Mapping[str, float]],
    base_weights: Mapping[str, float],
    delta: float = 0.25,
    n_draws: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Measure NCS ranking stability under multiplicative weight perturbations."""
    if not math.isfinite(delta) or not 0.0 < delta < 1.0:
        raise ValueError("delta must be finite and strictly between zero and one")
    if n_draws <= 0:
        raise ValueError("n_draws must be greater than zero")
    if any(
        not math.isfinite(weight) or weight <= 0.0
        for weight in base_weights.values()
    ):
        raise ValueError("All base weights must be finite and greater than zero")

    base_ncs = np.asarray(
        [
            _weighted_score(compliances, base_weights)
            for compliances in batch_rule_compliances
        ],
        dtype=np.float64,
    )
    valid_base = np.isfinite(base_ncs)
    finite_base_ncs = base_ncs[valid_base]
    if len(finite_base_ncs) < 3:
        raise ValueError("At least three batches must have a finite base NCS")
    if np.ptp(finite_base_ncs) == 0.0:
        raise ValueError("The finite base NCS vector must not be constant")

    rng = np.random.default_rng(seed)
    weight_names = tuple(base_weights)
    weight_values = np.asarray(
        [base_weights[name] for name in weight_names],
        dtype=np.float64,
    )
    correlations: list[float] = []
    for perturbations in rng.uniform(
        -delta,
        delta,
        size=(n_draws, len(weight_names)),
    ):
        perturbed_weights = {
            name: float(weight * (1.0 + perturbation))
            for name, weight, perturbation in zip(
                weight_names,
                weight_values,
                perturbations,
                strict=True,
            )
        }
        perturbed_ncs = np.asarray(
            [
                _weighted_score(compliances, perturbed_weights)
                for compliances in batch_rule_compliances
            ],
            dtype=np.float64,
        )
        paired = valid_base & np.isfinite(perturbed_ncs)
        x_values = base_ncs[paired]
        y_values = perturbed_ncs[paired]
        if len(x_values) < 2 or np.ptp(y_values) == 0.0:
            correlations.append(float(np.nan))
            continue
        correlations.append(float(spearmanr(x_values, y_values).statistic))

    finite_correlations = np.asarray(correlations, dtype=np.float64)
    finite_correlations = finite_correlations[np.isfinite(finite_correlations)]
    if finite_correlations.size == 0:
        return {
            "median_rho": float(np.nan),
            "p05_rho": float(np.nan),
            "min_rho": float(np.nan),
            "mean_rho": float(np.nan),
        }
    return {
        "median_rho": float(np.nanmedian(finite_correlations)),
        "p05_rho": float(np.nanpercentile(finite_correlations, 5)),
        "min_rho": float(np.nanmin(finite_correlations)),
        "mean_rho": float(np.nanmean(finite_correlations)),
    }


def _validate_rule_mask(
    mask: pd.Series,
    expected_index: pd.Index,
    rule_name: str,
    mask_name: str,
) -> None:
    """Validate a rule mask before it contributes to redundancy metrics."""
    if str(mask.dtype) != "bool":
        raise ValueError(
            f"{mask_name} returned by rule '{rule_name}' must have boolean dtype"
        )
    if bool(mask.isna().any()):
        raise ValueError(
            f"{mask_name} returned by rule '{rule_name}' must not contain nulls"
        )
    if not mask.index.equals(expected_index):
        raise ValueError(
            f"{mask_name} returned by rule '{rule_name}' must align with the data"
        )


def rule_redundancy_matrix(
    df: pd.DataFrame,
    rule_set: RuleSet,
) -> pd.DataFrame:
    """Return pairwise Pearson correlations between rule compliance vectors."""
    compliance_columns: dict[str, pd.Series] = {}
    for rule in rule_set.hard_rules:
        compliance = rule.check(df)
        _validate_rule_mask(compliance, df.index, rule.name, "compliance mask")
        compliance_columns[rule.name] = compliance.astype(float)

    for soft_rule in rule_set.soft_rules:
        applicable, compliant = soft_rule.check(df)
        _validate_rule_mask(
            applicable,
            df.index,
            soft_rule.name,
            "applicability mask",
        )
        _validate_rule_mask(
            compliant,
            df.index,
            soft_rule.name,
            "compliance mask",
        )
        compliance_columns[soft_rule.name] = compliant.where(applicable).astype(float)

    compliance_frame = pd.DataFrame(compliance_columns, index=df.index)
    return compliance_frame.corr(method="pearson")
