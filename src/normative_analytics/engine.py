"""Generic implementation of the normative evaluation operator."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .types import AuditResult, RuleSet, StatisticalAlert, Violation


def _validate_mask(
    mask: pd.Series,
    expected_index: pd.Index,
    rule_name: str,
) -> pd.Series:
    """Validate and coerce a boolean (including nullable) mask to numpy bool."""
    if not pd.api.types.is_bool_dtype(mask.dtype):
        raise ValueError(
            f"Mask returned by rule '{rule_name}' must have boolean dtype"
        )
    if not mask.index.equals(expected_index):
        raise ValueError(
            f"Mask returned by rule '{rule_name}' must align with the input index"
        )
    if str(mask.dtype) != "bool":
        return pd.Series(
            mask.fillna(False).to_numpy(dtype=bool),
            index=expected_index,
            dtype=bool,
        )
    if bool(mask.isna().any()):
        return pd.Series(
            mask.fillna(False).to_numpy(dtype=bool),
            index=expected_index,
            dtype=bool,
        )
    return mask


def evaluate(
    df: pd.DataFrame,
    rule_set: RuleSet,
    alert_detectors: Sequence[
        Callable[[pd.DataFrame], Sequence[StatisticalAlert]]
    ] = (),
) -> AuditResult:
    """Apply the normative operator to a structured data artifact."""
    schema_violations: list[Violation] = []
    for rule in rule_set.schema_rules:
        if not rule.check(df):
            schema_violations.append(
                Violation(
                    tier="schema",
                    rule_name=rule.name,
                    row_index=None,
                    message=rule.description,
                )
            )

    if schema_violations:
        return AuditResult(
            rejected=True,
            n_total=len(df),
            n_quarantined=0,
            q=float(np.nan),
            ncs=float(np.nan),
            quarantine_mask=None,
            violations=tuple(schema_violations),
            alerts=(),
            applicable_soft_rules=(),
            rule_compliance={},
        )

    empty_mask = pd.Series(False, index=df.index, dtype=bool)
    if len(df) == 0:
        return AuditResult(
            rejected=False,
            n_total=0,
            n_quarantined=0,
            q=float(np.nan),
            ncs=float(np.nan),
            quarantine_mask=empty_mask,
            violations=(),
            alerts=(),
            applicable_soft_rules=(),
            rule_compliance={},
        )

    quarantine_mask = pd.Series(False, index=df.index, dtype=bool)
    violations: list[Violation] = []

    for hard_rule in rule_set.hard_rules:
        compliance_mask = _validate_mask(
            hard_rule.check(df), df.index, hard_rule.name
        )
        violated_mask = ~compliance_mask
        quarantine_mask |= violated_mask
        for row_index in df.index[violated_mask]:
            violations.append(
                Violation(
                    tier="hard",
                    rule_name=hard_rule.name,
                    row_index=row_index,
                    message=hard_rule.description,
                )
            )

    n_quarantined = int(quarantine_mask.sum())
    q = n_quarantined / len(df)
    surviving = df.loc[~quarantine_mask]

    applicable_rule_names: list[str] = []
    rule_compliance: dict[str, float] = {}
    weighted_sum = 0.0
    weight_sum = 0.0

    if len(surviving) > 0:
        surviving_index = surviving.index
        for soft_rule in rule_set.soft_rules:
            raw_applicable, raw_compliant = soft_rule.check(surviving)
            applicable_mask = _validate_mask(
                raw_applicable, surviving_index, soft_rule.name
            )
            compliant_mask = _validate_mask(
                raw_compliant, surviving_index, soft_rule.name
            )

            applicable_count = int(applicable_mask.sum())
            if applicable_count == 0:
                continue

            compliant_applicable_count = int(
                (applicable_mask & compliant_mask).sum()
            )
            p_k = compliant_applicable_count / applicable_count
            applicable_rule_names.append(soft_rule.name)
            rule_compliance[soft_rule.name] = float(p_k)
            weighted_sum += soft_rule.weight * p_k
            weight_sum += soft_rule.weight

    ncs = float(np.nan)
    if len(surviving) > 0 and applicable_rule_names:
        ncs = weighted_sum / weight_sum

    alerts: list[StatisticalAlert] = []
    if len(surviving) > 0:
        surviving_copy = surviving.copy()
        for detector in alert_detectors:
            alerts.extend(detector(surviving_copy))

    return AuditResult(
        rejected=False,
        n_total=len(df),
        n_quarantined=n_quarantined,
        q=float(q),
        ncs=float(ncs),
        quarantine_mask=quarantine_mask,
        violations=tuple(violations),
        alerts=tuple(alerts),
        applicable_soft_rules=tuple(applicable_rule_names),
        rule_compliance=rule_compliance,
    )
