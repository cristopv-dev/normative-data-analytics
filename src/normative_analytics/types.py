"""Immutable data contracts for normative data analytics."""

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

RuleTier = Literal["schema", "hard", "soft"]


@dataclass(frozen=True, slots=True)
class SchemaRule:
    """A batch-level structural rule."""

    name: str
    description: str
    check: Callable[[pd.DataFrame], bool]


@dataclass(frozen=True, slots=True)
class HardRule:
    """A record-level veto rule. True indicates compliance."""

    name: str
    description: str
    check: Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True, slots=True)
class SoftRule:
    """A weighted, applicable, gradable rule."""

    name: str
    description: str
    weight: float
    check: Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]]

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Soft-rule weight must be finite and greater than zero")


@dataclass(frozen=True, slots=True)
class RuleSet:
    """An immutable grouping of schema, hard, and soft rules."""

    schema_rules: tuple[SchemaRule, ...] = ()
    hard_rules: tuple[HardRule, ...] = ()
    soft_rules: tuple[SoftRule, ...] = ()

    def __post_init__(self) -> None:
        names = [
            rule.name
            for rules in (self.schema_rules, self.hard_rules, self.soft_rules)
            for rule in rules
        ]
        if len(names) != len(set(names)):
            raise ValueError("Rule names must be unique across all three rule tiers")


@dataclass(frozen=True, slots=True)
class Violation:
    """A traceable deterministic rule violation."""

    tier: RuleTier
    rule_name: str
    row_index: Hashable | None
    message: str


@dataclass(frozen=True, slots=True)
class StatisticalAlert:
    """A non-blocking diagnostic statistical alert."""

    detector_name: str
    metric_name: str
    value: float
    is_triggered: bool
    details: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Immutable result returned by the normative evaluation operator."""

    rejected: bool
    n_total: int
    n_quarantined: int
    q: float
    ncs: float
    quarantine_mask: pd.Series | None
    violations: tuple[Violation, ...]
    alerts: tuple[StatisticalAlert, ...]
    applicable_soft_rules: tuple[str, ...]
    rule_compliance: dict[str, float]
