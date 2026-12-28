"""Taiwan credit-default dataset and normative rules."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from normative_analytics.alerts.statistical import (
    ECODOutlierDetector,
    NigriniBenfordDetector,
    WassersteinDriftDetector,
    compute_benford_mad,
)
from normative_analytics.types import (
    HardRule,
    RuleSet,
    SchemaRule,
    SoftRule,
    StatisticalAlert,
)

TAIWAN_CREDIT_FEATURES = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)
TAIWAN_CREDIT_TARGET = "DEFAULT"
TAIWAN_CREDIT_OPENML_ID = 42477

_OPENML_FEATURE_NAMES = tuple(f"x{index}" for index in range(1, 24))
_BENFORD_COLUMNS = tuple(f"PAY_AMT{index}" for index in range(1, 7))
_WASSERSTEIN_COLUMNS = ("LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1")
_ECOD_COLUMNS = (
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "BILL_AMT2",
    "PAY_AMT1",
    "PAY_AMT2",
)


def _normalize_openml_columns(features: pd.DataFrame) -> pd.DataFrame:
    """Map OpenML feature names to the canonical UCI column names."""
    normalized = features.copy()
    if all(column in normalized.columns for column in TAIWAN_CREDIT_FEATURES):
        return normalized.loc[:, list(TAIWAN_CREDIT_FEATURES)]
    if all(column in normalized.columns for column in _OPENML_FEATURE_NAMES):
        normalized = normalized.rename(
            columns=dict(
                zip(_OPENML_FEATURE_NAMES, TAIWAN_CREDIT_FEATURES, strict=True)
            )
        )
        return normalized.loc[:, list(TAIWAN_CREDIT_FEATURES)]
    raise ValueError(
        "OpenML data must contain either x1..x23 or all canonical Taiwan "
        "credit feature columns"
    )


def load_taiwan_credit(
    data_dir: Path | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, normalize, cast, and stratify-split Taiwan credit-default data."""
    cache_dir = data_dir if data_dir is not None else Path("data/raw")
    dataset = fetch_openml(
        data_id=TAIWAN_CREDIT_OPENML_ID,
        as_frame=True,
        parser="auto",
        data_home=str(cache_dir),
    )
    features = _normalize_openml_columns(dataset.data)
    target = dataset.target
    if isinstance(target, pd.DataFrame):
        if target.shape[1] != 1:
            raise ValueError("OpenML target must contain exactly one column")
        target = target.iloc[:, 0]
    if not isinstance(target, pd.Series):
        target = pd.Series(target, index=features.index)

    normalized = features.copy()
    for column in TAIWAN_CREDIT_FEATURES:
        normalized[column] = pd.to_numeric(normalized[column], errors="raise")

    numeric_target = pd.to_numeric(target, errors="raise")
    if numeric_target.isna().any() or not bool(numeric_target.isin([0, 1]).all()):
        raise ValueError("DEFAULT target values must belong strictly to {0, 1}")
    normalized[TAIWAN_CREDIT_TARGET] = numeric_target.astype(int)

    train_df, test_df = train_test_split(
        normalized,
        test_size=test_size,
        random_state=random_state,
        stratify=normalized[TAIWAN_CREDIT_TARGET],
    )
    return train_df, test_df


def _to_bool_series(mask: pd.Series, index: pd.Index) -> pd.Series:
    """Convert a possibly nullable boolean Series to strict numpy bool."""
    return pd.Series(
        mask.fillna(False).to_numpy(dtype=bool),
        index=index,
        dtype=bool,
    )


def build_taiwan_credit_ruleset() -> RuleSet:
    """Build the schema, hard, and soft Taiwan credit rule catalog."""
    required_columns = set(TAIWAN_CREDIT_FEATURES)

    schema_rules = (
        SchemaRule(
            name="schema_required_columns",
            description="All 23 registered predictor columns must be present.",
            check=lambda df: required_columns.issubset(df.columns),
        ),
        SchemaRule(
            name="schema_numeric_dtypes",
            description="All registered predictor columns must be numeric.",
            check=lambda df: required_columns.issubset(df.columns)
            and all(
                pd.api.types.is_numeric_dtype(df[column])
                for column in TAIWAN_CREDIT_FEATURES
            ),
        ),
    )

    hard_rules = (
        HardRule(
            name="hard_positive_limit_bal",
            description="Credit limit must be non-null and strictly positive.",
            check=lambda df: _to_bool_series(
                df["LIMIT_BAL"].notna() & (df["LIMIT_BAL"] > 0), df.index
            ),
        ),
        HardRule(
            name="hard_adult_age",
            description="Age must be non-null and between 18 and 120 inclusive.",
            check=lambda df: _to_bool_series(
                df["AGE"].notna() & df["AGE"].between(18, 120, inclusive="both"),
                df.index,
            ),
        ),
        HardRule(
            name="hard_non_negative_payments",
            description="All six payment amounts must be non-null and non-negative.",
            check=lambda df: _to_bool_series(
                df.loc[:, list(_BENFORD_COLUMNS)].notna().all(axis=1)
                & df.loc[:, list(_BENFORD_COLUMNS)].ge(0).all(axis=1),
                df.index,
            ),
        ),
        HardRule(
            name="hard_valid_sex_domain",
            description=(
                "SEX must be non-null and belong to the registered {1, 2} domain."
            ),
            check=lambda df: _to_bool_series(
                df["SEX"].notna() & df["SEX"].isin([1, 2]), df.index
            ),
        ),
    )

    soft_rules = (
        SoftRule(
            name="soft_documented_education",
            description="EDUCATION must use a documented code in {1, 2, 3, 4}.",
            weight=1.0,
            check=lambda df: (
                pd.Series(True, index=df.index, dtype=bool),
                _to_bool_series(df["EDUCATION"].isin([1, 2, 3, 4]), df.index),
            ),
        ),
        SoftRule(
            name="soft_documented_marriage",
            description="MARRIAGE must use a documented code in {1, 2, 3}.",
            weight=1.0,
            check=lambda df: (
                pd.Series(True, index=df.index, dtype=bool),
                _to_bool_series(df["MARRIAGE"].isin([1, 2, 3]), df.index),
            ),
        ),
        SoftRule(
            name="soft_utilization_ceiling",
            description="BILL_AMT1 must not exceed 1.5 times LIMIT_BAL.",
            weight=2.5,
            check=lambda df: (
                _to_bool_series(df["LIMIT_BAL"] > 0, df.index),
                _to_bool_series(df["BILL_AMT1"] <= 1.5 * df["LIMIT_BAL"], df.index),
            ),
        ),
        SoftRule(
            name="soft_payment_status_consistency",
            description=(
                "For positive prior billed balances, a delinquent PAY_0 status "
                "must not coexist with payment covering BILL_AMT2."
            ),
            weight=3.0,
            check=lambda df: (
                _to_bool_series(df["BILL_AMT2"] > 0, df.index),
                _to_bool_series(
                    (df["PAY_0"] <= 0) | (df["PAY_AMT1"] < df["BILL_AMT2"]),
                    df.index,
                ),
            ),
        ),
        SoftRule(
            name="soft_delinquency_progression",
            description=(
                "When PAY_2 indicates delinquency, PAY_0 must not exceed "
                "PAY_2 by more than one month."
            ),
            weight=3.5,
            check=lambda df: (
                _to_bool_series(df["PAY_2"] >= 1, df.index),
                _to_bool_series(df["PAY_0"] <= df["PAY_2"] + 1, df.index),
            ),
        ),
    )

    return RuleSet(
        schema_rules=schema_rules,
        hard_rules=hard_rules,
        soft_rules=soft_rules,
    )


def build_taiwan_credit_alert_detectors(
    reference_df: pd.DataFrame,
    *,
    use_relative_benford: bool = False,
) -> list[Callable[[pd.DataFrame], Sequence[StatisticalAlert]]]:
    """Build diagnostic detectors using the clean training reference.

    By default, Benford uses the fixed Nigrini ``MAD > 0.015`` threshold.
    Pass ``use_relative_benford=True`` to opt into relative ``delta_mad``
    calibration against ``reference_df`` (exploratory).
    """
    if use_relative_benford:
        baseline_mad: dict[str, float] | None = {
            column: compute_benford_mad(reference_df[column], column)[0]
            for column in _BENFORD_COLUMNS
        }
    else:
        baseline_mad = None
    return [
        NigriniBenfordDetector(
            columns=_BENFORD_COLUMNS,
            baseline_mad=baseline_mad,
        ),
        WassersteinDriftDetector(
            reference_df=reference_df,
            columns=_WASSERSTEIN_COLUMNS,
        ),
        ECODOutlierDetector(
            reference_df=reference_df,
            feature_columns=_ECOD_COLUMNS,
        ),
    ]
