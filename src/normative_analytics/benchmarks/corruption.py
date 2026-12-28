"""Controlled, seeded corruption operators for benchmark experiments."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from normative_analytics.benchmarks.taiwan_credit import TAIWAN_CREDIT_FEATURES


@dataclass(frozen=True, slots=True)
class CorruptionConfig:
    """Rates for hard, soft-severity, and unmodeled corruption mechanisms."""

    hard_rate: float = 0.0
    soft_high_rate: float = 0.0
    soft_low_rate: float = 0.0
    unmodeled_blindspot_rate: float = 0.0

    def __post_init__(self) -> None:
        for field_name in (
            "hard_rate",
            "soft_high_rate",
            "soft_low_rate",
            "unmodeled_blindspot_rate",
        ):
            rate = getattr(self, field_name)
            if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
                raise ValueError(f"{field_name} must be finite and in [0, 1]")


def _sample_positions(
    rng: np.random.Generator,
    eligible_positions: np.ndarray[Any, np.dtype[np.intp]],
    requested_count: int,
) -> np.ndarray[Any, np.dtype[np.intp]]:
    """Sample up to the requested count without replacement."""
    count = min(requested_count, len(eligible_positions))
    if count == 0:
        return np.empty(0, dtype=np.intp)
    return rng.permutation(eligible_positions)[:count]


def inject_corruption(
    df: pd.DataFrame,
    config: CorruptionConfig,
    seed: int,
) -> pd.DataFrame:
    """Return a seeded corrupted copy without modifying the target or input."""
    if not df.columns.is_unique:
        raise ValueError("Input DataFrame column names must be unique")
    missing_columns = set(TAIWAN_CREDIT_FEATURES).difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input DataFrame is missing Taiwan predictors: "
            f"{sorted(missing_columns)}"
        )

    corrupted = df.copy(deep=True)
    rng = np.random.default_rng(seed)
    n_rows = len(corrupted)
    all_positions = np.arange(n_rows, dtype=np.intp)
    mutated_columns = (
        "LIMIT_BAL",
        "AGE",
        "PAY_AMT1",
        "SEX",
        "BILL_AMT2",
        "PAY_0",
        "PAY_2",
        "EDUCATION",
        "MARRIAGE",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
    )
    column_values: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {
        column: corrupted[column].to_numpy(dtype=np.float64, copy=True)
        for column in mutated_columns
    }

    hard_count = int(round(config.hard_rate * n_rows))
    hard_positions = _sample_positions(rng, all_positions, hard_count)
    hard_position_set = set(int(position) for position in hard_positions)
    hard_columns = ("LIMIT_BAL", "AGE", "PAY_AMT1", "SEX")
    for position in hard_positions:
        violation_type = int(rng.integers(0, len(hard_columns)))
        column = hard_columns[violation_type]
        value = {
            "LIMIT_BAL": -1000.0,
            "AGE": 15,
            "PAY_AMT1": -50.0,
            "SEX": 9,
        }[column]
        column_values[column][int(position)] = value

    surviving_positions = np.asarray(
        [
            position
            for position in all_positions
            if int(position) not in hard_position_set
        ],
        dtype=np.intp,
    )

    soft_high_count = int(round(config.soft_high_rate * n_rows))
    soft_high_positions = _sample_positions(
        rng,
        surviving_positions,
        soft_high_count,
    )
    target_w4_count = (len(soft_high_positions) + 1) // 2
    w4_candidates = soft_high_positions[
        column_values["BILL_AMT2"][soft_high_positions] > 0
    ]
    w4_positions = _sample_positions(
        rng,
        w4_candidates,
        target_w4_count,
    )
    w4_position_set = set(int(position) for position in w4_positions)

    for position in w4_positions:
        row_position = int(position)
        prior_bill = column_values["BILL_AMT2"][row_position]
        payment = column_values["PAY_AMT1"][row_position]
        column_values["PAY_AMT1"][row_position] = np.maximum(
            payment, prior_bill
        )
        current_status = column_values["PAY_0"][row_position]
        column_values["PAY_0"][row_position] = np.maximum(
            current_status, 2.0
        )

    w5_positions = np.asarray(
        [
            int(position)
            for position in soft_high_positions
            if int(position) not in w4_position_set
        ],
        dtype=np.intp,
    )
    for position in w5_positions:
        row_position = int(position)
        prior_status = column_values["PAY_2"][row_position]
        if pd.isna(prior_status):
            prior_status = 1
        column_values["PAY_2"][row_position] = np.maximum(
            prior_status, 1.0
        )
        column_values["PAY_0"][row_position] = (
            column_values["PAY_2"][row_position] + 2.0
        )

    soft_low_count = int(round(config.soft_low_rate * n_rows))
    soft_low_positions = _sample_positions(
        rng,
        surviving_positions,
        soft_low_count,
    )
    for position in soft_low_positions:
        column = (
            "EDUCATION" if rng.integers(0, 2) == 0 else "MARRIAGE"
        )
        column_values[column][int(position)] = 9.0

    blindspot_count = int(round(config.unmodeled_blindspot_rate * n_rows))
    blindspot_positions = _sample_positions(
        rng,
        surviving_positions,
        blindspot_count,
    )
    for position in blindspot_positions:
        row_position = int(position)
        bill_values = [
            column_values[column][row_position]
            for column in ("BILL_AMT4", "BILL_AMT5", "BILL_AMT6")
        ]
        corrupted_values = (-bill_values[1], -bill_values[2], -bill_values[0])
        for column, value in zip(
            ("BILL_AMT4", "BILL_AMT5", "BILL_AMT6"),
            corrupted_values,
            strict=True,
        ):
            column_values[column][row_position] = value

    for column, values in column_values.items():
        corrupted[column] = values

    return corrupted
