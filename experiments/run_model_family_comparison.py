"""Exploratory post-hoc A/B/C comparison across model families."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from normative_analytics.benchmarks.corruption import (
    CorruptionConfig,
    inject_corruption,
)
from normative_analytics.benchmarks.taiwan_credit import (
    TAIWAN_CREDIT_FEATURES,
    TAIWAN_CREDIT_TARGET,
    build_taiwan_credit_ruleset,
    load_taiwan_credit,
)
from normative_analytics.engine import evaluate

_OUTPUT_PATH = Path("data/processed/model_family_abc_results.csv")
_CORRUPTION_CONFIG = CorruptionConfig(
    hard_rate=0.10,
    soft_high_rate=0.15,
    soft_low_rate=0.10,
    unmodeled_blindspot_rate=0.10,
)
_METRICS = ("pr_auc", "roc_auc", "f1")


def _build_model(
    family: str,
    seed: int,
) -> HistGradientBoostingClassifier | Pipeline:
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(random_state=seed)
    if family == "LogisticRegression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, random_state=seed),
                ),
            ]
        )
    raise ValueError(f"Unknown model family: {family}")


def _measure_model(
    model: HistGradientBoostingClassifier | Pipeline,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, float]:
    features = list(TAIWAN_CREDIT_FEATURES)
    x_train = train_df.loc[:, features]
    y_train = train_df[TAIWAN_CREDIT_TARGET].astype(int)
    x_test = test_df.loc[:, features]
    y_test = test_df[TAIWAN_CREDIT_TARGET].astype(int)
    model.fit(x_train, y_train)
    class_one_position = int(np.flatnonzero(model.classes_ == 1)[0])
    probabilities = model.predict_proba(x_test)[:, class_one_position]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }


def _print_comparison(results: pd.DataFrame) -> None:
    grouped = results.groupby(["model_family", "scenario"], sort=False)
    rows: list[dict[str, str]] = []
    for (model_family, scenario), group in grouped:
        row = {
            "model_family": str(model_family),
            "scenario": str(scenario),
        }
        for metric in _METRICS:
            row[metric] = (
                f"{group[metric].mean():.4f} ± "
                f"{group[metric].std(ddof=1):.4f}"
            )
        rows.append(row)
    print("Mean ± sample standard deviation over 10 paired seeds")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    """Run all three training scenarios for both model families and seeds."""
    train_df, test_df = load_taiwan_credit()
    rule_set = build_taiwan_credit_ruleset()
    results: list[dict[str, float | int | str]] = []

    for seed in range(10):
        corrupted_train = inject_corruption(
            train_df,
            _CORRUPTION_CONFIG,
            seed=seed,
        )
        audit = evaluate(corrupted_train, rule_set)
        if audit.quarantine_mask is None:
            raise RuntimeError(f"Corrupted training batch for seed {seed} was rejected")
        scenarios = (
            ("A_clean_baseline", train_df),
            ("B_corrupted_unfiltered", corrupted_train),
            (
                "C_quarantine_filtered",
                corrupted_train.loc[~audit.quarantine_mask],
            ),
        )

        for model_family in ("HistGradientBoosting", "LogisticRegression"):
            for scenario, scenario_train in scenarios:
                metrics = _measure_model(
                    _build_model(model_family, seed),
                    scenario_train,
                    test_df,
                )
                results.append(
                    {
                        "seed": seed,
                        "model_family": model_family,
                        "scenario": scenario,
                        "n_train": len(scenario_train),
                        **metrics,
                    }
                )

    results_df = pd.DataFrame(results)
    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(_OUTPUT_PATH, index=False)
    _print_comparison(results_df)
    print(f"Results saved to {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
