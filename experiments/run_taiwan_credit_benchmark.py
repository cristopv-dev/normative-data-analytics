"""Run the Taiwan credit normative analytics benchmark."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from normative_analytics.alerts.fairness import FairnessAuditor
from normative_analytics.benchmarks.corruption import (
    CorruptionConfig,
    inject_corruption,
)
from normative_analytics.benchmarks.taiwan_credit import (
    TAIWAN_CREDIT_FEATURES,
    TAIWAN_CREDIT_TARGET,
    build_taiwan_credit_alert_detectors,
    build_taiwan_credit_ruleset,
    load_taiwan_credit,
)
from normative_analytics.engine import evaluate
from normative_analytics.metrics import (
    bootstrap_partial_spearman_diff,
    compute_unweighted_compliance,
    dirichlet_weight_sensitivity,
    monte_carlo_weight_sensitivity,
    partial_spearman_correlation,
    partial_spearman_multi_control,
    rule_redundancy_matrix,
)
from normative_analytics.types import (
    RuleSet,
    StatisticalAlert,
)

_OUTPUT_DIR = Path("data/processed")
_RATES = (
    (0.00, 0.00, 0.10),
    (0.05, 0.15, 0.00),
    (0.10, 0.05, 0.10),
    (0.15, 0.00, 0.15),
    (0.20, 0.20, 0.00),
    (0.25, 0.10, 0.10),
)
_HARD_RATE_BLOCKS = (0.00, 0.025, 0.05, 0.10, 0.20)
_ABC_CONFIG = CorruptionConfig(
    hard_rate=0.10,
    soft_high_rate=0.15,
    soft_low_rate=0.10,
    unmodeled_blindspot_rate=0.10,
)
_MEASURE_COLUMNS = (
    "pr_auc",
    "roc_auc",
    "f1",
    "q",
    "q_y0",
    "q_y1",
    "demographic_parity",
    "equalized_odds",
    "education_demographic_parity",
    "education_equalized_odds",
)


def _batch_configs() -> list[tuple[int, CorruptionConfig]]:
    """Create five hard-rate blocks crossed with six soft/blind-spot mixes."""
    configurations: list[tuple[int, CorruptionConfig]] = []
    batch_id = 0
    for hard_rate in _HARD_RATE_BLOCKS:
        for soft_high_rate, soft_low_rate, blindspot_rate in _RATES:
            configurations.append(
                (
                    batch_id,
                    CorruptionConfig(
                        hard_rate=hard_rate,
                        soft_high_rate=soft_high_rate,
                        soft_low_rate=soft_low_rate,
                        unmodeled_blindspot_rate=blindspot_rate,
                    ),
                )
            )
            batch_id += 1
    return configurations


def _fit_and_measure(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int,
) -> dict[str, float]:
    """Fit one histogram gradient boosting model and measure clean test data."""
    features = list(TAIWAN_CREDIT_FEATURES)
    x_train = train_df.loc[:, features]
    y_train = train_df[TAIWAN_CREDIT_TARGET].astype(int)
    x_test = test_df.loc[:, features]
    y_test = test_df[TAIWAN_CREDIT_TARGET].astype(int)

    model = HistGradientBoostingClassifier(random_state=random_state)
    model.fit(x_train, y_train)
    class_one_position = int(np.flatnonzero(model.classes_ == 1)[0])
    probabilities = model.predict_proba(x_test)[:, class_one_position]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }


def _class_quarantine_rates(
    quarantine_mask: pd.Series,
    labels: pd.Series,
) -> tuple[float, float]:
    """Return quarantine rates separately for negative and positive labels."""
    negative_rows = labels == 0
    positive_rows = labels == 1
    q_y0 = float(quarantine_mask.loc[negative_rows].mean())
    q_y1 = float(quarantine_mask.loc[positive_rows].mean())
    return q_y0, q_y1


def _fairness_metrics(
    probabilities: np.ndarray,
    test_df: pd.DataFrame,
    attribute: str = "SEX",
) -> tuple[StatisticalAlert, StatisticalAlert]:
    """Audit clean-test predictions for demographic parity and equalized odds."""
    predictions = pd.Series(
        (probabilities >= 0.5).astype(int),
        index=test_df.index,
    )
    labels = test_df[TAIWAN_CREDIT_TARGET].astype(int)
    protected_attribute = test_df[attribute]
    demographic_parity = FairnessAuditor.audit_demographic_parity(
        predictions,
        protected_attribute,
    )
    equalized_odds = FairnessAuditor.audit_equalized_odds(
        labels,
        predictions,
        protected_attribute,
    )
    return demographic_parity, equalized_odds


def _fit_measure_and_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int,
) -> tuple[
    dict[str, float],
    StatisticalAlert,
    StatisticalAlert,
    StatisticalAlert,
    StatisticalAlert,
]:
    """Fit one model and return its predictive and fairness metrics."""
    features = list(TAIWAN_CREDIT_FEATURES)
    y_test = test_df[TAIWAN_CREDIT_TARGET].astype(int)
    model = HistGradientBoostingClassifier(random_state=random_state)
    model.fit(
        train_df.loc[:, features],
        train_df[TAIWAN_CREDIT_TARGET].astype(int),
    )
    class_one_position = int(np.flatnonzero(model.classes_ == 1)[0])
    probabilities = model.predict_proba(test_df.loc[:, features])[
        :, class_one_position
    ]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }
    sex_dp, sex_eo = _fairness_metrics(probabilities, test_df, "SEX")
    edu_dp, edu_eo = _fairness_metrics(probabilities, test_df, "EDUCATION")
    return metrics, sex_dp, sex_eo, edu_dp, edu_eo


def _alert_record(alert: StatisticalAlert) -> dict[str, Any]:
    """Convert one alert to a JSON-compatible record."""
    return {
        "detector_name": alert.detector_name,
        "metric_name": alert.metric_name,
        "value": alert.value,
        "is_triggered": alert.is_triggered,
        "details": alert.details,
    }


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _run_h1_h3(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ruleset: RuleSet,
    detectors: Sequence[Callable[[pd.DataFrame], Sequence[StatisticalAlert]]],
    clean_metrics: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, float], pd.DataFrame]:
    """Run the 30-batch corruption, predictive degradation, H1, and H3 work."""
    batch_rows: list[dict[str, Any]] = []
    batch_compliances: list[dict[str, float]] = []
    quarantine_rates: list[float] = []
    soft_high_rates: list[float] = []
    mix_ids: list[int] = []
    weighted_scores: list[float] = []
    unweighted_scores: list[float] = []
    delta_pr_auc: list[float] = []
    delta_f1: list[float] = []

    for batch_id, config in _batch_configs():
        corrupted = inject_corruption(train_df, config, seed=10_000 + batch_id)
        audit = evaluate(corrupted, ruleset, detectors)
        if not np.isfinite(audit.ncs):
            raise RuntimeError(f"Batch {batch_id} has an undefined NCS")
        unweighted = compute_unweighted_compliance(audit)
        batch_metrics = _fit_and_measure(corrupted, test_df, random_state=42)
        delta_pr = clean_metrics["pr_auc"] - batch_metrics["pr_auc"]
        delta_f1_value = clean_metrics["f1"] - batch_metrics["f1"]

        batch_compliances.append(audit.rule_compliance)
        quarantine_rates.append(audit.q)
        soft_high_rates.append(config.soft_high_rate)
        mix_ids.append(batch_id % len(_RATES))
        weighted_scores.append(audit.ncs)
        unweighted_scores.append(unweighted)
        delta_pr_auc.append(delta_pr)
        delta_f1.append(delta_f1_value)
        batch_rows.append(
            {
                "batch_id": batch_id,
                "hard_rate": config.hard_rate,
                "soft_high_rate": config.soft_high_rate,
                "soft_low_rate": config.soft_low_rate,
                "unmodeled_blindspot_rate": config.unmodeled_blindspot_rate,
                "seed": 10_000 + batch_id,
                "q": audit.q,
                "ncs": audit.ncs,
                "p_unweighted": unweighted,
                "pr_auc": batch_metrics["pr_auc"],
                "delta_pr_auc": delta_pr,
                "roc_auc": batch_metrics["roc_auc"],
                "f1": batch_metrics["f1"],
                "delta_f1": delta_f1_value,
                "rule_compliance": json.dumps(audit.rule_compliance, sort_keys=True),
                "alerts": json.dumps(
                    [_alert_record(alert) for alert in audit.alerts],
                    sort_keys=True,
                ),
            }
        )

    correlations: dict[str, Any] = {}
    for metric_name, degradation in (
        ("delta_pr_auc", delta_pr_auc),
        ("delta_f1", delta_f1),
    ):
        weighted_rho, weighted_p = partial_spearman_correlation(
            weighted_scores,
            degradation,
            quarantine_rates,
        )
        unweighted_rho, unweighted_p = partial_spearman_correlation(
            unweighted_scores,
            degradation,
            quarantine_rates,
        )
        soft_ctrl_rho, soft_ctrl_p = partial_spearman_correlation(
            weighted_scores,
            degradation,
            soft_high_rates,
        )
        joint_rho, joint_p, joint_df = partial_spearman_multi_control(
            weighted_scores,
            degradation,
            (quarantine_rates, soft_high_rates),
        )
        mix_dummies = pd.get_dummies(mix_ids, drop_first=True, dtype=float)
        mix_controls = (quarantine_rates,) + tuple(
            mix_dummies[col].tolist() for col in mix_dummies.columns
        )
        mix_rho, mix_p, mix_df = partial_spearman_multi_control(
            weighted_scores,
            degradation,
            mix_controls,
        )
        bootstrap_diff = bootstrap_partial_spearman_diff(
            weighted_scores,
            unweighted_scores,
            degradation,
            quarantine_rates,
            n_boot=2000,
            seed=42,
        )
        correlations[metric_name] = {
            "weighted_ncs": {"rho": weighted_rho, "p_value": weighted_p},
            "unweighted_compliance": {
                "rho": unweighted_rho,
                "p_value": unweighted_p,
            },
            "weighted_ncs_ctrl_soft_high_rate": {
                "rho": soft_ctrl_rho,
                "p_value": soft_ctrl_p,
            },
            "weighted_ncs_ctrl_q_and_soft_high_rate": {
                "rho": joint_rho,
                "p_value": joint_p,
                "df": joint_df,
            },
            "weighted_ncs_ctrl_q_and_mix": {
                "rho": mix_rho,
                "p_value": mix_p,
                "df": mix_df,
            },
            "bootstrap_diff_ncs_minus_unweighted": bootstrap_diff,
        }

    ncs_vs_unw_pearson = float(pearsonr(weighted_scores, unweighted_scores).statistic)
    ncs_vs_unw_spearman = float(
        spearmanr(weighted_scores, unweighted_scores).statistic
    )
    correlations["ncs_vs_unweighted"] = {
        "pearson_r": ncs_vs_unw_pearson,
        "spearman_rho": ncs_vs_unw_spearman,
    }

    base_weights = {rule.name: rule.weight for rule in ruleset.soft_rules}
    sensitivity: dict[str, Any] = dict(
        monte_carlo_weight_sensitivity(
            batch_compliances,
            base_weights,
            delta=0.25,
            n_draws=500,
            seed=42,
        )
    )
    sensitivity["dirichlet_alpha_1"] = dirichlet_weight_sensitivity(
        batch_compliances,
        base_weights,
        n_draws=500,
        seed=42,
    )

    # Summarize Benford trigger frequencies across the 30 batches
    benford_summary: dict[str, dict[str, int]] = {}
    for row in batch_rows:
        for alert in json.loads(row["alerts"]):
            if alert["detector_name"] != "nigrini_benford":
                continue
            col = str(alert["details"]["column"])
            stats = benford_summary.setdefault(
                col,
                {"triggered_delta_mad_gt_0005": 0, "triggered_abs_mad_gt_0015": 0},
            )
            if alert["is_triggered"]:
                stats["triggered_delta_mad_gt_0005"] += 1
            if alert["value"] is not None and float(alert["value"]) > 0.015:
                stats["triggered_abs_mad_gt_0015"] += 1
    correlations["benford_trigger_counts_30_batches"] = benford_summary

    redundancy = rule_redundancy_matrix(train_df, ruleset)
    return batch_rows, correlations, sensitivity, redundancy


def _run_abc(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ruleset: RuleSet,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run clean, unfiltered-corrupt, and quarantine-filtered scenarios."""
    rows: list[dict[str, Any]] = []
    for seed in range(10):
        corrupted_train = inject_corruption(train_df, _ABC_CONFIG, seed=seed)
        audit = evaluate(corrupted_train, ruleset)
        if audit.quarantine_mask is None:
            raise RuntimeError(f"Corrupted training batch for seed {seed} was rejected")
        quarantine_mask = audit.quarantine_mask
        q_y0, q_y1 = _class_quarantine_rates(
            quarantine_mask,
            corrupted_train[TAIWAN_CREDIT_TARGET],
        )
        scenarios = (
            (
                "A_clean_baseline",
                train_df,
            ),
            ("B_corrupted_unfiltered", corrupted_train),
            (
                "C_quarantine_filtered",
                corrupted_train.loc[~quarantine_mask],
            ),
        )

        for scenario_name, scenario_train in scenarios:
            if scenario_name == "A_clean_baseline":
                scenario_q_y0 = 0.0
                scenario_q_y1 = 0.0
                scenario_q = 0.0
            else:
                scenario_q_y0 = q_y0
                scenario_q_y1 = q_y1
                scenario_q = audit.q

            metrics, dp_alert, eo_alert, edu_dp_alert, edu_eo_alert = (
                _fit_measure_and_audit(
                    scenario_train,
                    test_df,
                    random_state=seed,
                )
            )
            rows.append(
                {
                    "seed": seed,
                    "scenario": scenario_name,
                    "n_train": len(scenario_train),
                    "q": scenario_q,
                    "q_y0": scenario_q_y0,
                    "q_y1": scenario_q_y1,
                    **metrics,
                    "demographic_parity": dp_alert.value,
                    "demographic_parity_triggered": dp_alert.is_triggered,
                    "equalized_odds": eo_alert.value,
                    "equalized_odds_triggered": eo_alert.is_triggered,
                    "education_demographic_parity": edu_dp_alert.value,
                    "education_demographic_parity_triggered": edu_dp_alert.is_triggered,
                    "education_equalized_odds": edu_eo_alert.value,
                    "education_equalized_odds_triggered": edu_eo_alert.is_triggered,
                }
            )

    results = pd.DataFrame(rows)
    summary: dict[str, Any] = {}
    for scenario_name, scenario_rows in results.groupby("scenario", sort=False):
        scenario_summary: dict[str, Any] = {}
        for metric in _MEASURE_COLUMNS:
            values = scenario_rows[metric].to_numpy(dtype=np.float64)
            scenario_summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
            }
        summary[scenario_name] = scenario_summary
    return rows, summary


def _save_results(
    summary: dict[str, Any],
    batch_rows: list[dict[str, Any]],
    abc_rows: list[dict[str, Any]],
    redundancy: pd.DataFrame,
) -> None:
    """Write all benchmark artifacts under the processed-data directory."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (_OUTPUT_DIR / "summary_metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(batch_rows).to_csv(
        _OUTPUT_DIR / "batches_30_results.csv",
        index=False,
    )
    pd.DataFrame(abc_rows).to_csv(
        _OUTPUT_DIR / "abc_10seeds_results.csv",
        index=False,
    )
    redundancy.to_csv(_OUTPUT_DIR / "redundancy_matrix.csv", index=True)


def main() -> None:
    """Execute the full Taiwan credit benchmark."""
    train_df, test_df = load_taiwan_credit()
    ruleset = build_taiwan_credit_ruleset()
    detectors = build_taiwan_credit_alert_detectors(
        reference_df=train_df,
        use_relative_benford=True,
    )

    clean_audit = evaluate(train_df, ruleset, detectors)
    if clean_audit.rejected or not np.isfinite(clean_audit.ncs):
        raise RuntimeError("The clean training partition failed baseline evaluation")
    clean_metrics = _fit_and_measure(train_df, test_df, random_state=42)
    batch_rows, h1, h3, redundancy = _run_h1_h3(
        train_df,
        test_df,
        ruleset,
        detectors,
        clean_metrics,
    )
    abc_rows, h2 = _run_abc(train_df, test_df, ruleset)

    summary: dict[str, Any] = {
        "dataset": {
            "openml_id": 42477,
            "n_total": len(train_df) + len(test_df),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "random_state": 42,
            "test_size": 0.20,
            "default_counts_train": train_df[TAIWAN_CREDIT_TARGET]
            .value_counts()
            .sort_index()
            .to_dict(),
            "default_counts_test": test_df[TAIWAN_CREDIT_TARGET]
            .value_counts()
            .sort_index()
            .to_dict(),
        },
        "clean_training_baseline": {
            "q": clean_audit.q,
            "ncs": clean_audit.ncs,
            "rule_compliance": clean_audit.rule_compliance,
            "alerts": [_alert_record(alert) for alert in clean_audit.alerts],
            "predictive_metrics_on_clean_test": clean_metrics,
        },
        "h1_partial_spearman": h1,
        "h3_weight_sensitivity": h3,
        "h2_abc_mean_and_sample_std_over_10_seeds": h2,
        "protocol": {
            "test_partition_used_for_corruption": False,
            "detector_reference": "clean train_df only",
            "predictive_degradation": "clean-test metric minus corrupted-model metric",
            "pr_auc_implementation": "average precision score",
            "f1_threshold": 0.5,
            "abc_corruption_config": {
                "hard_rate": _ABC_CONFIG.hard_rate,
                "soft_high_rate": _ABC_CONFIG.soft_high_rate,
                "soft_low_rate": _ABC_CONFIG.soft_low_rate,
                "unmodeled_blindspot_rate": (
                    _ABC_CONFIG.unmodeled_blindspot_rate
                ),
            },
        },
    }
    _save_results(summary, batch_rows, abc_rows, redundancy)

    print("Taiwan Credit Default benchmark complete")
    print(
        f"Clean baseline: Q={clean_audit.q:.4f}, "
        f"NCS={clean_audit.ncs:.6f}, "
        f"PR-AUC={clean_metrics['pr_auc']:.6f}, "
        f"ROC-AUC={clean_metrics['roc_auc']:.6f}, "
        f"F1={clean_metrics['f1']:.6f}"
    )
    print(f"H1 partial Spearman: {json.dumps(_json_safe(h1), sort_keys=True)}")
    print(f"H3 weight sensitivity: {json.dumps(h3, sort_keys=True)}")
    print("H2 A/B/C means and standard deviations:")
    print(json.dumps(_json_safe(h2), indent=2, sort_keys=True))
    print(f"Results saved under {_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
