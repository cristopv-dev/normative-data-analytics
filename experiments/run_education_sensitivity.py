"""Reproducible post-hoc fairness sensitivity analysis for EDUCATION."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from normative_analytics.alerts.fairness import FairnessAuditor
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

_ABC_CONFIG = CorruptionConfig(
    hard_rate=0.10,
    soft_high_rate=0.15,
    soft_low_rate=0.10,
    unmodeled_blindspot_rate=0.10,
)


def main() -> None:
    """Compute EDUCATION breakdown, grouped sensitivity, and {1,2,3} DP."""
    train_df, test_df = load_taiwan_credit()
    ruleset = build_taiwan_credit_ruleset()
    features = list(TAIWAN_CREDIT_FEATURES)
    y_test = test_df[TAIWAN_CREDIT_TARGET].astype(int)
    edu = test_df["EDUCATION"]

    # 1. Per-group breakdown on clean test_df (HGB seed=0)
    model = HistGradientBoostingClassifier(random_state=0)
    model.fit(train_df[features], train_df[TAIWAN_CREDIT_TARGET].astype(int))
    pos_idx = int(np.flatnonzero(model.classes_ == 1)[0])
    preds_s0 = pd.Series(
        (model.predict_proba(test_df[features])[:, pos_idx] >= 0.5).astype(int),
        index=test_df.index,
    )
    print("=== EDUCATION breakdown in test_df (HGB clean, seed=0) ===")
    print("group |    n | y=1 | y=0 | pred_rate")
    for group in sorted(edu.unique()):
        mask = edu == group
        print(
            f"{int(group):5d} | {int(mask.sum()):4d} | "
            f"{int((y_test[mask] == 1).sum()):3d} | "
            f"{int((y_test[mask] == 0).sum()):3d} | "
            f"{float(preds_s0[mask].mean()):.4f}"
        )

    # 2. Post-hoc grouped {0,4,5,6} -> 4 ("other") and {1,2,3} over 10 seeds
    edu_grouped = edu.replace({0: 4, 5: 4, 6: 4})
    mask_123 = edu.isin([1, 2, 3])
    edu_123 = edu.loc[mask_123]

    print("\n=== Post-hoc EDUCATION fairness over 10 seeds (mean +/- SD) ===")
    for scenario in ("A_clean", "B_corrupted", "C_filtered"):
        dp_grp: list[float] = []
        eo_grp: list[float] = []
        dp_123: list[float] = []
        for seed in range(10):
            corrupted = inject_corruption(train_df, _ABC_CONFIG, seed=seed)
            audit = evaluate(corrupted, ruleset)
            if audit.quarantine_mask is None:
                raise RuntimeError(f"Seed {seed} batch rejected")
            if scenario == "A_clean":
                tr = train_df
            elif scenario == "B_corrupted":
                tr = corrupted
            else:
                tr = corrupted.loc[~audit.quarantine_mask]

            clf = HistGradientBoostingClassifier(random_state=seed)
            clf.fit(tr[features], tr[TAIWAN_CREDIT_TARGET].astype(int))
            p_idx = int(np.flatnonzero(clf.classes_ == 1)[0])
            preds = pd.Series(
                (clf.predict_proba(test_df[features])[:, p_idx] >= 0.5).astype(int),
                index=test_df.index,
            )
            dp_grp.append(
                FairnessAuditor.audit_demographic_parity(preds, edu_grouped).value
            )
            eo_grp.append(
                FairnessAuditor.audit_equalized_odds(y_test, preds, edu_grouped).value
            )
            dp_123.append(
                FairnessAuditor.audit_demographic_parity(
                    preds.loc[mask_123], edu_123
                ).value
            )

        print(
            f"{scenario:12s} | "
            f"DP(other)={np.mean(dp_grp):.4f}+/-{np.std(dp_grp, ddof=1):.4f} | "
            f"EO(other)={np.mean(eo_grp):.4f}+/-{np.std(eo_grp, ddof=1):.4f} | "
            f"DP(1,2,3)={np.mean(dp_123):.4f}+/-{np.std(dp_123, ddof=1):.4f}"
        )


if __name__ == "__main__":
    main()
