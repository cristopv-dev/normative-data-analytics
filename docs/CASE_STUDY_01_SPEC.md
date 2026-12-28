# Case Study 01: Taiwan Credit Default

## 1. Case study scope and data source

This case study uses the Taiwan credit-card default dataset retrieved from
OpenML dataset ID `42477`. The expected source population is $N=30{,}000$
records. The binary outcome is named `DEFAULT` and retains the source labels
`0` (no default) and `1` (default).

Before any corruption, the loader converts all 23 predictors to numeric values,
validates that `DEFAULT` contains only `0` and `1`, and creates a stratified
80/20 split using `random_state = 42`. The resulting clean training partition
contains 24,000 rows and the held-out clean test partition contains 6,000 rows.
All corruption experiments must use only the training partition. The test
partition remains clean and isolated from rule definition, weight selection,
reference fitting, and corruption.

OpenML data is cached under `data/raw/` by default. The loader accepts an
alternate cache directory but performs the same normalization, type conversion,
and stratified split.

## 2. Predictor name normalization

When OpenML exposes generic predictor names `x1` through `x23`, they map to the
standard UCI names as follows. The label is taken from the OpenML target and
normalized to `DEFAULT`.

| OpenML feature | Canonical UCI feature |
|---|---|
| `x1` | `LIMIT_BAL` |
| `x2` | `SEX` |
| `x3` | `EDUCATION` |
| `x4` | `MARRIAGE` |
| `x5` | `AGE` |
| `x6` | `PAY_0` |
| `x7` | `PAY_2` |
| `x8` | `PAY_3` |
| `x9` | `PAY_4` |
| `x10` | `PAY_5` |
| `x11` | `PAY_6` |
| `x12` | `BILL_AMT1` |
| `x13` | `BILL_AMT2` |
| `x14` | `BILL_AMT3` |
| `x15` | `BILL_AMT4` |
| `x16` | `BILL_AMT5` |
| `x17` | `BILL_AMT6` |
| `x18` | `PAY_AMT1` |
| `x19` | `PAY_AMT2` |
| `x20` | `PAY_AMT3` |
| `x21` | `PAY_AMT4` |
| `x22` | `PAY_AMT5` |
| `x23` | `PAY_AMT6` |

The original UCI nomenclature does **not** contain a `PAY_1` variable.
`PAY_0` is the repayment status for September, and `PAY_2` is the status for
August; they are consecutive monthly observations. `PAY_3` through `PAY_6`
continue backward through earlier months. This naming is preserved exactly to
avoid silently shifting temporal rules.

## 3. Normative rule catalog

The schema rules require all 23 predictors and numeric dtypes for those
predictors. `DEFAULT` is intentionally excluded from schema validation so the
same `RuleSet` can evaluate inference data without labels. Additional columns,
including `DEFAULT` during baseline auditing, are permitted.

### 3.1 Schema rules $R_{\text{schema}}$

| Rule | Batch-level condition | Failure effect |
|---|---|---|
| `schema_required_columns` | All 23 canonical predictor columns are present | Reject the batch |
| `schema_numeric_dtypes` | Every predictor has a numeric dtype | Reject the batch |

### 3.2 Hard rules $R_{\text{hard}}$

| Rule | Row-level condition | Failure effect |
|---|---|---|
| `hard_positive_limit_bal` | Non-null and $\texttt{LIMIT\_BAL}>0$ | Quarantine the row |
| `hard_adult_age` | $18\leq\texttt{AGE}\leq120$ and non-null | Quarantine the row |
| `hard_non_negative_payments` | Each of `PAY_AMT1..PAY_AMT6` is non-null and non-negative | Quarantine the row |
| `hard_valid_sex_domain` | Non-null and $\texttt{SEX}\in\{1,2\}$ | Quarantine the row |

### 3.3 Soft rules $R_{\text{soft}}$

Soft rules are evaluated on non-quarantined records only. Weights are fixed
and represent author-assigned severity priorities, not
empirically tuned parameters.

| Rule | Applicability $a_{i,k}$ | Compliance $c_{i,k}$ | Weight | Severity rationale |
|---|---|---|---:|---|
| `soft_documented_education` | Every row | $\texttt{EDUCATION}\in\{1,2,3,4\}$ | 1.0 | Low: undocumented catalog codes are quality issues but do not invalidate a record |
| `soft_documented_marriage` | Every row | $\texttt{MARRIAGE}\in\{1,2,3\}$ | 1.0 | Low: undocumented catalog code is a gradable data-quality issue |
| `soft_utilization_ceiling` | $\texttt{LIMIT\_BAL}>0$ | $\texttt{BILL\_AMT1}\leq1.5\cdot\texttt{LIMIT\_BAL}$ | 2.5 | Medium: extreme utilization can indicate scale or billing inconsistency |
| `soft_payment_status_consistency` | $\texttt{BILL\_AMT2}>0$ | $(\texttt{PAY\_0}\leq0)\lor(\texttt{PAY\_AMT1}<\texttt{BILL\_AMT2})$ | 3.0 | High: conflicts between delinquency status and a payment covering the prior billed balance affect credit-risk interpretation |
| `soft_delinquency_progression` | $\texttt{PAY\_2}\geq1$ | $\texttt{PAY\_0}\leq\texttt{PAY\_2}+1$ | 3.5 | Critical: flags an unexpectedly large worsening in consecutive monthly delinquency status |

For each applicable rule, $p_k$ is the proportion of applicable surviving
records that comply. `NCS` is the weighted mean of those $p_k$ values; the
unweighted rule-level mean is retained separately as
$P_{\text{unweighted}}$.

## 4. Statistical alert configuration

The clean training partition is the reference population for both
`WassersteinDriftDetector` and `ECODOutlierDetector`.

| Detector | Variables | Trigger threshold | Configuration rationale |
|---|---|---:|---|
| Nigrini first-digit MAD | `PAY_AMT1` through `PAY_AMT6` | $\mathrm{MAD}>0.015$ | These are transaction payment magnitudes eligible for a diagnostic first-digit comparison. This is diagnostic only and does not imply that Benford behavior is guaranteed. |
| Normalized Wasserstein distance | `LIMIT_BAL`, `AGE`, `BILL_AMT1`, `PAY_AMT1` | $>0.25$ | Covers credit capacity, demographics, billed balance, and payment amount using the clean training reference. |
| ECOD multivariate outlier rate | `LIMIT_BAL`, `AGE`, `BILL_AMT1`, `BILL_AMT2`, `PAY_AMT1`, `PAY_AMT2` | $>0.10$ | Reviews joint atypicality across credit capacity, age, adjacent billed balances, and adjacent payments. |

`LIMIT_BAL` is excluded from Benford analysis because credit limits are
assigned in discrete tiers rather than arising as unconstrained continuous
magnitudes. `BILL_AMT1..BILL_AMT6` are excluded because billed balances may be
negative (credit balances) as well as positive. The `PAY_AMT` variables are
selected as payment magnitudes, and the detector itself considers only finite,
strictly positive values. Benford results remain non-blocking diagnostics.

## 5. Conditional fairness audit attributes

The protected/grouping attributes selected for subsequent fairness
auditing are `SEX` and `EDUCATION`. Demographic parity will use model
predictions grouped by each attribute. Equalized odds will be computed
post hoc only when true labels are available. No classifier is trained in this
specification step, so no fairness metric is calculated in the clean
baseline below.

## 6. Clean training baseline before corruption

The following values were computed on the clean `train_df` from the fixed
80/20 stratified split, using the rules and alert configuration above.
No corruption generator or classifier was run.

### 6.1 Partition and normative results

| Quantity | Clean training baseline |
|---|---:|
| Training rows | 24,000 |
| Held-out test rows | 6,000 |
| Training `DEFAULT = 0` | 18,691 |
| Training `DEFAULT = 1` | 5,309 |
| Test `DEFAULT = 0` | 4,673 |
| Test `DEFAULT = 1` | 1,327 |
| Quarantined training rows | 0 |
| $Q$ | 0.0 |
| $NCS$ | 0.9890764935790061 |

| Applicable soft rule | $p_k$ |
|---|---:|
| `soft_documented_education` | 0.9879583333333334 |
| `soft_documented_marriage` | 0.9980416666666667 |
| `soft_utilization_ceiling` | 0.9946666666666667 |
| `soft_payment_status_consistency` | 0.9690582542341336 |
| `soft_delinquency_progression` | 1.0 |

### 6.2 Diagnostic alerts on the clean training reference

| Metric | Value | Triggered |
|---|---:|---|
| `PAY_AMT1` first-digit MAD | 0.01871060292875728 | Yes |
| `PAY_AMT2` first-digit MAD | 0.02058794033789553 | Yes |
| `PAY_AMT3` first-digit MAD | 0.01724527017737558 | Yes |
| `PAY_AMT4` first-digit MAD | 0.011435406665061787 | No |
| `PAY_AMT5` first-digit MAD | 0.012524780753334831 | No |
| `PAY_AMT6` first-digit MAD | 0.012777352620003053 | No |
| `LIMIT_BAL` normalized Wasserstein distance | 0.0 | No |
| `AGE` normalized Wasserstein distance | 0.0 | No |
| `BILL_AMT1` normalized Wasserstein distance | 0.0 | No |
| `PAY_AMT1` normalized Wasserstein distance | 0.0 | No |
| ECOD outlier rate | 0.05 | No |

> **Note on Benford trigger mode:** The table above reflects the default fixed
> Nigrini threshold (`MAD > 0.015`), under which `PAY_AMT1`--`3` trigger `Yes`
> on the clean training data. The benchmark runner
> (`experiments/run_taiwan_credit_benchmark.py`) opts into the exploratory
> relative mode (`use_relative_benford=True`, `delta_mad > 0.005`), so
> `data/processed/summary_metrics.json` records `is_triggered: false` for all
> six columns on the same clean baseline (`delta_mad = 0.0` by construction).

Wasserstein distances are zero because the evaluated training partition is
also the reference distribution. ECOD's 5% in-sample rate reflects its configured
`contamination = 0.05` setting and must not be interpreted as evidence that
5% of the clean training records are erroneous. All statistical alerts remain
separate from deterministic violations, quarantine, and NCS.
