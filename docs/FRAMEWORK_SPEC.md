# Normative Data Analytics Framework Specification

## 1. Definition and Analytical Position

**Normative Data Analytics** is a transversal control, validation, and auditing layer that evaluates whether any structured data artifact $X$, including raw inputs, transformed variables, predictions, or model decisions $\hat Y$, satisfies an explicit set of structural, logical, and statistical constraints $\mathcal R$.

Mathematically, normative analysis is expressed by the operator:

$$
\Phi(X,\mathcal R) \rightarrow (Q,NCS,\mathcal V,\mathcal A)
$$

The result components are:

- $X$: Structured data artifact under evaluation.
- $\mathcal R$: Formal normative constraint space.
- $Q \in [0,1] \cup \{\mathrm{NaN}\}$: Record-level quarantine (veto) rate.
- $NCS \in [0,1] \cup \{\mathrm{NaN}\}$: Normative Compliance Score.
- $\mathcal V$: Traceable audit record of deterministic violations.
- $\mathcal A$: Decoupled diagnostic channel for non-blocking statistical alerts.

### Conceptual differentiation

Normative analytics operates continuously across ingestion, training, and decision lifecycles. It asks whether data and outputs comply with currently effective rules. It differs from descriptive, diagnostic, predictive, and prescriptive analytics, which extract patterns or recommendations from data. It also differs from classical normative decision theory, which prescribes rational choices under expected utility rather than empirically auditing conformity to explicit constraints.

Declarative validators such as Pandera and Great Expectations primarily assert technical schema properties. This framework extends declarative validation by separating batch rejection, record-level quarantine, weighted conformity, and diagnostic statistical alerts, and by establishing an empirical relationship between $Q$, $NCS$, and downstream predictive degradation.

## 2. Formal Restriction Architecture

The restriction space is partitioned into three disjoint hierarchical levels:

$$
\mathcal R = R_{\text{schema}} \cup R_{\text{hard}} \cup R_{\text{soft}}
$$

| Level | Evaluation Unit | Nature | Operational Effect |
|---|---|---|---|
| $R_{\text{schema}}$ | Entire batch | Attribute presence, data types, and basic structural integrity | Immediate batch rejection; evaluation stops |
| $R_{\text{hard}}$ | Individual record $i$ | Non-negotiable logical, physical, or legal invariants | Record quarantine, $q_i=1$ |
| $R_{\text{soft}}$ | Applicable record $i \in U$ | Operational thresholds and gradable business quality rules | Weighted $NCS$ penalty; no record blocking |

## 3. Veto, Quarantine, and NCS Semantics

### 3.1 Batch rejection and quarantine

If any $R_{\text{schema}}$ rule fails, the batch is rejected immediately. $R_{\text{hard}}$, $R_{\text{soft}}$, and $\mathcal A$ are not evaluated. Both $Q$ and $NCS$ are undefined ($\mathrm{NaN}$), and $\mathcal V$ records schema violations only.

If $R_{\text{schema}}$ passes but the batch contains $N=0$ records, $Q$ and $NCS$ are undefined ($\mathrm{NaN}$), and $\mathcal A$ is empty to prevent division by zero.

For an accepted batch with $N>0$, every record $i$ receives:

$$
q_i =
\begin{cases}
1 & \text{if record } i \text{ violates at least one } R_{\text{hard}}\text{ rule} \\
0 & \text{otherwise}
\end{cases}
$$

The batch quarantine rate is:

$$
Q=\frac{1}{N}\sum_{i=1}^{N}q_i \in [0,1]
$$

### 3.2 Normative Compliance Score

The surviving-record subset is:

$$
U=\{i\in\{1,\ldots,N\}\mid q_i=0\}
$$

For every soft rule $k\in R_{\text{soft}}$ and surviving record $i\in U$:

- $a_{i,k}\in\{0,1\}$ indicates whether rule $k$ applies to record $i$.
- $c_{i,k}\in\{0,1\}$ indicates whether record $i$ satisfies rule $k$.

**Null-value semantics:** Boolean masks returned by rule predicates may use nullable pandas `boolean` dtype (`pd.BooleanDtype`). Any missing (`pd.NA` / `NaN`) entry is deterministically coerced to `False` in both `engine.evaluate(...)` and `metrics.rule_redundancy_matrix(...)`:
- In an **applicability mask**, null means *not applicable* ($a_{i,k}=0$).
- In a **compliance mask** (hard or soft), null means *non-compliant* ($c_{i,k}=0$, triggering quarantine for hard rules or penalizing $p_k$ for applicable soft rules).
Non-boolean dtypes (e.g., `int`, `float`, `object`) and misaligned indices continue to raise `ValueError`.

The set of applicable soft rules is:

$$
K_{\text{app}}
=
\left\{
k\in R_{\text{soft}}:
\sum_{i\in U}a_{i,k}>0
\right\}
$$

For each applicable rule:

$$
p_k=
\frac{\sum_{i\in U}a_{i,k}c_{i,k}}
{\sum_{i\in U}a_{i,k}}
\in[0,1]
$$

Given severity weights $w_k>0$, the score is:

$$
NCS=
\frac{\sum_{k\in K_{\text{app}}}w_k p_k}
{\sum_{k\in K_{\text{app}}}w_k}
\in[0,1]
$$

$NCS$ is strictly undefined (`NaN`, never $0.0$) if:

1. The batch is rejected by $R_{\text{schema}}$.
2. The batch is empty.
3. Every record is quarantined ($Q=1.0$, hence $U=\emptyset$).
4. No soft rule applies to surviving records ($K_{\text{app}}=\emptyset$).

Whenever both values are defined, normative results are reported as the ordered pair $(Q,NCS)$. This prevents a high score over few survivors from masking a high quarantine rate.

## 4. Decoupled Statistical Alert Channel

A statistical deviation or outlier is not itself a deterministic violation. Therefore, $\mathcal A$ is independent of $\mathcal V$, does not modify $NCS$, and may contain diagnostic findings only.

### Evaluation population

$\mathcal A$ is not run after schema failure, for an empty batch, or when $U=\emptyset$ ($Q=1.0$). Otherwise, it evaluates exclusively the surviving subset $U$, preventing hard-rule outliers from saturating statistical detectors.

### Diagnostic components

1. **Nigrini MAD for the first-digit law:** Applied only to continuous magnitude variables for which Benford-like behavior is theoretically expected, excluding fixed prices or capped amounts. Standard Nigrini thresholds apply: $<0.006$ close conformity, $0.006$--$0.012$ acceptable conformity, $0.012$--$0.015$ marginal conformity, and $>0.015$ nonconformity.
2. **Normalized Wasserstein distance:** Measures continuous distribution drift between `U` and a clean reference baseline $X_{\text{ref}}$. Normalization uses the deterministic reference interquartile range:
   $$
   d_{\text{norm}}=\frac{d}{\mathrm{IQR}_{\text{ref}}}
   $$
   If $\mathrm{IQR}_{\text{ref}}=0$, fall back to $\mathrm{std}_{\text{ref}}$. The distance is `NaN` if the reference variable is constant.
3. **ECOD:** A parameter-free, multivariate empirical-cumulative-distribution outlier detector that produces joint anomalous observations as review alerts.

## 5. Conditional Algorithmic-Fairness Audit

When artifact $X$ contains model predictions $\hat Y$ segmented by protected attributes:

- **Demographic Parity** is evaluated using only $\hat Y$ across groups.
- **Equalized Odds** is evaluated post hoc and only when true labels $Y$ are available.
- The two criteria are audited separately. They are not required to hold simultaneously, consistent with known impossibility results when base rates differ across groups.

## 6. Stability, Redundancy, and Falsifiable Hypotheses

### 6.1 Stability and redundancy

- **Ordering stability:** Evaluate Spearman rank correlation $\rho$ across $M=30$ diverse batches under multiplicative weight perturbations:
  $$
  w'_k=w_k(1+\epsilon_k),\qquad
  \epsilon_k\sim\mathcal U(-0.25,+0.25)
  $$
  over $B=500$ Monte Carlo draws, reporting the median and fifth percentile.
- **Redundancy detection:** Audit the pairwise correlation matrix between binary rule-compliance vectors. High correlation suggests overlap for expert review and does not automatically remove rules.

### 6.2 Central hypotheses

1. **H1, predictive value of weighting:** Across $M=30$ corrupted batches, the weighted pair $(Q,NCS)$ predicts degradation in predictive performance ($\Delta\text{PR-AUC}$ and $\Delta F_1$ on a clean test set) with a greater partial Spearman correlation, controlling for $Q$, than $(Q,P_{\text{unweighted}})$.
2. **H2, degradation and recovery:** Training on corrupted data in Scenario B degrades clean-test metrics significantly relative to clean-baseline Scenario A. Filtering through $R_{\text{hard}}$ in Scenario C recovers a substantial fraction of lost performance without disproportionately discarding positive-class cases ($Y=1$).
3. **H3, ranking robustness:** The $NCS$-induced risk ranking retains a median Spearman correlation $\rho>0.85$ under multiplicative perturbations of $\pm25\%$ in weights $w_k$.

## 7. Methodological Safeguards

Every empirical validation of this framework must satisfy five controls:

1. **Version-controlled specification:** Define $\mathcal R$ and $w_k$ under version control separately from synthetic corruption generators.
2. **Pre-corruption partition:** Separate the clean test set $D_{\text{test}}$ before injecting failures.
3. **Software verification oracle:** Use Pandera only in development tests to verify exact deterministic-rule execution.
4. **Unmodeled blind-spot injection:** Include controlled failures outside $\mathcal R$ to measure coverage honestly.
5. **Stratified, multi-seed auditing:** Report quarantine rates stratified by class ($Y=0$ versus $Y=1$) and execute all experiments over 10 random seeds, reporting mean and standard deviation.
