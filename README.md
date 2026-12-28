<div align="center">

![Normative Data Analytics Banner](paper/figures/repo_banner.png)

# Normative Data Analytics

**A Cross-Cutting Control & Auditing Layer for Data Integrity, Quarantine (Q), Weighted Compliance (NCS), and Model Governance.**

<p>
  <a href="https://orcid.org/0009-0007-5506-0763"><img src="https://img.shields.io/badge/ORCID-0009--0007--5506--0763-A6CE39?logo=orcid&logoColor=white" alt="ORCID"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache%202.0-38BDF8" alt="Code License"></a>
  <a href="paper/LICENSE-PAPER.md"><img src="https://img.shields.io/badge/Paper%20License-CC%20BY--NC--ND%204.0-10B981" alt="Paper License"></a>
  <a href="https://doi.org/10.5281/zenodo.25704908"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25704908.svg" alt="DOI"></a>
  <a href="https://github.com/cristopv-dev/normative-data-analytics/actions/workflows/ci.yml"><img src="https://github.com/cristopv-dev/normative-data-analytics/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<p>
  <a href="https://github.com/cristopv-dev/normative-data-analytics/releases/tag/v1.1.1">Paper (PDF Release)</a> ·
  <a href="paper/main.tex">Paper (LaTeX)</a> ·
  <a href="docs/FRAMEWORK_SPEC.md">Theoretical Spec</a> ·
  <a href="docs/CASE_STUDY_01_SPEC.md">Case Study 01</a> ·
  <a href="#installation-and-reproduction">Quickstart</a> ·
  <a href="#license--citation">Citation</a>
</p>

</div>

Normative Data Analytics is a Python framework that audits structured datasets and model outputs against explicit schema, hard, and soft rules before or alongside machine-learning pipelines. Rather than collapsing data quality into a single pass/fail flag, it separates batch rejection, record-level quarantine ($Q$), weighted soft-rule compliance ($\mathrm{NCS}$), traceable violations ($\mathcal{V}$), and a decoupled statistical alert channel ($\mathcal{A}$).

$$
\Phi(X, \mathcal{R}) \longrightarrow (Q, \mathrm{NCS}, \mathcal{V}, \mathcal{A})
$$

$$
Q=\frac{1}{N}\sum_{i=1}^{N}q_i
\qquad\qquad
\mathrm{NCS}=
\frac{\sum_{k\in K_{\mathrm{app}}}w_kp_k}
{\sum_{k\in K_{\mathrm{app}}}w_k}
$$

## Executive Summary of Findings (`v1.1.1`)

| Hypothesis | Verdict | Key Evidence (Taiwan Credit, OpenML 42477, $N = 30{,}000$) |
|---|---|---|
| **H1:** NCS predicts degradation better than unweighted mean | **Not supported (no weighting advantage)** | 95% bootstrap CI for $\rho_{\text{NCS}} - \rho_{\text{unweighted}}$: $[-0.081, 0.045]$ ($\Delta F_1$), $[-0.143, 0.059]$ ($\Delta$PR-AUC). Controlling for both $Q$ and `soft_high_rate`: $\rho = -0.138$ ($p = 0.48$) for $\Delta F_1$ and $\rho = 0.114$ ($p = 0.56$) for $\Delta$PR-AUC. |
| **H2:** Hard quarantine recovers predictive performance | **Not supported** | Filtering $R_{\text{hard}}$ failures (Scenario C) did **not** recover above corrupted Scenario B in either `HistGradientBoosting` ($F_1$: $0.452 \to 0.450$, paired $t$-test $p=0.41$; PR-AUC $p=0.26$) or `LogisticRegression` ($F_1$: $0.241 \to 0.236$, $p=0.007$; PR-AUC $p<0.001$; ROC-AUC $p=0.038$). |
| **H3:** Weighted NCS ranking is stable | **Confirmed locally, sensitive under Dirichlet** | Local $\pm 25\%$ perturbation: median $\rho = 1.000$, P5 $= 0.9996$. Dirichlet($\mathbf{1}_K$) stress test: median $\rho = 0.975$, P5 $= 0.702$. |

## Quickstart

```python
import pandas as pd
from normative_analytics.engine import evaluate
from normative_analytics.benchmarks.taiwan_credit import (
    build_taiwan_credit_ruleset,
    build_taiwan_credit_alert_detectors,
    load_taiwan_credit,
)

train_df, test_df = load_taiwan_credit()
ruleset = build_taiwan_credit_ruleset()
detectors = build_taiwan_credit_alert_detectors(reference_df=train_df)

result = evaluate(test_df, ruleset, detectors)
print(f"rejected={result.rejected}, Q={result.q:.3f}, NCS={result.ncs:.3f}")
```

## Operator Flow

```mermaid
flowchart LR
    X["Input artifact X"] --> S{"R_schema passes?"}
    R["Rule catalog R"] --> S
    S -- "No: reject batch" --> V1["Schema violations V"]
    S -- "Yes" --> H["Evaluate R_hard per record"]
    H --> Q["Quarantine hard-rule failures; compute Q"]
    Q --> U["Surviving population U"]
    U --> SOFT["Evaluate applicable R_soft rules"]
    SOFT --> NCS["Weighted NCS over applicable rules"]
    U --> ALERT["Independent diagnostic channel A"]
    V1 --> OUT["Report Q, NCS, V, A"]
    NCS --> OUT
    ALERT --> OUT
    Q --> OUT
```

## Taiwan Credit Default Case Study

The case study uses OpenML dataset 42477 (30,000 records), split stratified 80/20 before corruption (24,000 training and 6,000 clean test records). The clean training baseline has $Q = 0.000$ and $\mathrm{NCS} = 0.989$.

### H1: Partial Spearman Association (30 Factorial Batches)

| Degradation outcome | Measure / Control | Partial $\rho$ | $p$-value |
|---|---|---:|---:|
| $\Delta F_1$ | Weighted NCS (ctrl $Q$) | -0.736 | <0.001 |
| $\Delta F_1$ | Unweighted mean (ctrl $Q$) | -0.729 | <0.001 |
| $\Delta F_1$ | Weighted NCS (ctrl `soft_high_rate`) | -0.323 | 0.087 |
| $\Delta F_1$ | Weighted NCS (ctrl $Q$ and `soft_high_rate`, df=26) | -0.138 | 0.482 |
| $\Delta$ PR-AUC | Weighted NCS (ctrl $Q$) | -0.200 | 0.299 |
| $\Delta$ PR-AUC | Unweighted mean (ctrl $Q$) | -0.167 | 0.387 |
| $\Delta$ PR-AUC | Weighted NCS (ctrl $Q$ and `soft_high_rate`, df=26) | 0.114 | 0.562 |

### H2: A/B/C Predictive Performance (10 Seeds, Mean ± SD)

| Model | Scenario | PR-AUC | ROC-AUC | F1 (0.5) |
|---|---|---:|---:|---:|
| HistGradientBoosting | A: Clean | 0.551 ± 0.002 | 0.777 ± 0.001 | 0.468 ± 0.005 |
| HistGradientBoosting | B: Corrupted | 0.549 ± 0.003 | 0.774 ± 0.001 | 0.452 ± 0.004 |
| HistGradientBoosting | C: Quarantine filtered | 0.548 ± 0.003 | 0.773 ± 0.003 | 0.450 ± 0.005 |
| LogisticRegression (post-hoc) | A: Clean | 0.494 ± 0.000 | 0.708 ± 0.000 | 0.355 ± 0.000 |
| LogisticRegression (post-hoc) | B: Corrupted | 0.474 ± 0.001 | 0.696 ± 0.001 | 0.241 ± 0.006 |
| LogisticRegression (post-hoc) | C: Quarantine filtered | 0.471 ± 0.002 | 0.696 ± 0.001 | 0.236 ± 0.003 |

### Fairness (`EDUCATION`) and Statistical Alert Limitations

- **`EDUCATION` (original codes):** Across 10 seeds (HGB), `DP` is `0.149 ± 0.003` (A), `0.136 ± 0.003` (B), and `0.137 ± 0.004` (C); **`EO` is undefined (`null`)** because group `EDUCATION = 0` has $n = 2$ and $0$ actual positives ($Y = 1$) in `test_df`.
- **`EDUCATION` (post-hoc / exploratory analyses, 10 seeds):** Grouping `{0, 4, 5, 6}` into `"other"` ($n = 82$, 5 positives) yields `DP` of `0.132 ± 0.014` (A), `0.092 ± 0.021` (B), and `0.093 ± 0.015` (C), and `EO` of `0.341 ± 0.094` (A), `0.302 ± 0.105` (B), and `0.259 ± 0.106` (C). Restricting `DP` to the three large groups `{1, 2, 3}` yields **`0.063 ± 0.003` (A)**, **`0.057 ± 0.002` (B)**, and **`0.057 ± 0.005` (C)** — all below `0.10`. Thus, the grouped gap is driven by `"other"`, and `EO` is **inconclusive** (each positive case shifts TPR by 20 percentage points). Differences in `DP` across A, B, and C are reported descriptively and do **not** imply fairness improvement.
- **Benford (both criteria, 30 batches):** Fixed `MAD > 0.015` (default protocol) triggers `29/30` on `PAY_AMT1` and `30/30` on `PAY_AMT2` and `PAY_AMT3` (`0/30` on `PAY_AMT4..6`). The **exploratory** opt-in relative calibration `delta_mad > 0.005` triggers **`0/30`** on all six columns. The threshold `0.005` is a **heuristic** choice and did **not** detect the corruption injected into `PAY_AMT1`; it is reported as a limitation and is not tuned post-hoc.

## Figures

| Figure | Preview |
|---|---|
| H1: NCS and predictive degradation | ![NCS versus degradation](paper/figures/fig1_h1_ncs_vs_degradation.png) |
| H2: Paired per-seed differences vs Clean A | ![A/B/C paired comparison](paper/figures/fig2_h2_abc_comparison.png) |
| H3: Monte Carlo stability and 4×4 rule redundancy | ![Monte Carlo stability and redundancy](paper/figures/fig3_h3_monte_carlo_stability.png) |

Vector PDF versions are in [`paper/figures/`](paper/figures/). Pre-computed tables are in [`data/processed/`](data/processed/).

## Installation and Reproduction

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -m "not integration"
uv run python experiments/run_taiwan_credit_benchmark.py
uv run python experiments/run_model_family_comparison.py
uv run python experiments/run_education_sensitivity.py
uv run python experiments/generate_figures.py
```

## Project Documentation

- [Formal framework specification](docs/FRAMEWORK_SPEC.md)
- [Taiwan case-study specification](docs/CASE_STUDY_01_SPEC.md)
- [Academic manuscript](paper/main.tex)

## License & Citation

This repository uses a **dual-licensing model**:

- **Source code, scripts, and tests** are licensed under the **Apache License 2.0**; see [`LICENSE`](LICENSE).
- **Manuscript and documentation (`paper/` and `docs/`)** — including text, equations, tables, and figures — are licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**; see [`paper/LICENSE-PAPER.md`](paper/LICENSE-PAPER.md).

Citation metadata (including ORCID [`0009-0007-5506-0763`](https://orcid.org/0009-0007-5506-0763)) is provided in [`CITATION.cff`](CITATION.cff).
