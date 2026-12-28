<div align="center">

![Normative Data Analytics Banner](paper/figures/repo_banner.png)

# Normative Data Analytics

**A reproducible framework for auditing whether structured data and model outputs satisfy explicit schema, logical, and statistical constraints.**

<p>
  <a href="https://orcid.org/0009-0007-5506-0763"><img src="https://img.shields.io/badge/ORCID-0009--0007--5506--0763-A6CE39?logo=orcid&logoColor=white" alt="ORCID"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache%202.0-38BDF8" alt="Code License"></a>
  <a href="paper/LICENSE-PAPER.md"><img src="https://img.shields.io/badge/Paper%20License-CC%20BY--NC--ND%204.0-10B981" alt="Paper License"></a>
  <a href="https://doi.org/10.5281/zenodo.25704908"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25704908.svg" alt="DOI"></a>
  <img src="https://img.shields.io/badge/Tests-passing-10B981" alt="Tests">
  <img src="https://img.shields.io/badge/Type%20Checking-mypy%20strict-38BDF8" alt="Type Checking">
</p>

<p>
  <a href="paper/main.tex">Paper (LaTeX)</a> ·
  <a href="docs/FRAMEWORK_SPEC.md">Theoretical Spec</a> ·
  <a href="docs/CASE_STUDY_01_SPEC.md">Case Study 01</a> ·
  <a href="#installation-and-reproduction">Quickstart</a> ·
  <a href="#license--citation">Citation</a>
</p>

</div>

The operator

$$
\Phi(X, \mathcal{R}) \longrightarrow (Q, \mathrm{NCS}, \mathcal{V}, \mathcal{A})
$$

$$
Q=\frac{1}{N}\sum_{i=1}^{N}q_i
$$

$$
\mathrm{NCS}=
\frac{\sum_{k\in K_{\mathrm{app}}}w_kp_k}
{\sum_{k\in K_{\mathrm{app}}}w_k}
$$

reports hard-rule quarantine $Q$, a weighted Normative Compliance Score (NCS),
traceable deterministic violations $\mathcal{V}$, and a separate,
non-blocking statistical alert channel $\mathcal{A}$. Schema failure rejects
the batch; hard violations quarantine records; soft-rule failures reduce $NCS$.
Statistical alerts never alter deterministic results.

## Operator flow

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

## Taiwan Credit Default case study

The frozen case study uses OpenML dataset 42477 (30,000 records), split
stratified 80/20 before corruption (24,000 training and 6,000 clean test
records). All detectors are referenced to the clean training partition. The
test partition is never corrupted. The clean training baseline has $Q=0$
and $\mathrm{NCS}=0.9890764935790061$.

### H1: partial Spearman association across 30 corruption batches

Predictive degradation is defined as clean-test metric minus corrupted-model
metric; positive values therefore indicate a larger performance drop. Partial
Spearman correlations control for quarantine rate $Q$.

| Degradation outcome | Compliance measure | Partial $\rho$ | $p$-value |
|---|---|---:|---:|
| $\Delta F_1$ | Weighted $NCS$ | -0.735891823 | 0.000005384 |
| $\Delta F_1$ | Unweighted rule mean | -0.729212995 | 0.000007219 |
| $\Delta\text{PR-AUC}$ | Weighted $NCS$ | -0.199774814 | 0.298796239 |
| $\Delta\text{PR-AUC}$ | Unweighted rule mean | -0.166788422 | 0.387173338 |

The association with $\Delta F_1$ is statistically significant under the
reported test; the $\Delta\text{PR-AUC}$ associations are not.

### H2: A/B/C predictive performance

Values are mean $\pm$ sample standard deviation over 10 seeds. PR-AUC is
average precision; F1 uses a $0.5$ classification threshold. Test data is the
same clean hold-out partition for every scenario and model.

| Model | Scenario | PR-AUC | ROC-AUC | F1 |
|---|---|---:|---:|---:|
| HistGradientBoosting | A: Clean | 0.551020 $\pm$ 0.002378 | 0.776940 $\pm$ 0.000985 | 0.467846 $\pm$ 0.004624 |
| HistGradientBoosting | B: Corrupted | 0.549197 $\pm$ 0.002512 | 0.774083 $\pm$ 0.001342 | 0.452443 $\pm$ 0.004411 |
| HistGradientBoosting | C: Quarantine filtered | 0.547754 $\pm$ 0.003418 | 0.772807 $\pm$ 0.002634 | 0.450381 $\pm$ 0.005499 |
| LogisticRegression (post-hoc) | A: Clean | 0.493901 $\pm$ 0.000000 | 0.707636 $\pm$ 0.000000 | 0.355307 $\pm$ 0.000000 |
| LogisticRegression (post-hoc) | B: Corrupted | 0.473705 $\pm$ 0.001240 | 0.696092 $\pm$ 0.000757 | 0.240733 $\pm$ 0.005524 |
| LogisticRegression (post-hoc) | C: Quarantine filtered | 0.470897 $\pm$ 0.002021 | 0.695675 $\pm$ 0.001124 | 0.236487 $\pm$ 0.002772 |

The fixed A/B/C corruption configuration yields $Q=0.1$. Across seeds,
$Q_{Y=0}=0.100016\pm0.000689$ and
$Q_{Y=1}=0.099943\pm0.002426$. Quarantining hard-rule violations alone did
not recover performance: scenario C remained below B for both model families.
This result motivates reporting $(Q,\mathrm{NCS})$ together; $Q$ does not
measure residual soft-rule violations or corruption outside the rule catalog.

### H3: weight sensitivity

Across 500 multiplicative weight perturbations with $\delta=0.25$ and
seed 42, Spearman ranking correlations against the base $NCS$ ranking had
median 1.000000, fifth percentile 0.999555, minimum 0.998665, and mean
0.999878.

## Figures

| Figure | Preview |
|---|---|
| H1: NCS and predictive degradation | ![NCS versus degradation](paper/figures/fig1_h1_ncs_vs_degradation.png) |
| H2: A/B/C model-family comparison | ![A/B/C model-family comparison](paper/figures/fig2_h2_abc_comparison.png) |
| H3: Monte Carlo stability and rule redundancy | ![Monte Carlo stability and redundancy](paper/figures/fig3_h3_monte_carlo_stability.png) |

Vector PDF versions are in [`paper/figures/`](paper/figures/). Experimental
tables are stored in [`data/processed/`](data/processed/), including the
30-batch results, 10-seed results, model-family comparison, summary metrics,
and rule redundancy matrix.

## Installation and reproduction

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
make test
uv run python experiments/run_taiwan_credit_benchmark.py
```

The OpenML loader uses `data/raw/` as its local cache. The test partition is
split before corruption and remains clean. To reproduce the exploratory
model-family comparison and publication figures:

```bash
uv run python experiments/run_model_family_comparison.py
uv run python experiments/generate_figures.py
```

The model-family comparison is post-hoc and does not replace the
pre-registered HistGradientBoosting benchmark or its specification.

## Project documentation

- [Formal framework specification](docs/FRAMEWORK_SPEC.md)
- [Taiwan case-study preregistration](docs/CASE_STUDY_01_SPEC.md)
- [Academic manuscript](paper/main.tex)

## License & Citation

This repository uses a **dual-licensing model**:

- **Source code, scripts, and tests** are licensed under the **Apache License 2.0**; see [`LICENSE`](LICENSE).
- **Manuscript and documentation (`paper/` and `docs/`)** — including text, equations, tables, and figures — are licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**; see [`paper/LICENSE-PAPER.md`](paper/LICENSE-PAPER.md).

Citation metadata (including ORCID [`0009-0007-5506-0763`](https://orcid.org/0009-0007-5506-0763)) is provided in [`CITATION.cff`](CITATION.cff).
