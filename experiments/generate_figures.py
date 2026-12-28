"""Generate publication-quality figures from the saved benchmark artifacts."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from normative_analytics.benchmarks.taiwan_credit import (
    build_taiwan_credit_ruleset,
)
from normative_analytics.metrics import partial_spearman_correlation

_RESULTS_DIR = Path("data/processed")
_FIGURES_DIR = Path("paper/figures")
_SCENARIO_ORDER = (
    "A_clean_baseline",
    "B_corrupted_unfiltered",
    "C_quarantine_filtered",
)
_SCENARIO_LABELS = ("A: Clean", "B: Corrupted", "C: Filtered")
_FAMILY_ORDER = ("HistGradientBoosting", "LogisticRegression")
_FAMILY_LABELS = ("HistGradientBoosting", "LogisticRegression")


def _read_required_csv(file_name: str) -> pd.DataFrame:
    path = _RESULTS_DIR / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark artifact does not exist: {path}")
    return pd.read_csv(path)


def _save_figure(figure: Any, stem: str) -> None:
    _FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(_FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(
        _FIGURES_DIR / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def _generate_h1_figure(batch_results: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(13.2, 5.3))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 0.045),
        wspace=0.32,
    )
    axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]))
    plots = (
        ("delta_f1", r"$\Delta F_1$"),
        ("delta_pr_auc", r"$\Delta$ PR-AUC"),
    )
    scatter: Any = None
    for axis, (metric, label) in zip(axes, plots, strict=True):
        rho, _ = partial_spearman_correlation(
            batch_results["ncs"].tolist(),
            batch_results[metric].tolist(),
            batch_results["q"].tolist(),
        )
        scatter = axis.scatter(
            batch_results["ncs"],
            batch_results[metric],
            c=batch_results["q"],
            cmap="viridis",
            edgecolors="black",
            linewidths=0.35,
            s=44,
        )
        axis.set_xlabel("Normative Compliance Score (NCS)")
        axis.set_ylabel(
            f"{label} = clean − corrupt\n"
            "(positive values indicate greater performance drop)"
        )
        axis.set_title(f"{label} by NCS (partial Spearman ρ = {rho:.3f})")
        axis.grid(alpha=0.25)

    if scatter is None:
        raise RuntimeError("H1 scatter plots were not created")
    colorbar = fig.colorbar(scatter, cax=fig.add_subplot(grid[0, 2]))
    colorbar.set_label("Quarantine rate Q (controlled for in partial ρ)")
    fig.suptitle(
        "H1: NCS versus predictive degradation across 30 batches\n"
        "Δmetric = clean − corrupt; negative partial ρ means lower NCS "
        "tracks greater degradation",
        fontsize=12,
    )
    fig.subplots_adjust(top=0.79, bottom=0.23)
    fig.text(
        0.5,
        0.055,
        "Point color encodes Q; reported partial Spearman correlations control for Q.",
        ha="center",
        fontsize=9,
    )
    _save_figure(fig, "fig1_h1_ncs_vs_degradation")


def _generate_h2_figure(family_results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    family_colors = ("#276FBF", "#F28E2B")
    metric_specs = (
        ("pr_auc", "PR-AUC"),
        ("f1", "F1 at threshold 0.5"),
    )
    x_positions = np.arange(len(_SCENARIO_ORDER), dtype=np.float64)
    bar_width = 0.34

    for axis, (metric, label) in zip(axes, metric_specs, strict=True):
        for family_index, (family, family_label) in enumerate(
            zip(_FAMILY_ORDER, _FAMILY_LABELS, strict=True)
        ):
            means: list[float] = []
            standard_deviations: list[float] = []
            for scenario in _SCENARIO_ORDER:
                values = family_results.loc[
                    (family_results["model_family"] == family)
                    & (family_results["scenario"] == scenario),
                    metric,
                ]
                if len(values) != 10:
                    raise ValueError(
                        f"Expected 10 seeds for {family}/{scenario}, got {len(values)}"
                    )
                means.append(float(values.mean()))
                standard_deviations.append(float(values.std(ddof=1)))
            offset = (family_index - 0.5) * bar_width
            axis.bar(
                x_positions + offset,
                means,
                width=bar_width,
                yerr=standard_deviations,
                capsize=3,
                color=family_colors[family_index],
                label=family_label,
                edgecolor="black",
                linewidth=0.45,
            )
        axis.set_xticks(x_positions, _SCENARIO_LABELS)
        axis.set_ylabel(label)
        axis.set_title(f"{label}: mean ± SD across 10 seeds")
        axis.grid(axis="y", alpha=0.25)

    fig.suptitle("H2: A/B/C predictive performance by model family", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.82))
    _save_figure(fig, "fig2_h2_abc_comparison")


def _weighted_score(
    compliance: dict[str, float],
    weights: dict[str, float],
) -> float:
    applicable_names = tuple(compliance)
    if not applicable_names:
        return float(np.nan)
    scores = np.asarray(
        [compliance[name] for name in applicable_names],
        dtype=np.float64,
    )
    applicable_weights = np.asarray(
        [weights[name] for name in applicable_names],
        dtype=np.float64,
    )
    return float(np.average(scores, weights=applicable_weights))


def _recompute_weight_correlations(
    batch_results: pd.DataFrame,
) -> np.ndarray:
    """Recreate all 500 seeded Spearman weight perturbation correlations."""
    ruleset = build_taiwan_credit_ruleset()
    weights = {rule.name: rule.weight for rule in ruleset.soft_rules}
    ordered_batches = batch_results.sort_values("batch_id")
    compliances: list[dict[str, float]] = [
        json.loads(str(value))
        for value in ordered_batches["rule_compliance"]
    ]
    base_scores = np.asarray(
        [_weighted_score(compliance, weights) for compliance in compliances],
        dtype=np.float64,
    )
    if not np.allclose(
        base_scores,
        ordered_batches["ncs"].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Stored NCS values do not match the frozen base weights")

    names = tuple(weights)
    base_weight_values = np.asarray(
        [weights[name] for name in names],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42)
    correlations: list[float] = []
    for perturbations in rng.uniform(-0.25, 0.25, size=(500, len(names))):
        perturbed_weights = {
            name: float(weight * (1.0 + perturbation))
            for name, weight, perturbation in zip(
                names,
                base_weight_values,
                perturbations,
                strict=True,
            )
        }
        perturbed_scores = np.asarray(
            [
                _weighted_score(compliance, perturbed_weights)
                for compliance in compliances
            ],
            dtype=np.float64,
        )
        if np.ptp(perturbed_scores) == 0.0:
            correlations.append(float(np.nan))
        else:
            correlations.append(
                float(spearmanr(base_scores, perturbed_scores).statistic)
            )
    return np.asarray(correlations, dtype=np.float64)


def _generate_h3_figure(
    batch_results: pd.DataFrame,
    redundancy: pd.DataFrame,
) -> None:
    correlations = _recompute_weight_correlations(batch_results)
    finite_correlations = correlations[np.isfinite(correlations)]
    if finite_correlations.size == 0:
        raise ValueError("No valid weight-perturbation correlations were produced")
    median_rho = float(np.nanmedian(finite_correlations))
    percentile_5 = float(np.nanpercentile(finite_correlations, 5))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.5, 7.0),
        gridspec_kw={"width_ratios": [0.85, 1.65]},
    )
    histogram_axis = axes[0]
    histogram_axis.hist(
        finite_correlations,
        bins=20,
        color="#4E79A7",
        edgecolor="white",
        alpha=0.9,
    )
    histogram_axis.axvline(
        median_rho,
        color="#E15759",
        linestyle="-",
        linewidth=2,
        label=f"Median = {median_rho:.4f}",
    )
    histogram_axis.axvline(
        percentile_5,
        color="#F28E2B",
        linestyle="--",
        linewidth=2,
        label=f"5th percentile = {percentile_5:.4f}",
    )
    histogram_axis.set_xlabel("Spearman ρ versus base NCS ranking")
    histogram_axis.set_ylabel("Monte Carlo draws")
    histogram_axis.set_title("A. Weight sensitivity\n500 draws, δ = 0.25")
    histogram_axis.legend(frameon=False, fontsize=8)
    histogram_axis.grid(axis="y", alpha=0.2)

    heatmap_axis = axes[1]
    matrix = redundancy.to_numpy(dtype=np.float64)
    masked_matrix = np.ma.masked_invalid(matrix)
    image = heatmap_axis.imshow(
        masked_matrix,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
    )
    labels = [str(column) for column in redundancy.columns]
    heatmap_axis.set_xticks(np.arange(len(labels)), labels, rotation=60, ha="right")
    heatmap_axis.set_yticks(np.arange(len(labels)), labels)
    heatmap_axis.set_title("B. Pairwise rule-compliance correlation")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            annotation = "NA" if not np.isfinite(value) else f"{value:.2f}"
            heatmap_axis.text(
                column,
                row,
                annotation,
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )
    colorbar = fig.colorbar(image, ax=heatmap_axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Pearson correlation")
    fig.suptitle("H3: NCS ranking stability and rule redundancy", fontsize=12)
    fig.tight_layout()
    _save_figure(fig, "fig3_h3_monte_carlo_stability")


def main() -> None:
    """Read the benchmark artifacts and generate all six publication figures."""
    batch_results = _read_required_csv("batches_30_results.csv")
    family_results = _read_required_csv("model_family_abc_results.csv")
    redundancy_path = _RESULTS_DIR / "redundancy_matrix.csv"
    if not redundancy_path.is_file():
        raise FileNotFoundError(
            f"Required benchmark artifact does not exist: {redundancy_path}"
        )
    redundancy = pd.read_csv(redundancy_path, index_col=0)

    _generate_h1_figure(batch_results)
    _generate_h2_figure(family_results)
    _generate_h3_figure(batch_results, redundancy)
    print(f"Generated six figure files under {_FIGURES_DIR}")


if __name__ == "__main__":
    main()
