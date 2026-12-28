"""Generate the 1280x640 dark-slate academic banner for the repository README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "paper" / "figures" / "repo_banner.png"

BG_COLOR = "#0F172A"
CARD_COLOR = "#1E293B"
CYAN = "#38BDF8"
EMERALD = "#10B981"
TEXT_WHITE = "#F8FAFC"
TEXT_MUTED = "#94A3B8"


def generate_banner() -> Path:
    """Render and save the repository hero banner."""
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG_COLOR)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.0, 6.4)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")

    # Subtle outer frame
    frame = FancyBboxPatch(
        (0.45, 0.45),
        11.9,
        5.5,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        linewidth=1.5,
        edgecolor="#334155",
        facecolor=BG_COLOR,
    )
    ax.add_patch(frame)

    # Top accent bar
    ax.plot([1.2, 6.4], [5.48, 5.48], color=CYAN, linewidth=3.5, solid_capstyle="round")
    ax.plot(
        [6.4, 11.6], [5.48, 5.48], color=EMERALD, linewidth=3.5, solid_capstyle="round"
    )

    # Main title & subtitle
    ax.text(
        6.4,
        4.62,
        "Normative Data Analytics",
        color=TEXT_WHITE,
        fontsize=36,
        fontweight="bold",
        ha="center",
        va="center",
        fontfamily="DejaVu Sans",
    )
    ax.text(
        6.4,
        3.92,
        "A Cross-Cutting Control & Auditing Layer for Data Integrity,\n"
        "Quarantine (Q), Weighted Compliance (NCS), and Model Governance",
        color=TEXT_MUTED,
        fontsize=13.5,
        ha="center",
        va="center",
        fontfamily="DejaVu Sans",
    )

    # Central formula pill
    pill = FancyBboxPatch(
        (2.75, 2.22),
        7.3,
        1.1,
        boxstyle="round,pad=0.02,rounding_size=0.22",
        linewidth=1.8,
        edgecolor=CYAN,
        facecolor=CARD_COLOR,
    )
    ax.add_patch(pill)
    ax.text(
        6.4,
        2.77,
        r"$\Phi(X,\ \mathcal{R}) \longrightarrow (Q,\ \mathrm{NCS},\ "
        r"\mathcal{V},\ \mathcal{A})$",
        color=TEXT_WHITE,
        fontsize=25,
        ha="center",
        va="center",
    )

    # Decorative divider dots
    ax.scatter([1.6, 11.2], [2.77, 2.77], s=60, color=EMERALD, zorder=3)
    ax.plot([1.6, 2.6], [2.77, 2.77], color="#334155", linewidth=1.2)
    ax.plot([10.2, 11.2], [2.77, 2.77], color="#334155", linewidth=1.2)

    # Footer modules (high-contrast for social previews)
    ax.text(
        6.4,
        1.42,
        "Schema Veto  ·  Record Quarantine (Q)  ·  "
        "Weighted Compliance (NCS)  ·  Statistical Alerts (A)",
        color="#7DD3FC",
        fontsize=14,
        fontweight="medium",
        ha="center",
        va="center",
        fontfamily="DejaVu Sans",
    )

    # Subtle author signature in bottom-right corner
    ax.text(
        12.05,
        0.72,
        "Cristóbal Jesús Pulido Venegas · ORCID 0009-0007-5506-0763",
        color=TEXT_MUTED,
        fontsize=10.5,
        ha="right",
        va="center",
        fontfamily="DejaVu Sans",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=100, facecolor=BG_COLOR)
    plt.close(fig)
    return OUTPUT_PATH


if __name__ == "__main__":
    saved = generate_banner()
    print(f"Banner saved to: {saved}")
