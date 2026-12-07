"""Static Matplotlib plots for Phase 11 ranking evaluation and feedback experiments."""

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save_fig_atomically(fig: plt.Figure, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)


def generate_investigation_figures(
    ranking_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Plot Precision@K and NDCG@K comparing Evidence-Aware Priority vs Fraud-Score-Only."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    if not ranking_rows:
        return outputs

    style = {
        "evidence_aware_priority": ("Evidence-Aware Priority", "#4f46e5", "o"),
        "fraud_score_only": ("Fraud-Score-Only", "#dc2626", "s"),
        "random_capacity": ("Random Capacity", "#64748b", "^"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, (label, color, marker) in style.items():
        sub = sorted((r for r in ranking_rows if r["ranker"] == key), key=lambda r: r["k"])
        if not sub:
            continue
        ks = [r["k"] for r in sub]
        ax1.plot(ks, [r["precision_at_k"] for r in sub], label=label, color=color, marker=marker, linewidth=2)
        ax2.plot(ks, [r["ndcg_at_k"] for r in sub], label=label, color=color, marker=marker, linewidth=2)

    ax1.set_title("Precision@K Across Investigation Capacities")
    ax1.set_xlabel("Analyst Review Capacity (K)")
    ax1.set_ylabel("Precision@K")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_title("NDCG@K Across Investigation Capacities")
    ax2.set_xlabel("Analyst Review Capacity (K)")
    ax2.set_ylabel("NDCG@K")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.suptitle("Phase 11 Evidence-Aware Prioritisation vs. Fraud-Score-Only Ranking", fontsize=12)
    fig.tight_layout()
    p1 = figures_dir / "investigation_ranking_comparison.png"
    _save_fig_atomically(fig, p1)
    outputs["ranking_comparison"] = str(p1)
    return outputs
