"""Static Matplotlib plots for Phase 8 selective evidence acquisition strategies and ablations."""

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_STRATEGY_STYLE = {
    "selective_reliability_aware": {"label": "Selective Reliability-Aware", "color": "#4f46e5", "marker": "o"},
    "highest_risk_region": {"label": "Highest-Risk Region", "color": "#dc2626", "marker": "s"},
    "fixed_priority": {"label": "Fixed Priority", "color": "#d97706", "marker": "^"},
    "random": {"label": "Random Baseline", "color": "#64748b", "marker": "d"},
}


def _save_fig_atomically(fig: plt.Figure, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)


def generate_acquisition_figures(
    strategy_comparison: list[dict[str, Any]],
    ablation_results: list[dict[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate strategy-vs-budget curves and mathematical formulation ablation charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    if strategy_comparison:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        for strat, style in _STRATEGY_STYLE.items():
            rows = sorted(
                (r for r in strategy_comparison if r["strategy"] == strat),
                key=lambda r: r["budget"],
            )
            if not rows:
                continue
            budgets = [r["budget"] for r in rows]
            cum_gains = [r["cumulative_reliability_gain"] for r in rows]
            hr_red = [r["hr_lr_reduction"] for r in rows]
            ax1.plot(
                budgets,
                cum_gains,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2,
            )
            ax2.plot(
                budgets,
                hr_red,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2,
            )

        ax1.set_title("Cumulative Reliability Gain Across Budgets")
        ax1.set_xlabel("Simulated Acquisition Budget C")
        ax1.set_ylabel("Total Graph Reliability Gain")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8)

        ax2.set_title("High-Risk / Low-Reliability Alerts Resolved")
        ax2.set_xlabel("Simulated Acquisition Budget C")
        ax2.set_ylabel("Uncertain High-Risk Alerts Resolved")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8)

        fig.suptitle("Phase 8 Selective Evidence Acquisition: Strategy Comparison", fontsize=12)
        fig.tight_layout()
        p1 = figures_dir / "acquisition_budget_comparison.png"
        _save_fig_atomically(fig, p1)
        outputs["budget_comparison"] = str(p1)

    if ablation_results:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        labels = [r["variant_name"].replace("_", " ") for r in ablation_results]
        vals = [r["quality_gain_per_cost"] for r in ablation_results]
        bars = ax.barh(labels[::-1], vals[::-1], color="#4f46e5")
        ax.set_title("Ablation & Alternative Objective Formulations (Gain per Cost Unit)")
        ax.set_xlabel("Cumulative Reliability Gain / Total Cost")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        for bar, v in zip(bars, vals[::-1]):
            ax.text(
                bar.get_width() + 0.002,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.4f}",
                va="center",
                fontsize=8,
            )
        fig.tight_layout()
        p2 = figures_dir / "acquisition_ablation_comparison.png"
        _save_fig_atomically(fig, p2)
        outputs["ablation_comparison"] = str(p2)

    return outputs
