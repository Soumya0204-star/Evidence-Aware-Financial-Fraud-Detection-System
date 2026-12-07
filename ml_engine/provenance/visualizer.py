"""Static Matplotlib diagnostics comparing reference vs. partial-observability graphs."""

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_MECHANISM_STYLE = {
    "random": {"label": "Random Missingness", "color": "#2563eb", "marker": "o"},
    "temporal_delay": {"label": "Temporal Delay", "color": "#d97706", "marker": "s"},
    "selective_regional": {"label": "Selective Regional", "color": "#dc2626", "marker": "^"},
}


def _save_fig_atomically(fig: plt.Figure, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)


def generate_provenance_figures(
    benchmark_result: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate performance degradation, prediction drift, and structural fragmentation charts."""
    conditions: list[dict[str, Any]] = benchmark_result.get("conditions", [])
    models_eval: list[str] = benchmark_result.get("models_evaluated", [])
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    if not conditions:
        return outputs

    # 1. Model PR-AUC & F1 degradation across missingness rates and mechanisms
    if models_eval:
        fig, axes = plt.subplots(1, len(models_eval), figsize=(6.2 * len(models_eval), 4.5), squeeze=False)
        for col_idx, model_key in enumerate(models_eval):
            ax = axes[0, col_idx]
            display_name = model_key.upper()
            for mech, style in _MECHANISM_STYLE.items():
                mech_rows = sorted(
                    (c for c in conditions if c["mechanism"] == mech),
                    key=lambda item: item["missing_pct"],
                )
                if not mech_rows:
                    continue
                xs = [r["missing_pct"] for r in mech_rows]
                ys = [r["models"][model_key]["pr_auc"] for r in mech_rows]
                display_name = mech_rows[0]["models"][model_key].get("display_name", display_name)
                ax.plot(
                    xs,
                    ys,
                    label=style["label"],
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=2.0,
                )
            ax.set_title(f"{display_name}: Test PR-AUC vs. Missingness")
            ax.set_xlabel("Missing / Non-Observed Edges (%)")
            ax.set_ylabel("Held-Out Test PR-AUC")
            ax.set_xticks([0, 5, 10, 20, 40])
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)

        fig.suptitle("Simulated Partial Observability: Model Performance Degradation", fontsize=12)
        fig.tight_layout()
        perf_path = figures_dir / "provenance_performance_degradation.png"
        _save_fig_atomically(fig, perf_path)
        outputs["performance_degradation"] = str(perf_path)

        # 2. Prediction flip rate and mean absolute probability shift
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        primary_model = "gat" if "gat" in models_eval else models_eval[0]
        primary_label = conditions[0]["models"][primary_model].get("display_name", primary_model.upper())

        for mech, style in _MECHANISM_STYLE.items():
            mech_rows = sorted(
                (c for c in conditions if c["mechanism"] == mech),
                key=lambda item: item["missing_pct"],
            )
            if not mech_rows:
                continue
            xs = [r["missing_pct"] for r in mech_rows]
            flips = [r["models"][primary_model]["prediction_flip_rate"] * 100.0 for r in mech_rows]
            shifts = [r["models"][primary_model]["mean_abs_prob_shift"] for r in mech_rows]
            ax1.plot(xs, flips, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2)
            ax2.plot(xs, shifts, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2)

        ax1.set_title(f"{primary_label}: Test Prediction Flip Rate (%)")
        ax1.set_xlabel("Missing Edges (%)")
        ax1.set_ylabel("Class Flip Rate vs. Complete Graph (%)")
        ax1.set_xticks([0, 5, 10, 20, 40])
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8)

        ax2.set_title(f"{primary_label}: Mean |Delta Prob| vs. Complete Graph")
        ax2.set_xlabel("Missing Edges (%)")
        ax2.set_ylabel("Mean Absolute Probability Shift")
        ax2.set_xticks([0, 5, 10, 20, 40])
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8)

        fig.suptitle("Simulated Prediction Drift Relative to Complete Reference Graph", fontsize=12)
        fig.tight_layout()
        drift_path = figures_dir / "provenance_prediction_drift.png"
        _save_fig_atomically(fig, drift_path)
        outputs["prediction_drift"] = str(drift_path)

    # 3. Structural fragmentation (WCC count and isolated nodes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for mech, style in _MECHANISM_STYLE.items():
        mech_rows = sorted(
            (c for c in conditions if c["mechanism"] == mech),
            key=lambda item: item["missing_pct"],
        )
        if not mech_rows:
            continue
        xs = [r["missing_pct"] for r in mech_rows]
        wccs = [r["structure"]["wcc_count"] for r in mech_rows]
        isolated = [r["structure"]["isolated_nodes"] for r in mech_rows]
        ax1.plot(xs, wccs, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2)
        ax2.plot(xs, isolated, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2)

    ax1.set_title("Weakly Connected Components (Fragmentation)")
    ax1.set_xlabel("Missing Edges (%)")
    ax1.set_ylabel("WCC Count")
    ax1.set_xticks([0, 5, 10, 20, 40])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2.set_title("Isolated Transactions Created (Degree = 0)")
    ax2.set_xlabel("Missing Edges (%)")
    ax2.set_ylabel("Isolated Nodes")
    ax2.set_xticks([0, 5, 10, 20, 40])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.suptitle("Observed vs. Reference Graph Structural Degradation (Simulated)", fontsize=12)
    fig.tight_layout()
    struct_path = figures_dir / "provenance_observed_vs_reference_structure.png"
    _save_fig_atomically(fig, struct_path)
    outputs["observed_vs_reference_structure"] = str(struct_path)

    return outputs
