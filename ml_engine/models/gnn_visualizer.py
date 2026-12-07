"""Matplotlib visualizations for Phase 4 GNN fraud detection & baseline comparison."""

import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger(__name__)


def _save_figure_atomically(fig: plt.Figure, target_path: Path) -> None:
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        fig.savefig(tmp_path, format="png")
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(fig)


def generate_gnn_figures(
    gnn_models: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    baseline_models: list[dict[str, Any]],
    test_illicit_rate: float,
    figures_dir: Path,
) -> dict[str, str]:
    """Generate PR curves, GNN confusion matrices, and GNN-vs-Baselines charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    logger.info("Generating Phase 4 GNN evaluation figures in %s...", figures_dir)

    palette = {
        "logistic_regression": "#94a3b8",
        "random_forest": "#64748b",
        "xgboost": "#475569",
        "graphsage": "#7c3aed",
        "gat": "#db2777",
    }

    # 1. Precision-Recall Curves (GNNs + optional Baselines)
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=140)
    for m in baseline_models:
        pr = m.get("curves", {}).get("pr_curve", [])
        if pr:
            ax.plot(
                [p["recall"] for p in pr],
                [p["precision"] for p in pr],
                linestyle="--",
                linewidth=1.4,
                color=palette.get(m["model_key"], "#64748b"),
                label=f"{m['display_name']} (PR-AUC={m['test_metrics']['pr_auc']:.3f})",
            )
    for m in gnn_models:
        pr = m.get("curves", {}).get("pr_curve", [])
        if pr:
            ax.plot(
                [p["recall"] for p in pr],
                [p["precision"] for p in pr],
                linewidth=2.3,
                color=palette.get(m["model_key"], "#7c3aed"),
                label=f"{m['display_name']} (PR-AUC={m['test_metrics']['pr_auc']:.3f})",
            )
    ax.axhline(
        test_illicit_rate,
        color="#cbd5e1",
        linestyle=":",
        linewidth=1.2,
        label=f"No-Skill ({test_illicit_rate:.3f})",
    )
    ax.set_title("Held-Out Test Precision-Recall: GNNs vs. Baselines")
    ax.set_xlabel("Recall (Illicit)")
    ax.set_ylabel("Precision (Illicit)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best", fontsize=8)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    pr_path = figures_dir / "gnn_pr_curves.png"
    _save_figure_atomically(fig, pr_path)
    generated["gnn_pr_curves"] = pr_path.name

    # 2. GNN Confusion Matrices
    fig, axes = plt.subplots(1, len(gnn_models), figsize=(9.2, 3.9), dpi=140)
    if len(gnn_models) == 1:
        axes = [axes]
    for ax, model in zip(axes, gnn_models):
        cm_dict = model["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        ax.imshow(mat, cmap="Purples")
        ax.set_title(f"{model['display_name']}\n(thr={model['selected_threshold']})", fontsize=9.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Licit", "Pred Illicit"], fontsize=8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True Licit", "True Illicit"], fontsize=8)
        thresh = mat.max() / 2.0 if mat.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if mat[i, j] > thresh else "#0f172a",
                    fontsize=9,
                    fontweight="bold",
                )
    fig.tight_layout()
    cm_path = figures_dir / "gnn_confusion_matrices.png"
    _save_figure_atomically(fig, cm_path)
    generated["gnn_confusion_matrices"] = cm_path.name

    # 3. GNN vs. Conventional Baselines Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
    names = [row["display_name"] for row in comparison_rows]
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, [row["test_pr_auc"] for row in comparison_rows], width=w, label="PR-AUC", color="#7c3aed")
    ax.bar(x, [row["test_roc_auc"] for row in comparison_rows], width=w, label="ROC-AUC", color="#2563eb")
    ax.bar(x + w, [row["test_f1"] for row in comparison_rows], width=w, label="F1-Score", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Held-Out Test Score")
    ax.set_title("GNN Models vs. Conventional ML Baselines (Held-Out Test)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    comp_path = figures_dir / "gnn_vs_baselines_comparison.png"
    _save_figure_atomically(fig, comp_path)
    generated["gnn_vs_baselines_comparison"] = comp_path.name

    logger.info("Generated %d Phase 4 GNN figures.", len(generated))
    return generated
