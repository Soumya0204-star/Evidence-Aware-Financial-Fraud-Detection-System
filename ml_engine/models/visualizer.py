"""Matplotlib visualizations for Phase 3 conventional fraud detection baselines."""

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


def generate_baseline_figures(
    models_report: list[dict[str, Any]],
    test_illicit_rate: float,
    figures_dir: Path,
) -> dict[str, str]:
    """Generate PR curves, confusion matrices, and model comparison PNG plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    logger.info("Generating Phase 3 baseline evaluation figures in %s...", figures_dir)

    palette = {
        "logistic_regression": "#2563eb",
        "random_forest": "#059669",
        "xgboost": "#dc2626",
    }

    # 1. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
    for model in models_report:
        pr = model["curves"]["pr_curve"]
        if pr:
            rec = [p["recall"] for p in pr]
            prec = [p["precision"] for p in pr]
            ax.plot(
                rec,
                prec,
                linewidth=2,
                color=palette.get(model["model_key"], "#475569"),
                label=f"{model['display_name']} (PR-AUC={model['test_metrics']['pr_auc']:.3f})",
            )
    ax.axhline(
        test_illicit_rate,
        color="#64748b",
        linestyle="--",
        linewidth=1.2,
        label=f"No-Skill Baseline ({test_illicit_rate:.3f})",
    )
    ax.set_title("Held-Out Test Precision-Recall Curves")
    ax.set_xlabel("Recall (Illicit)")
    ax.set_ylabel("Precision (Illicit)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best", fontsize=8)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    pr_path = figures_dir / "baseline_pr_curves.png"
    _save_figure_atomically(fig, pr_path)
    generated["baseline_pr_curves"] = pr_path.name

    # 2. Confusion Matrices (3-panel)
    fig, axes = plt.subplots(1, len(models_report), figsize=(12.5, 3.8), dpi=140)
    if len(models_report) == 1:
        axes = [axes]
    for ax, model in zip(axes, models_report):
        cm_dict = model["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        ax.imshow(mat, cmap="Blues")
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
    cm_path = figures_dir / "baseline_confusion_matrices.png"
    _save_figure_atomically(fig, cm_path)
    generated["baseline_confusion_matrices"] = cm_path.name

    # 3. Metric Comparison Grouped Bar Chart
    metric_keys = ["pr_auc", "roc_auc", "f1", "precision", "recall"]
    metric_labels = ["PR-AUC", "ROC-AUC", "F1", "Precision", "Recall"]
    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=140)
    for idx, model in enumerate(models_report):
        vals = [model["test_metrics"][k] for k in metric_keys]
        offset = (idx - (len(models_report) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=model["display_name"],
            color=palette.get(model["model_key"], "#475569"),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (Held-Out Test)")
    ax.set_title("Conventional Baseline Model Comparison (Held-Out Test)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    comp_path = figures_dir / "baseline_model_comparison.png"
    _save_figure_atomically(fig, comp_path)
    generated["baseline_model_comparison"] = comp_path.name

    logger.info("Generated %d Phase 3 baseline figures.", len(generated))
    return generated
