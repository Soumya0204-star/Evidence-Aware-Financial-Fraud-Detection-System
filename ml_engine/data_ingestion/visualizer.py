"""Matplotlib visualization generator for Phase 1 dataset audit."""

import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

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


def generate_audit_figures(
    tx_df: pd.DataFrame,
    audit_report: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate class distribution, missing-value, and timestep distribution PNG charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    logger.info("Generating audit figures in %s...", figures_dir)

    # 1. Class distribution bar chart (keeping unknown explicit)
    class_counts = tx_df["label"].value_counts().reindex(
        ["licit", "illicit", "unknown"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    colors = ["#2563eb", "#dc2626", "#64748b"]
    bars = ax.bar(class_counts.index, class_counts.values, color=colors)
    ax.set_title("Transaction Class Distribution (Unknown Kept Separate)")
    ax.set_ylabel("Transaction Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, class_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    class_path = figures_dir / "class_distribution.png"
    _save_figure_atomically(fig, class_path)
    generated["class_distribution"] = class_path.name

    # 2. Missing values summary per raw table
    schemas = audit_report["validation"]["table_schemas"]
    table_names = list(schemas.keys())
    missing_counts = [int(schemas[t]["missing_values_total"]) for t in table_names]
    dup_counts = [int(schemas[t]["exact_duplicate_rows"]) for t in table_names]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    x_pos = range(len(table_names))
    width = 0.35
    ax.bar([x - width / 2 for x in x_pos], missing_counts, width=width, label="Missing Cells", color="#f59e0b")
    ax.bar([x + width / 2 for x in x_pos], dup_counts, width=width, label="Duplicate Rows", color="#6366f1")
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(table_names)
    ax.set_title("Missing Values & Exact Duplicates by Raw Table")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    missing_path = figures_dir / "missing_values_summary.png"
    _save_figure_atomically(fig, missing_path)
    generated["missing_values_summary"] = missing_path.name

    # 3. Chronological timestep distribution stacked by class with split boundaries
    ts_df = pd.DataFrame(audit_report["timestep_distribution"])
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
    if not ts_df.empty:
        ax.bar(ts_df["timestep"], ts_df["licit"], label="licit", color="#2563eb")
        ax.bar(
            ts_df["timestep"],
            ts_df["illicit"],
            bottom=ts_df["licit"],
            label="illicit",
            color="#dc2626",
        )
        ax.bar(
            ts_df["timestep"],
            ts_df["unknown"],
            bottom=ts_df["licit"] + ts_df["illicit"],
            label="unknown",
            color="#94a3b8",
        )
        leak = audit_report["leakage_checks"]
        ax.axvline(leak["max_train_timestep"] + 0.5, color="#0f172a", linestyle="--", linewidth=1.2, label="Train/Val Cut")
        ax.axvline(leak["max_val_timestep"] + 0.5, color="#059669", linestyle=":", linewidth=1.4, label="Val/Test Cut")
    ax.set_title("Transactions Across Chronological Timesteps & Splits")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Transaction Count")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    ts_path = figures_dir / "timestep_distribution.png"
    _save_figure_atomically(fig, ts_path)
    generated["timestep_distribution"] = ts_path.name

    logger.info("Generated %d audit figures.", len(generated))
    return generated
