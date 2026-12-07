"""Matplotlib visualizations for Phase 5 suspicious group and fraud-ring analysis."""

import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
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


def generate_group_figures(
    suspicious_groups: list[dict[str, Any]],
    control_groups: list[dict[str, Any]],
    evaluation: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate group risk distribution, group-vs-tx comparison, and top subgraph PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    logger.info("Generating Phase 5 group analysis figures in %s...", figures_dir)

    # 1. Group Risk Score Distribution: Suspicious vs Control Connected Regions
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=140)
    susp_scores = [g["group_risk_score"] for g in suspicious_groups]
    ctrl_scores = [g["group_risk_score"] for g in control_groups]
    bins = np.linspace(0.0, 1.0, 21)
    if susp_scores:
        ax.hist(susp_scores, bins=bins, alpha=0.75, label=f"Suspicious Groups (n={len(susp_scores)})", color="#dc2626")
    if ctrl_scores:
        ax.hist(ctrl_scores, bins=bins, alpha=0.75, label=f"Control Regions (n={len(ctrl_scores)})", color="#2563eb")
    ax.set_title("Group Risk Score: Suspicious Subgraphs vs. Control Connected Regions")
    ax.set_xlabel("Group Risk Score")
    ax.set_ylabel("Group Count")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    dist_path = figures_dir / "group_risk_distribution.png"
    _save_figure_atomically(fig, dist_path)
    generated["group_risk_distribution"] = dist_path.name

    # 2. Group-Level Purity vs. Transaction-Level Precision & Control Purity
    comp = evaluation["group_vs_transaction_comparison"]
    categories = [
        "Background Labeled\nIllicit Rate",
        "Control Connected\nRegions Purity",
        "Tx-Level Flagged\nPrecision",
        "Suspicious Groups\nIllicit Purity",
    ]
    values = [
        comp["background_labeled_illicit_rate"],
        evaluation["control_summary"]["overall_labeled_illicit_purity"] or 0.0,
        comp["tx_level_flagged_precision"],
        comp["group_level_labeled_illicit_purity"] or 0.0,
    ]
    colors = ["#94a3b8", "#2563eb", "#7c3aed", "#dc2626"]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=140)
    bars = ax.bar(categories, values, color=colors, width=0.55)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Illicit Purity / Precision (Labeled)")
    ax.set_title("Group-Level vs. Transaction-Level Illicit Enrichment")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    comp_path = figures_dir / "group_vs_tx_comparison.png"
    _save_figure_atomically(fig, comp_path)
    generated["group_vs_tx_comparison"] = comp_path.name

    # 3. Top Suspicious Subgraph Visualization
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=140)
    if suspicious_groups:
        top = suspicious_groups[0]
        sub = nx.DiGraph()
        for m in top["members"]:
            sub.add_node(m["tx_id"], **m)
        for e in top["edges"]:
            sub.add_edge(e["source"], e["target"], is_high_risk_pair=e["is_high_risk_pair"])

        pos = nx.spring_layout(sub, seed=42, k=0.55)
        color_map = {"illicit": "#dc2626", "licit": "#2563eb", "unknown": "#94a3b8"}
        node_colors = [color_map.get(sub.nodes[n]["true_label"], "#94a3b8") for n in sub.nodes()]
        edge_colors = [
            "#dc2626" if sub.edges[u, v].get("is_high_risk_pair") else "#64748b"
            for u, v in sub.edges()
        ]
        nx.draw_networkx_edges(sub, pos, ax=ax, edge_color=edge_colors, alpha=0.65, arrows=True, arrowsize=10)
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=node_colors, node_size=140, edgecolors="#0f172a", linewidths=1.0)
        ax.set_title(
            f"Top Suspicious Subgraph {top['group_id']} (Risk={top['group_risk_score']:.2f}, "
            f"Nodes={top['node_count']}, Edges={top['edge_count']})"
        )
    ax.axis("off")
    fig.tight_layout()
    top_path = figures_dir / "top_suspicious_group_subgraph.png"
    _save_figure_atomically(fig, top_path)
    generated["top_suspicious_group_subgraph"] = top_path.name

    logger.info("Generated %d Phase 5 group figures.", len(generated))
    return generated
