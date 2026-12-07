"""Matplotlib visualizations for Phase 2 temporal transaction graphs."""

import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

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


def generate_graph_visualizations(
    full_graph: nx.DiGraph,
    global_stats: dict[str, Any],
    temporal_growth: list[dict[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate temporal growth, degree distribution, and sample neighborhood PNG plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    logger.info("Generating Phase 2 graph visualizations in %s...", figures_dir)

    # 1. Temporal Graph Growth (Cumulative & Snapshot counts)
    timesteps = [row["timestep"] for row in temporal_growth]
    cum_nodes = [row["cumulative_nodes"] for row in temporal_growth]
    cum_edges = [row["cumulative_edges"] for row in temporal_growth]
    snap_nodes = [row["snapshot_nodes"] for row in temporal_growth]
    snap_edges = [row["snapshot_edges"] for row in temporal_growth]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3), dpi=140)
    ax1.plot(timesteps, cum_nodes, label="Cumulative Nodes", color="#2563eb", linewidth=2)
    ax1.plot(timesteps, cum_edges, label="Cumulative Edges", color="#059669", linewidth=2)
    ax1.set_title("Cumulative Temporal Graph Growth")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Count")
    ax1.legend()
    ax1.grid(linestyle="--", alpha=0.35)

    ax2.bar(timesteps, snap_nodes, alpha=0.75, label="Snapshot Nodes", color="#60a5fa")
    ax2.plot(timesteps, snap_edges, label="Snapshot Edges", color="#047857", linewidth=1.8)
    ax2.set_title("Per-Timestep Snapshot Size")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    growth_path = figures_dir / "graph_temporal_growth.png"
    _save_figure_atomically(fig, growth_path)
    generated["graph_temporal_growth"] = growth_path.name

    # 2. Degree Distribution Buckets
    buckets = global_stats["degree_distribution"]["total_degree_buckets"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=140)
    labels = [b["bucket"] for b in buckets]
    counts = [b["count"] for b in buckets]
    bars = ax.bar(labels, counts, color="#3b82f6")
    ax.set_title("Transaction Total-Degree Distribution")
    ax.set_xlabel("Total Degree Bucket (In + Out)")
    ax.set_ylabel("Node Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    deg_path = figures_dir / "graph_degree_distribution.png"
    _save_figure_atomically(fig, deg_path)
    generated["graph_degree_distribution"] = deg_path.name

    # 3. Sample Subgraph Visualization around a real connected illicit transaction in train
    seed_node = None
    best_deg = -1
    for node_id, attrs in full_graph.nodes(data=True):
        if attrs.get("split") == "train" and attrs.get("label") == "illicit":
            deg = full_graph.degree(node_id)
            if 3 <= deg <= 30 and deg > best_deg:
                best_deg = deg
                seed_node = node_id
    if seed_node is None and full_graph.number_of_nodes() > 0:
        seed_node = next(iter(full_graph.nodes()))

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=140)
    if seed_node is not None:
        undirected = full_graph.to_undirected(as_view=True)
        ego_nodes = list(nx.ego_graph(undirected, seed_node, radius=2).nodes())[:55]
        sub = full_graph.subgraph(ego_nodes)
        pos = nx.spring_layout(sub, seed=42, k=0.45)

        color_map = {"illicit": "#dc2626", "licit": "#2563eb", "unknown": "#94a3b8"}
        node_colors = [color_map.get(str(sub.nodes[n].get("label", "unknown")), "#94a3b8") for n in sub.nodes()]
        node_sizes = [220 if n == seed_node else 90 for n in sub.nodes()]

        nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.45, arrows=True, arrowsize=9, edge_color="#64748b")
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=node_colors, node_size=node_sizes, linewidths=1.0, edgecolors="#0f172a")
        ax.set_title(
            f"Sample 2-Hop Neighborhood (Seed tx_id={seed_node}, t={full_graph.nodes[seed_node]['timestep']})"
        )
    ax.axis("off")
    fig.tight_layout()
    sub_path = figures_dir / "graph_sample_subgraph.png"
    _save_figure_atomically(fig, sub_path)
    generated["graph_sample_subgraph"] = sub_path.name

    logger.info("Generated %d Phase 2 graph figures.", len(generated))
    return generated
