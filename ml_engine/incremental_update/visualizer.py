"""Static Matplotlib plots comparing incremental vs. full graph recomputation."""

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


def generate_update_figures(
    benchmark_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate latency speedup and subgraph recomputation scaling plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    if not benchmark_rows:
        return outputs

    max_size = max(r["graph_nodes"] for r in benchmark_rows)
    full_rows = sorted(
        (r for r in benchmark_rows if r["graph_nodes"] == max_size),
        key=lambda r: r["update_edges_count"],
    )
    if full_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        vols = [str(r["update_edges_count"]) for r in full_rows]
        inc_ms = [r["incremental_latency_ms"] for r in full_rows]
        full_ms = [r["full_latency_ms"] for r in full_rows]
        recomp_pct = [r["recompute_fraction"] * 100.0 for r in full_rows]

        x = range(len(vols))
        w = 0.35
        ax1.bar([i - w / 2 for i in x], inc_ms, width=w, color="#4f46e5", label="Incremental k-Hop")
        ax1.bar([i + w / 2 for i in x], full_ms, width=w, color="#94a3b8", label="Full Graph")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(vols)
        ax1.set_xlabel("Verified Edges Inserted")
        ax1.set_ylabel("Latency (ms)")
        ax1.set_title(f"Update Latency ({max_size:,} Nodes)")
        ax1.legend(fontsize=8)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

        ax2.plot(vols, recomp_pct, marker="o", color="#059669", linewidth=2)
        ax2.set_xlabel("Verified Edges Inserted")
        ax2.set_ylabel("Recomputed Nodes (% of Graph)")
        ax2.set_title("Subgraph Scope Required for Exact Inference")
        ax2.grid(True, linestyle="--", alpha=0.35)

        fig.suptitle("Phase 9 Incremental vs. Full Graph Recomputation Benchmarks", fontsize=12)
        fig.tight_layout()
        p1 = figures_dir / "incremental_update_benchmark.png"
        _save_fig_atomically(fig, p1)
        outputs["update_benchmark"] = str(p1)

    return outputs
