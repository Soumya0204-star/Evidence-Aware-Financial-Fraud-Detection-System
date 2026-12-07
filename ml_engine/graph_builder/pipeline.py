"""End-to-end Phase 2 temporal graph construction, PyG export, and query engine."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import pickle
import time
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
import yaml

from ml_engine.graph_builder.builder import (
    build_networkx_snapshot,
    networkx_to_pyg_data,
    verify_snapshot_temporal_consistency,
)
from ml_engine.graph_builder.exceptions import (
    GraphConstructionError,
    GraphNotBuiltError,
)
from ml_engine.graph_builder.schema import ELLIPTIC_GRAPH_SCHEMA
from ml_engine.graph_builder.stats import (
    TemporalGrowthTracker,
    compute_graph_statistics,
)
from ml_engine.graph_builder.visualizer import generate_graph_visualizations

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE1_MANIFEST = "_phase1_manifest.json"
PHASE2_MANIFEST = "_phase2_manifest.json"

# Lightweight in-process cache keyed by (resolved pickle path, mtime_ns)
_NX_GRAPH_CACHE: dict[tuple[str, int], nx.DiGraph] = {}


@dataclass(slots=True)
class Phase2Config:
    """Filesystem paths for Phase 2 temporal graph artifacts."""

    processed_dir: Path
    graphs_dir: Path
    snapshots_dir: Path
    splits_dir: Path
    reports_dir: Path
    figures_dir: Path


def load_phase2_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase2Config:
    """Load Phase 2 directory paths from central YAML config."""
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    processed_dir = root / paths_cfg.get("processed_data_dir", "data/processed")
    graphs_dir = root / paths_cfg.get("graphs_dir", "data/processed/graphs")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    return Phase2Config(
        processed_dir=processed_dir,
        graphs_dir=graphs_dir,
        snapshots_dir=graphs_dir / "snapshots",
        splits_dir=graphs_dir / "splits",
        reports_dir=reports_dir,
        figures_dir=figures_dir,
    )


def _write_text_atomically(content: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_torch_atomically(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_pickle_atomically(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_phase1_ready(cfg: Phase2Config) -> bool:
    manifest = cfg.processed_dir / PHASE1_MANIFEST
    tx_path = cfg.processed_dir / "transactions_clean.csv"
    edges_path = cfg.processed_dir / "edges_clean.csv"
    return manifest.exists() and tx_path.exists() and edges_path.exists()


def _is_phase2_ready(cfg: Phase2Config) -> bool:
    manifest = cfg.graphs_dir / PHASE2_MANIFEST
    stats_path = cfg.graphs_dir / "graph_statistics.json"
    nx_path = cfg.graphs_dir / "nx_graph.pkl"
    if not (manifest.exists() and stats_path.exists() and nx_path.exists()):
        return False
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        return payload.get("status") == "completed"
    except Exception:
        return False


def get_graph_status(config: Phase2Config | None = None) -> dict[str, Any]:
    """Return Phase 2 readiness and serialized artifact paths without side effects."""
    cfg = config or load_phase2_config()
    phase1_ready = _is_phase1_ready(cfg)
    phase2_ready = _is_phase2_ready(cfg)
    stats_path = cfg.graphs_dir / "graph_statistics.json"
    nx_path = cfg.graphs_dir / "nx_graph.pkl"
    manifest_path = cfg.graphs_dir / PHASE2_MANIFEST

    snapshot_count = (
        len(list(cfg.snapshots_dir.glob("timestep_*.pt")))
        if phase2_ready and cfg.snapshots_dir.exists()
        else 0
    )

    manifest_data: dict[str, Any] = {}
    if phase2_ready and manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    return {
        "phase1_ready": phase1_ready,
        "graph_ready": phase2_ready,
        "snapshot_count": snapshot_count,
        "built_at": manifest_data.get("completed_at"),
        "schema": ELLIPTIC_GRAPH_SCHEMA.to_dict(),
        "artifacts": {
            "nx_graph": str(nx_path) if phase2_ready else None,
            "graph_statistics": str(stats_path) if phase2_ready else None,
            "snapshots_dir": str(cfg.snapshots_dir) if phase2_ready else None,
            "splits_dir": str(cfg.splits_dir) if phase2_ready else None,
        },
    }


def _render_graph_markdown(report: dict[str, Any]) -> str:
    g = report["global_statistics"]
    deg = g["degree_distribution"]
    cc = g["connected_components"]
    lines = [
        "# Phase 2 Temporal Transaction Graph Report",
        "",
        f"- **Generated At (UTC):** {report['generated_at']}",
        f"- **Graph Type:** `{report['schema']['graph_type']}`",
        f"- **Node Types:** `{', '.join(report['schema']['node_types'])}`",
        f"- **Edge Types:** `{', '.join(report['schema']['edge_types'])}`",
        f"- **Total Nodes:** {g['node_count']:,}",
        f"- **Total Directed Edges:** {g['edge_count']:,}",
        f"- **Graph Density:** {g['density']:.8f}",
        f"- **Weakly Connected Components:** {cc['weakly_connected_count']:,} (largest: {cc['largest_wcc_size']:,})",
        f"- **Mean / Max Total Degree:** {deg['total_degree']['mean']} / {deg['total_degree']['max']}",
        f"- **PyG Snapshots Saved:** {len(report['temporal_growth'])}",
        "",
        "## Chronological Split Subgraphs",
        "",
        "| Split | Nodes | Edges | Density | WCC Count | Max Total Degree |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_name in ("train", "val_cumulative", "full"):
        if split_name in report["split_statistics"]:
            s = report["split_statistics"][split_name]
            lines.append(
                f"| `{split_name}` | {s['node_count']:,} | {s['edge_count']:,} | "
                f"{s['density']:.8f} | {s['connected_components']['weakly_connected_count']:,} | "
                f"{s['degree_distribution']['total_degree']['max']} |"
            )

    lines.extend(["", "## Unsupported Entities (Not Invented)", ""])
    for item in report["schema"]["unsupported_entities"]:
        lines.append(f"- **{item['entity']}** (`{item['status']}`): {item['reason']}")
    return "\n".join(lines) + "\n"


def run_phase2_pipeline(config: Phase2Config | None = None) -> dict[str, Any]:
    """Build NetworkX temporal graphs, PyG snapshots, statistics, and plots."""
    cfg = config or load_phase2_config()
    if not _is_phase1_ready(cfg):
        raise GraphConstructionError(
            "Phase 1 processed files are missing or incomplete. Run Phase 1 ingestion first."
        )

    start_time = time.perf_counter()
    logger.info("Starting Phase 2 temporal graph construction...")

    cfg.graphs_dir.mkdir(parents=True, exist_ok=True)
    cfg.snapshots_dir.mkdir(parents=True, exist_ok=True)
    cfg.splits_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    # Invalidate manifest until all Phase 2 artifacts finish atomically
    manifest_path = cfg.graphs_dir / PHASE2_MANIFEST
    manifest_path.unlink(missing_ok=True)

    tx_path = cfg.processed_dir / "transactions_clean.csv"
    edges_path = cfg.processed_dir / "edges_clean.csv"

    logger.info("Loading Phase 1 processed transactions and edges...")
    tx_df = pd.read_csv(tx_path)
    edges_df = pd.read_csv(edges_path)

    feature_cols = [c for c in tx_df.columns if c.startswith("feat_")]
    feature_matrix = tx_df[feature_cols].to_numpy(dtype=np.float32, copy=False)
    tx_ids_ordered = tx_df["tx_id"].astype("int64").tolist()
    tx_id_to_row_idx = {tx_id: idx for idx, tx_id in enumerate(tx_ids_ordered)}

    logger.info(
        "Building authoritative NetworkX DiGraph (%d nodes, %d edges)...",
        len(tx_df),
        len(edges_df),
    )
    full_nx = build_networkx_snapshot(
        tx_df=tx_df,
        edges_df=edges_df,
        include_features=False,
    )
    max_t = int(tx_df["timestep"].max())
    verify_snapshot_temporal_consistency(full_nx, max_allowed_timestep=max_t)
    global_stats = compute_graph_statistics(full_nx)

    # Build per-timestep snapshots & PyG Data objects + track cumulative temporal growth
    unique_timesteps = sorted(int(t) for t in tx_df["timestep"].unique().tolist())
    ts_to_split = (
        tx_df[["timestep", "split"]]
        .drop_duplicates()
        .set_index("timestep")["split"]
        .to_dict()
    )

    growth_tracker = TemporalGrowthTracker()
    temporal_growth: list[dict[str, Any]] = []
    snapshot_files: dict[int, str] = {}

    logger.info("Building %d chronological timestep snapshots (NetworkX -> PyG)...", len(unique_timesteps))
    for t in unique_timesteps:
        nx_snap = build_networkx_snapshot(
            tx_df=tx_df,
            edges_df=edges_df,
            exact_timestep=t,
            include_features=False,
        )
        verify_snapshot_temporal_consistency(nx_snap, max_allowed_timestep=t, exact_timestep=t)

        growth_row = growth_tracker.step(
            nx_snap, timestep=t, split=str(ts_to_split.get(t, "unknown"))
        )
        temporal_growth.append(growth_row)

        pyg_snap = networkx_to_pyg_data(
            nx_snap,
            feature_matrix=feature_matrix,
            tx_id_to_row_idx=tx_id_to_row_idx,
        )
        snap_filename = f"timestep_{t:02d}.pt"
        _save_torch_atomically(pyg_snap, cfg.snapshots_dir / snap_filename)
        snapshot_files[t] = snap_filename

    # Build chronological split-bounded PyG graphs (train, val_cumulative, full)
    split_statistics: dict[str, Any] = {}
    split_cutoffs: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        sub = tx_df.loc[tx_df["split"] == split_name, "timestep"]
        if not sub.empty:
            split_cutoffs[split_name] = int(sub.max())

    split_specs = []
    if "train" in split_cutoffs:
        split_specs.append(("train", split_cutoffs["train"], "train_graph.pt"))
    if "val" in split_cutoffs:
        split_specs.append(("val_cumulative", split_cutoffs["val"], "val_cumulative_graph.pt"))
    split_specs.append(("full", max_t, "full_graph.pt"))

    for label_key, cutoff_t, filename in split_specs:
        logger.info("Building %s PyG graph (max_timestep=%d)...", label_key, cutoff_t)
        nx_split = (
            full_nx
            if cutoff_t == max_t
            else build_networkx_snapshot(tx_df, edges_df, max_timestep=cutoff_t)
        )
        verify_snapshot_temporal_consistency(nx_split, max_allowed_timestep=cutoff_t)
        split_statistics[label_key] = (
            global_stats if cutoff_t == max_t else compute_graph_statistics(nx_split)
        )
        pyg_split = networkx_to_pyg_data(
            nx_split,
            feature_matrix=feature_matrix,
            tx_id_to_row_idx=tx_id_to_row_idx,
        )
        _save_torch_atomically(pyg_split, cfg.splits_dir / filename)

    # Persist lightweight NetworkX reference graph for low-latency backend explorer queries
    nx_pickle_path = cfg.graphs_dir / "nx_graph.pkl"
    logger.info("Saving NetworkX graph index to %s...", nx_pickle_path.name)
    _save_pickle_atomically(full_nx, nx_pickle_path)

    # Generate sample graph visualizations
    figure_paths = generate_graph_visualizations(
        full_graph=full_nx,
        global_stats=global_stats,
        temporal_growth=temporal_growth,
        figures_dir=cfg.figures_dir,
    )

    stats_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "schema": ELLIPTIC_GRAPH_SCHEMA.to_dict(),
        "global_statistics": global_stats,
        "split_statistics": split_statistics,
        "temporal_growth": temporal_growth,
        "snapshot_files": {str(k): v for k, v in snapshot_files.items()},
        "figures": figure_paths,
        "temporal_consistency_verified": True,
    }

    _write_text_atomically(
        json.dumps(stats_report, indent=2),
        cfg.graphs_dir / "graph_statistics.json",
    )
    _write_text_atomically(
        json.dumps(stats_report, indent=2),
        cfg.reports_dir / "graph_statistics_report.json",
    )
    _write_text_atomically(
        _render_graph_markdown(stats_report),
        cfg.reports_dir / "graph_build_report.md",
    )

    manifest_payload = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "node_count": global_stats["node_count"],
        "edge_count": global_stats["edge_count"],
        "snapshot_count": len(temporal_growth),
    }
    _write_text_atomically(json.dumps(manifest_payload, indent=2), manifest_path)

    elapsed = round(time.perf_counter() - start_time, 2)
    logger.info("Phase 2 graph construction completed in %.2fs.", elapsed)
    return stats_report


def load_graph_statistics(config: Phase2Config | None = None) -> dict[str, Any] | None:
    """Read saved Phase 2 graph statistics if available."""
    cfg = config or load_phase2_config()
    path = cfg.graphs_dir / "graph_statistics.json"
    if not _is_phase2_ready(cfg) or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_cached_nx_graph(cfg: Phase2Config) -> nx.DiGraph:
    if not _is_phase2_ready(cfg):
        raise GraphNotBuiltError(
            "Temporal transaction graph has not been built yet. Run Phase 2 graph build first."
        )
    nx_path = cfg.graphs_dir / "nx_graph.pkl"
    mtime_ns = nx_path.stat().st_mtime_ns
    cache_key = (str(nx_path.resolve()), mtime_ns)
    if cache_key not in _NX_GRAPH_CACHE:
        with nx_path.open("rb") as handle:
            graph = pickle.load(handle)
        _NX_GRAPH_CACHE.clear()
        _NX_GRAPH_CACHE[cache_key] = graph
    return _NX_GRAPH_CACHE[cache_key]


def _serialize_subgraph(
    graph: nx.DiGraph,
    selected_nodes: list[int],
    center_tx_id: int | None = None,
    max_timestep: int | None = None,
) -> dict[str, Any]:
    node_set = set(selected_nodes)
    nodes_payload: list[dict[str, Any]] = []
    for node_id in selected_nodes:
        attrs = graph.nodes[node_id]
        nodes_payload.append(
            {
                "tx_id": int(node_id),
                "timestep": int(attrs["timestep"]),
                "split": str(attrs["split"]),
                "label": str(attrs["label"]),
                "is_labeled": bool(attrs["is_labeled"]),
                "in_degree": int(graph.in_degree(node_id)),
                "out_degree": int(graph.out_degree(node_id)),
                "is_center": (node_id == center_tx_id),
            }
        )

    edges_payload: list[dict[str, Any]] = []
    for u in selected_nodes:
        for v in graph.successors(u):
            if v not in node_set:
                continue
            e_attrs = graph.edges[u, v]
            eff_t = int(e_attrs.get("effective_timestep", graph.nodes[v]["timestep"]))
            if max_timestep is not None and eff_t > max_timestep:
                continue
            edges_payload.append(
                {
                    "id": f"{u}->{v}",
                    "source": int(u),
                    "target": int(v),
                    "src_timestep": int(e_attrs.get("src_timestep", graph.nodes[u]["timestep"])),
                    "dst_timestep": int(e_attrs.get("dst_timestep", graph.nodes[v]["timestep"])),
                    "effective_timestep": eff_t,
                    "is_cross_timestep": bool(e_attrs.get("is_cross_timestep", False)),
                }
            )

    return {
        "nodes": nodes_payload,
        "edges": edges_payload,
        "node_count": len(nodes_payload),
        "edge_count": len(edges_payload),
    }


def query_neighborhood(
    config: Phase2Config | None = None,
    tx_id: int = 0,
    hops: int = 2,
    max_nodes: int = 100,
    max_timestep: int | None = None,
) -> dict[str, Any]:
    """Extract a temporally consistent k-hop neighborhood around a transaction node."""
    cfg = config or load_phase2_config()
    graph = _load_cached_nx_graph(cfg)

    if tx_id not in graph:
        raise KeyError(f"Transaction ID {tx_id} was not found in the transaction graph.")

    center_t = int(graph.nodes[tx_id]["timestep"])
    if max_timestep is not None and center_t > max_timestep:
        raise ValueError(
            f"Transaction {tx_id} occurs at timestep {center_t}, beyond max_timestep={max_timestep}."
        )

    visited: set[int] = {tx_id}
    ordered: list[int] = [tx_id]
    queue: deque[tuple[int, int]] = deque([(tx_id, 0)])

    while queue and len(ordered) < max_nodes:
        current, depth = queue.popleft()
        if depth >= hops:
            continue
        neighbors = list(graph.successors(current)) + list(graph.predecessors(current))
        for nbr in neighbors:
            if nbr in visited:
                continue
            nbr_t = int(graph.nodes[nbr]["timestep"])
            if max_timestep is not None and nbr_t > max_timestep:
                continue
            visited.add(nbr)
            ordered.append(nbr)
            queue.append((nbr, depth + 1))
            if len(ordered) >= max_nodes:
                break

    sub_data = _serialize_subgraph(
        graph,
        selected_nodes=ordered,
        center_tx_id=tx_id,
        max_timestep=max_timestep,
    )
    return {
        "mode": "neighborhood",
        "center_tx_id": tx_id,
        "hops": hops,
        "max_timestep": max_timestep,
        "truncated": len(ordered) >= max_nodes,
        **sub_data,
    }


def query_timestep_snapshot(
    config: Phase2Config | None = None,
    timestep: int = 1,
    max_nodes: int = 120,
) -> dict[str, Any]:
    """Return snapshot statistics and a connected sample subgraph for a given timestep."""
    cfg = config or load_phase2_config()
    graph = _load_cached_nx_graph(cfg)
    stats_report = load_graph_statistics(cfg)
    assert stats_report is not None

    ts_nodes = [
        n for n, attrs in graph.nodes(data=True) if int(attrs["timestep"]) == timestep
    ]
    if not ts_nodes:
        raise KeyError(f"No transactions found at timestep {timestep}.")

    # Pick highest-degree illicit or connected node as BFS seed so snapshot view shows real edges
    ts_nodes_sorted = sorted(
        ts_nodes,
        key=lambda n: (
            1 if graph.nodes[n]["label"] == "illicit" else 0,
            graph.degree(n),
        ),
        reverse=True,
    )
    seed = ts_nodes_sorted[0]
    visited: set[int] = {seed}
    ordered: list[int] = [seed]
    queue: deque[int] = deque([seed])
    ts_set = set(ts_nodes)

    while queue and len(ordered) < max_nodes:
        cur = queue.popleft()
        for nbr in list(graph.successors(cur)) + list(graph.predecessors(cur)):
            if nbr in ts_set and nbr not in visited:
                visited.add(nbr)
                ordered.append(nbr)
                queue.append(nbr)
                if len(ordered) >= max_nodes:
                    break

    # Top up with highest-degree nodes in that timestep if component was small
    if len(ordered) < min(max_nodes, len(ts_nodes)):
        for cand in ts_nodes_sorted:
            if cand not in visited:
                visited.add(cand)
                ordered.append(cand)
                if len(ordered) >= max_nodes:
                    break

    sub_data = _serialize_subgraph(
        graph,
        selected_nodes=ordered,
        center_tx_id=seed,
        max_timestep=timestep,
    )
    snap_summary = next(
        (row for row in stats_report["temporal_growth"] if row["timestep"] == timestep),
        None,
    )
    return {
        "mode": "snapshot",
        "timestep": timestep,
        "seed_tx_id": seed,
        "total_snapshot_nodes": len(ts_nodes),
        "truncated": len(ordered) < len(ts_nodes),
        "snapshot_summary": snap_summary,
        **sub_data,
    }


def get_sample_seed_nodes(
    config: Phase2Config | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Return representative connected transactions across labels for quick graph exploration."""
    cfg = config or load_phase2_config()
    graph = _load_cached_nx_graph(cfg)

    seeds: list[dict[str, Any]] = []
    per_label = max(1, limit // 3)
    for target_label in ("illicit", "licit", "unknown"):
        candidates = [
            (n, graph.degree(n))
            for n, attrs in graph.nodes(data=True)
            if attrs.get("label") == target_label and 2 <= graph.degree(n) <= 40
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        for node_id, deg in candidates[:per_label]:
            attrs = graph.nodes[node_id]
            seeds.append(
                {
                    "tx_id": int(node_id),
                    "timestep": int(attrs["timestep"]),
                    "split": str(attrs["split"]),
                    "label": str(attrs["label"]),
                    "total_degree": int(deg),
                }
            )
    return seeds[:limit]
