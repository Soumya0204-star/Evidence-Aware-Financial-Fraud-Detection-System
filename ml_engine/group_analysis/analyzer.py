"""Suspicious subgraph extraction, structural motif analysis, and group risk scoring."""

from collections import deque
from itertools import islice
import logging
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _count_bounded_cycles(subgraph: nx.DiGraph, limit: int = 50) -> tuple[bool, int]:
    """Check whether subgraph is a DAG and count up to `limit` directed cycles."""
    is_dag = nx.is_directed_acyclic_graph(subgraph)
    if is_dag:
        return True, 0
    cycles = list(islice(nx.simple_cycles(subgraph), limit))
    return False, len(cycles)


def _compute_longest_directed_path(subgraph: nx.DiGraph, is_dag: bool) -> int:
    """Compute longest directed path length safely for both DAGs and cyclic graphs."""
    if subgraph.number_of_edges() == 0:
        return 0
    if is_dag:
        return int(nx.dag_longest_path_length(subgraph))

    # Bounded BFS depth on cyclic small subgraphs
    best_depth = 0
    for start in subgraph.nodes():
        depths = nx.single_source_shortest_path_length(subgraph, start, cutoff=8)
        if depths:
            best_depth = max(best_depth, max(depths.values()))
    return int(best_depth)


def _count_diamond_parallel_pairs(subgraph: nx.DiGraph) -> int:
    """Count node pairs (u, v) connected by >= 2 distinct directed paths of length <= 3.

    Captures split-and-reconverge / diamond flow patterns inside transaction DAGs.
    """
    parallel_pairs = 0
    for u in subgraph.nodes():
        reach_counts: dict[int, int] = {}
        for mid1 in subgraph.successors(u):
            reach_counts[mid1] = reach_counts.get(mid1, 0) + 1
            for mid2 in subgraph.successors(mid1):
                reach_counts[mid2] = reach_counts.get(mid2, 0) + 1
                for dst in subgraph.successors(mid2):
                    reach_counts[dst] = reach_counts.get(dst, 0) + 1
        parallel_pairs += sum(1 for target, cnt in reach_counts.items() if target != u and cnt >= 2)
    return int(parallel_pairs)


def compute_group_features_and_score(
    group_id: str,
    group_type: str,
    subgraph: nx.DiGraph,
    prob_lookup: dict[int, dict[str, float]],
    high_risk_cutoff: float,
) -> dict[str, Any]:
    """Calculate structural, prediction-based, and post-hoc evaluation metrics for one group.

    IMPORTANT: `group_risk_score` is computed strictly from GNN risk probabilities
    and graph topology—NEVER using ground-truth labels (`illicit` / `licit`).
    Ground-truth node labels (excluding `unknown`) are computed separately under
    `posthoc_evaluation` to prevent label leakage.
    """
    nodes = list(subgraph.nodes())
    n_nodes = len(nodes)
    n_edges = subgraph.number_of_edges()

    timesteps = [int(subgraph.nodes[n]["timestep"]) for n in nodes]
    splits = [str(subgraph.nodes[n]["split"]) for n in nodes]
    primary_split = max(set(splits), key=splits.count)

    # Prediction-only features (no true labels)
    node_probs = []
    high_risk_set: set[int] = set()
    for n in nodes:
        p_info = prob_lookup.get(n, {"prob_gat": 0.0, "prob_graphsage": 0.0, "prob_combined": 0.0})
        p_comb = float(p_info["prob_combined"])
        node_probs.append(p_comb)
        if p_comb >= high_risk_cutoff:
            high_risk_set.add(n)

    probs_arr = np.asarray(node_probs, dtype=np.float64)
    mean_prob = float(np.mean(probs_arr)) if n_nodes > 0 else 0.0
    max_prob = float(np.max(probs_arr)) if n_nodes > 0 else 0.0
    p90_prob = float(np.percentile(probs_arr, 90)) if n_nodes > 0 else 0.0
    high_risk_count = len(high_risk_set)
    high_risk_ratio = high_risk_count / max(1, n_nodes)

    # Edge-level & path motifs
    high_risk_pair_edges = 0
    for u, v in subgraph.edges():
        if u in high_risk_set and v in high_risk_set:
            high_risk_pair_edges += 1
    high_risk_pair_ratio = high_risk_pair_edges / max(1, n_edges)

    is_dag, cycle_count = _count_bounded_cycles(subgraph)
    longest_path = _compute_longest_directed_path(subgraph, is_dag=is_dag)
    diamond_pairs = _count_diamond_parallel_pairs(subgraph)

    # Multi-hop high-risk paths (length >= 2 connecting two high-risk nodes)
    multi_hop_hr_paths = 0
    for src in high_risk_set:
        lengths = nx.single_source_shortest_path_length(subgraph, src, cutoff=4)
        for dst, dist in lengths.items():
            if dist >= 2 and dst in high_risk_set and dst != src:
                multi_hop_hr_paths += 1

    density = float(nx.density(subgraph)) if n_nodes > 1 else 0.0
    undirected = subgraph.to_undirected()
    avg_clustering = float(nx.average_clustering(undirected)) if n_nodes >= 3 else 0.0
    triangle_count = int(sum(nx.triangles(undirected).values()) // 3) if n_nodes >= 3 else 0

    max_in_deg = max((deg for _, deg in subgraph.in_degree()), default=0)
    max_out_deg = max((deg for _, deg in subgraph.out_degree()), default=0)

    # Interpretable structural coordination signal in [0, 1]
    path_norm = min(1.0, longest_path / 5.0)
    motif_norm = min(1.0, (diamond_pairs + multi_hop_hr_paths) / max(2.0, float(n_nodes)))
    cycle_bonus = 0.15 if cycle_count > 0 else 0.0
    structural_score = min(
        1.0,
        0.40 * avg_clustering + 0.35 * path_norm + 0.25 * motif_norm + cycle_bonus,
    )

    # Group risk score in [0, 1] using prediction intensity + concentration + repeated HR interactions + structure
    group_risk_score = float(
        np.clip(
            0.35 * mean_prob
            + 0.25 * high_risk_ratio
            + 0.25 * high_risk_pair_ratio
            + 0.15 * structural_score,
            0.0,
            1.0,
        )
    )
    risk_tier = (
        "high"
        if group_risk_score >= 0.65
        else ("medium" if group_risk_score >= 0.40 else "low")
    )

    # Post-hoc evaluation against ground-truth node labels (kept separate from risk scoring)
    true_illicit = sum(1 for n in nodes if subgraph.nodes[n]["label"] == "illicit")
    true_licit = sum(1 for n in nodes if subgraph.nodes[n]["label"] == "licit")
    true_unknown = n_nodes - true_illicit - true_licit
    labeled_total = true_illicit + true_licit
    illicit_purity_labeled = (
        round(true_illicit / labeled_total, 4) if labeled_total > 0 else None
    )

    members = [
        {
            "tx_id": int(n),
            "timestep": int(subgraph.nodes[n]["timestep"]),
            "split": str(subgraph.nodes[n]["split"]),
            "true_label": str(subgraph.nodes[n]["label"]),
            "is_labeled": bool(subgraph.nodes[n]["is_labeled"]),
            "prob_gat": round(float(prob_lookup.get(n, {}).get("prob_gat", 0.0)), 6),
            "prob_graphsage": round(float(prob_lookup.get(n, {}).get("prob_graphsage", 0.0)), 6),
            "prob_combined": round(float(prob_lookup.get(n, {}).get("prob_combined", 0.0)), 6),
            "is_high_risk_node": n in high_risk_set,
            "in_degree": int(subgraph.in_degree(n)),
            "out_degree": int(subgraph.out_degree(n)),
        }
        for n in sorted(
            nodes,
            key=lambda x: prob_lookup.get(x, {}).get("prob_combined", 0.0),
            reverse=True,
        )
    ]

    edges = [
        {
            "id": f"{u}->{v}",
            "source": int(u),
            "target": int(v),
            "is_high_risk_pair": (u in high_risk_set and v in high_risk_set),
        }
        for u, v in subgraph.edges()
    ]

    return {
        "group_id": group_id,
        "group_type": group_type,
        "split": primary_split,
        "timestep_min": min(timesteps),
        "timestep_max": max(timesteps),
        "node_count": n_nodes,
        "edge_count": n_edges,
        "group_risk_score": round(group_risk_score, 4),
        "risk_tier": risk_tier,
        "features": {
            "mean_gnn_prob": round(mean_prob, 4),
            "max_gnn_prob": round(max_prob, 4),
            "p90_gnn_prob": round(p90_prob, 4),
            "high_risk_node_count": high_risk_count,
            "high_risk_node_ratio": round(high_risk_ratio, 4),
            "high_risk_pair_edges": high_risk_pair_edges,
            "high_risk_pair_ratio": round(high_risk_pair_ratio, 4),
            "longest_directed_path": longest_path,
            "multi_hop_high_risk_paths": multi_hop_hr_paths,
            "diamond_parallel_pairs": diamond_pairs,
            "subgraph_density": round(density, 6),
            "avg_clustering": round(avg_clustering, 4),
            "triangle_count": triangle_count,
            "max_in_degree": max_in_deg,
            "max_out_degree": max_out_deg,
            "is_dag": is_dag,
            "cycle_count": cycle_count,
            "structural_coordination_score": round(structural_score, 4),
        },
        "posthoc_evaluation": {
            "known_illicit": true_illicit,
            "known_licit": true_licit,
            "unknown_count": true_unknown,
            "labeled_coverage": round(labeled_total / max(1, n_nodes), 4),
            "illicit_purity_among_labeled": illicit_purity_labeled,
        },
        "evidence_reliability": {
            "status": "not_assessed",
            "score": None,
            "note": "Pending Phase 6/Reliability Engine",
        },
        "members": members,
        "edges": edges,
    }


def _bounded_bfs_cluster(
    undirected_adj: dict[int, list[int]],
    seed: int,
    allowed_nodes: set[int],
    visited: set[int],
    max_size: int,
) -> list[int]:
    """Extract one connected component bounded to `max_size` nodes."""
    visited.add(seed)
    cluster = [seed]
    queue: deque[int] = deque([seed])
    while queue and len(cluster) < max_size:
        cur = queue.popleft()
        for nbr in undirected_adj.get(cur, []):
            if nbr in allowed_nodes and nbr not in visited:
                visited.add(nbr)
                cluster.append(nbr)
                queue.append(nbr)
                if len(cluster) >= max_size:
                    break
    return cluster


def extract_suspicious_and_control_groups(
    full_graph: nx.DiGraph,
    preds_df: pd.DataFrame,
    seed_prob_threshold: float = 0.70,
    min_group_size: int = 3,
    max_group_size: int = 60,
    max_suspicious_groups: int = 150,
    max_control_groups: int = 30,
    include_1hop_bridges: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract localized suspicious groups and low-risk control connected regions.

    Never assumes an entire connected component (which in Elliptic spans up to
    7,880 nodes per timestep) is fraudulent. Instead extracts risk-seeded local
    subgraphs and contrasts them with low-risk connected control components.
    """
    prob_cols_present = [c for c in ("prob_gat", "prob_graphsage") if c in preds_df.columns]
    if not prob_cols_present:
        raise ValueError("GNN prediction columns (`prob_gat` / `prob_graphsage`) are required.")

    p_gat = preds_df["prob_gat"].to_numpy() if "prob_gat" in preds_df.columns else preds_df[prob_cols_present[0]].to_numpy()
    p_sage = preds_df["prob_graphsage"].to_numpy() if "prob_graphsage" in preds_df.columns else preds_df[prob_cols_present[0]].to_numpy()
    p_comb = np.maximum(p_gat, p_sage)

    tx_ids = preds_df["tx_id"].astype("int64").to_numpy()
    prob_lookup: dict[int, dict[str, float]] = {
        int(tx): {
            "prob_gat": float(pg),
            "prob_graphsage": float(ps),
            "prob_combined": float(pc),
        }
        for tx, pg, ps, pc in zip(tx_ids, p_gat, p_sage, p_comb)
    }

    # Pre-build fast undirected adjacency
    undirected_adj: dict[int, list[int]] = {}
    for u, v in full_graph.edges():
        undirected_adj.setdefault(int(u), []).append(int(v))
        undirected_adj.setdefault(int(v), []).append(int(u))

    high_risk_nodes = {
        tx for tx, info in prob_lookup.items() if info["prob_combined"] >= seed_prob_threshold and tx in full_graph
    }

    # Optionally include 1-hop bridge nodes that connect >= 2 distinct high-risk nodes
    candidate_nodes = set(high_risk_nodes)
    if include_1hop_bridges:
        for hr in high_risk_nodes:
            for nbr in undirected_adj.get(hr, []):
                if nbr not in high_risk_nodes:
                    hr_nbrs = sum(1 for nn in undirected_adj.get(nbr, []) if nn in high_risk_nodes)
                    if hr_nbrs >= 2:
                        candidate_nodes.add(nbr)

    # Sort seeds descending by predicted risk so highest-risk clusters form first
    seeds_sorted = sorted(
        high_risk_nodes,
        key=lambda n: prob_lookup[n]["prob_combined"],
        reverse=True,
    )

    visited_susp: set[int] = set()
    suspicious_raw_clusters: list[list[int]] = []
    for seed in seeds_sorted:
        if seed in visited_susp:
            continue
        cluster = _bounded_bfs_cluster(
            undirected_adj=undirected_adj,
            seed=seed,
            allowed_nodes=candidate_nodes,
            visited=visited_susp,
            max_size=max_group_size,
        )
        if len(cluster) >= min_group_size:
            suspicious_raw_clusters.append(cluster)

    suspicious_groups: list[dict[str, Any]] = []
    for idx, nodes_list in enumerate(suspicious_raw_clusters, start=1):
        sub = full_graph.subgraph(nodes_list)
        if sub.number_of_edges() == 0:
            continue
        g_dict = compute_group_features_and_score(
            group_id=f"SG-{idx:04d}",
            group_type="suspicious",
            subgraph=sub,
            prob_lookup=prob_lookup,
            high_risk_cutoff=seed_prob_threshold,
        )
        suspicious_groups.append(g_dict)

    suspicious_groups.sort(
        key=lambda g: (g["group_risk_score"], g["features"]["high_risk_node_count"]),
        reverse=True,
    )
    suspicious_groups = suspicious_groups[:max_suspicious_groups]

    # Extract matched low-risk connected control components (proving not all components are fraud)
    low_risk_nodes = {
        tx
        for tx, info in prob_lookup.items()
        if info["prob_combined"] < 0.30 and tx in full_graph and tx not in candidate_nodes
    }
    low_risk_seeds = sorted(
        low_risk_nodes,
        key=lambda n: len(undirected_adj.get(n, [])),
        reverse=True,
    )
    visited_ctrl: set[int] = set()
    control_groups: list[dict[str, Any]] = []
    for seed in low_risk_seeds:
        if len(control_groups) >= max_control_groups:
            break
        if seed in visited_ctrl:
            continue
        cluster = _bounded_bfs_cluster(
            undirected_adj=undirected_adj,
            seed=seed,
            allowed_nodes=low_risk_nodes,
            visited=visited_ctrl,
            max_size=min(max_group_size, 25),
        )
        if len(cluster) >= min_group_size:
            sub = full_graph.subgraph(cluster)
            if sub.number_of_edges() > 0:
                control_groups.append(
                    compute_group_features_and_score(
                        group_id=f"CG-{len(control_groups) + 1:04d}",
                        group_type="control",
                        subgraph=sub,
                        prob_lookup=prob_lookup,
                        high_risk_cutoff=seed_prob_threshold,
                    )
                )

    logger.info(
        "Extracted %d suspicious groups and %d control connected regions.",
        len(suspicious_groups),
        len(control_groups),
    )
    return suspicious_groups, control_groups
