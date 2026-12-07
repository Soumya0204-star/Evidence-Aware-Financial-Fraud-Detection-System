"""Graph statistics, degree distributions, connected components, and growth metrics."""

from collections import Counter
from typing import Any

import networkx as nx
import numpy as np


def _summarize_degree_array(degrees: np.ndarray) -> dict[str, Any]:
    if degrees.size == 0:
        return {
            "min": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "p95": 0.0,
            "max": 0,
            "zero_degree_nodes": 0,
        }
    return {
        "min": int(np.min(degrees)),
        "mean": round(float(np.mean(degrees)), 4),
        "median": round(float(np.median(degrees)), 4),
        "std": round(float(np.std(degrees)), 4),
        "p95": round(float(np.percentile(degrees, 95)), 4),
        "max": int(np.max(degrees)),
        "zero_degree_nodes": int(np.sum(degrees == 0)),
    }


def _degree_histogram_buckets(degrees: np.ndarray) -> list[dict[str, Any]]:
    if degrees.size == 0:
        return []
    buckets = [
        ("0", (degrees == 0)),
        ("1", (degrees == 1)),
        ("2", (degrees == 2)),
        ("3-5", (degrees >= 3) & (degrees <= 5)),
        ("6-10", (degrees >= 6) & (degrees <= 10)),
        ("11-50", (degrees >= 11) & (degrees <= 50)),
        ("51+", (degrees >= 51)),
    ]
    return [
        {"bucket": name, "count": int(np.sum(mask))}
        for name, mask in buckets
    ]


def compute_graph_statistics(graph: nx.DiGraph) -> dict[str, Any]:
    """Compute structural, degree, component, and label statistics for a NetworkX DiGraph."""
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    density = float(nx.density(graph)) if num_nodes > 1 else 0.0

    label_counts = Counter(
        str(attrs.get("label", "unknown")) for _, attrs in graph.nodes(data=True)
    )

    in_deg = np.fromiter((deg for _, deg in graph.in_degree()), dtype=np.int64, count=num_nodes)
    out_deg = np.fromiter((deg for _, deg in graph.out_degree()), dtype=np.int64, count=num_nodes)
    tot_deg = in_deg + out_deg

    wcc_sizes = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    scc_sizes = sorted((len(c) for c in nx.strongly_connected_components(graph)), reverse=True)
    nontrivial_sccs = sum(1 for sz in scc_sizes if sz > 1)

    isolated_count = int(np.sum(tot_deg == 0))
    largest_wcc = wcc_sizes[0] if wcc_sizes else 0

    return {
        "node_count": int(num_nodes),
        "edge_count": int(num_edges),
        "density": round(density, 8),
        "isolated_nodes": isolated_count,
        "label_counts": {
            "illicit": int(label_counts.get("illicit", 0)),
            "licit": int(label_counts.get("licit", 0)),
            "unknown": int(label_counts.get("unknown", 0)),
        },
        "degree_distribution": {
            "in_degree": _summarize_degree_array(in_deg),
            "out_degree": _summarize_degree_array(out_deg),
            "total_degree": _summarize_degree_array(tot_deg),
            "total_degree_buckets": _degree_histogram_buckets(tot_deg),
        },
        "connected_components": {
            "weakly_connected_count": len(wcc_sizes),
            "largest_wcc_size": int(largest_wcc),
            "largest_wcc_share": round(largest_wcc / max(1, num_nodes), 6),
            "top_10_wcc_sizes": [int(sz) for sz in wcc_sizes[:10]],
            "strongly_connected_count": len(scc_sizes),
            "nontrivial_scc_count": int(nontrivial_sccs),
        },
    }


class _IncrementalUnionFind:
    """Disjoint-set tracker for fast cumulative connected component growth across timesteps."""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.size: dict[int, int] = {}
        self.component_count: int = 0
        self.largest_size: int = 0

    def add_node(self, node: int) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.size[node] = 1
            self.component_count += 1
            if self.largest_size < 1:
                self.largest_size = 1

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.component_count -= 1
        if self.size[ra] > self.largest_size:
            self.largest_size = self.size[ra]


class TemporalGrowthTracker:
    """Tracks cumulative node, edge, density, and WCC growth step by step."""

    def __init__(self) -> None:
        self._uf = _IncrementalUnionFind()
        self._cum_nodes = 0
        self._cum_edges = 0

    def step(self, snapshot_graph: nx.DiGraph, timestep: int, split: str) -> dict[str, Any]:
        for node in snapshot_graph.nodes():
            if node not in self._uf.parent:
                self._uf.add_node(int(node))
                self._cum_nodes += 1

        for u, v in snapshot_graph.edges():
            self._uf.add_node(int(u))
            self._uf.add_node(int(v))
            self._uf.union(int(u), int(v))
            self._cum_edges += 1

        cum_density = (
            self._cum_edges / (self._cum_nodes * (self._cum_nodes - 1))
            if self._cum_nodes > 1
            else 0.0
        )

        snap_stats = compute_graph_statistics(snapshot_graph)
        return {
            "timestep": int(timestep),
            "split": split,
            "snapshot_nodes": snap_stats["node_count"],
            "snapshot_edges": snap_stats["edge_count"],
            "snapshot_density": snap_stats["density"],
            "snapshot_wcc_count": snap_stats["connected_components"]["weakly_connected_count"],
            "snapshot_largest_wcc": snap_stats["connected_components"]["largest_wcc_size"],
            "snapshot_avg_total_degree": snap_stats["degree_distribution"]["total_degree"]["mean"],
            "snapshot_max_total_degree": snap_stats["degree_distribution"]["total_degree"]["max"],
            "illicit_nodes": snap_stats["label_counts"]["illicit"],
            "licit_nodes": snap_stats["label_counts"]["licit"],
            "unknown_nodes": snap_stats["label_counts"]["unknown"],
            "cumulative_nodes": self._cum_nodes,
            "cumulative_edges": self._cum_edges,
            "cumulative_density": round(float(cum_density), 8),
            "cumulative_wcc_count": self._uf.component_count,
            "cumulative_largest_wcc": self._uf.largest_size,
        }
