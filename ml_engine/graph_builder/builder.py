"""Temporal NetworkX graph construction, leakage verification, and PyG conversion."""

import logging
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from ml_engine.graph_builder.exceptions import (
    GraphConstructionError,
    TemporalGraphLeakageError,
)

logger = logging.getLogger(__name__)

LABEL_TO_INT = {
    "licit": 0,
    "illicit": 1,
    "unknown": -1,
}


def build_networkx_snapshot(
    tx_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    max_timestep: int | None = None,
    exact_timestep: int | None = None,
    feature_cols: list[str] | None = None,
    include_features: bool = False,
) -> nx.DiGraph:
    """Build a directed temporal NetworkX graph strictly bounded by timestep.

    When `exact_timestep` is set, only nodes at `timestep == exact_timestep` and
    edges whose endpoints both lie in that snapshot are included.
    When `max_timestep` is set, only nodes at `timestep <= max_timestep` and
    edges with `src_timestep <= max_timestep` and `dst_timestep <= max_timestep`
    are included, preventing future nodes or future edges from leaking in.
    """
    if exact_timestep is not None and max_timestep is not None:
        raise ValueError("Specify either exact_timestep or max_timestep, not both.")

    if exact_timestep is not None:
        node_mask = tx_df["timestep"] == exact_timestep
    elif max_timestep is not None:
        node_mask = tx_df["timestep"] <= max_timestep
    else:
        node_mask = pd.Series(True, index=tx_df.index)

    sub_nodes = tx_df.loc[node_mask]
    graph = nx.DiGraph()

    tx_ids = sub_nodes["tx_id"].astype("int64").tolist()
    timesteps = sub_nodes["timestep"].astype("int64").tolist()
    splits = sub_nodes["split"].astype(str).tolist()
    labels = sub_nodes["label"].astype(str).tolist()
    is_labeled = sub_nodes["is_labeled"].astype(bool).tolist()

    if include_features:
        f_cols = feature_cols or [c for c in sub_nodes.columns if c.startswith("feat_")]
        feat_matrix = sub_nodes[f_cols].to_numpy(dtype=np.float32, copy=False)
        node_iter: Iterable[tuple[int, dict[str, object]]] = (
            (
                tx_id,
                {
                    "tx_id": tx_id,
                    "timestep": ts,
                    "split": sp,
                    "label": lbl,
                    "is_labeled": labeled,
                    "features": feat_matrix[idx],
                },
            )
            for idx, (tx_id, ts, sp, lbl, labeled) in enumerate(
                zip(tx_ids, timesteps, splits, labels, is_labeled)
            )
        )
    else:
        node_iter = (
            (
                tx_id,
                {
                    "tx_id": tx_id,
                    "timestep": ts,
                    "split": sp,
                    "label": lbl,
                    "is_labeled": labeled,
                },
            )
            for tx_id, ts, sp, lbl, labeled in zip(
                tx_ids, timesteps, splits, labels, is_labeled
            )
        )

    graph.add_nodes_from(node_iter)

    node_time_map = dict(zip(tx_ids, timesteps))

    if len(edges_df) > 0 and len(node_time_map) > 0:
        src_arr = edges_df["src_tx_id"].astype("int64").to_numpy()
        dst_arr = edges_df["dst_tx_id"].astype("int64").to_numpy()
        valid_set = set(tx_ids)

        edge_records = []
        for s_raw, d_raw in zip(src_arr.tolist(), dst_arr.tolist()):
            if s_raw in valid_set and d_raw in valid_set:
                s_t = node_time_map[s_raw]
                d_t = node_time_map[d_raw]
                eff_t = max(s_t, d_t)
                if exact_timestep is not None and eff_t != exact_timestep:
                    continue
                if max_timestep is not None and eff_t > max_timestep:
                    continue
                edge_records.append(
                    (
                        s_raw,
                        d_raw,
                        {
                            "src_timestep": s_t,
                            "dst_timestep": d_t,
                            "effective_timestep": eff_t,
                            "is_cross_timestep": s_t != d_t,
                        },
                    )
                )
        graph.add_edges_from(edge_records)

    return graph


def verify_snapshot_temporal_consistency(
    graph: nx.DiGraph,
    max_allowed_timestep: int,
    exact_timestep: int | None = None,
) -> None:
    """Assert zero future nodes or future edges exist in a temporal snapshot."""
    for node_id, attrs in graph.nodes(data=True):
        ts = int(attrs["timestep"])
        if exact_timestep is not None and ts != exact_timestep:
            raise TemporalGraphLeakageError(
                f"Node {node_id} has timestep {ts}, expected exact timestep {exact_timestep}."
            )
        if ts > max_allowed_timestep:
            raise TemporalGraphLeakageError(
                f"Future node {node_id} (t={ts}) leaked into snapshot <= {max_allowed_timestep}."
            )

    for src, dst, attrs in graph.edges(data=True):
        if src not in graph or dst not in graph:
            raise TemporalGraphLeakageError(
                f"Edge ({src} -> {dst}) references node outside snapshot."
            )
        src_t = int(graph.nodes[src]["timestep"])
        dst_t = int(graph.nodes[dst]["timestep"])
        eff_t = int(attrs.get("effective_timestep", max(src_t, dst_t)))
        if src_t > max_allowed_timestep or dst_t > max_allowed_timestep or eff_t > max_allowed_timestep:
            raise TemporalGraphLeakageError(
                f"Future edge ({src}@{src_t} -> {dst}@{dst_t}) leaked into snapshot <= {max_allowed_timestep}."
            )


def networkx_to_pyg_data(
    graph: nx.DiGraph,
    feature_lookup: dict[int, np.ndarray] | None = None,
    feature_matrix: np.ndarray | None = None,
    tx_id_to_row_idx: dict[int, int] | None = None,
) -> Data:
    """Convert a NetworkX DiGraph snapshot into a PyTorch Geometric Data object.

    Node ordering is deterministic (sorted by `tx_id` or insertion order of
    chronologically sorted snapshots). Unknown labels are encoded as -1 and
    excluded from `labeled_mask` (never treated as licit/0).
    """
    ordered_nodes = list(graph.nodes())
    num_nodes = len(ordered_nodes)
    if num_nodes == 0:
        raise GraphConstructionError("Cannot convert an empty NetworkX graph to PyG Data.")

    node_to_idx = {tx_id: idx for idx, tx_id in enumerate(ordered_nodes)}

    timesteps = np.empty(num_nodes, dtype=np.int64)
    labels = np.empty(num_nodes, dtype=np.int64)
    labeled_mask = np.empty(num_nodes, dtype=bool)
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)

    if feature_matrix is not None and tx_id_to_row_idx is not None:
        row_indices = [tx_id_to_row_idx[tx_id] for tx_id in ordered_nodes]
        x_np = np.asarray(feature_matrix[row_indices], dtype=np.float32)
    elif feature_lookup is not None:
        x_np = np.vstack([feature_lookup[tx_id] for tx_id in ordered_nodes]).astype(
            np.float32, copy=False
        )
    else:
        first_feat = graph.nodes[ordered_nodes[0]].get("features")
        if first_feat is None:
            raise GraphConstructionError(
                "Node features are required to convert NetworkX graph to PyG Data."
            )
        x_np = np.vstack([graph.nodes[tx_id]["features"] for tx_id in ordered_nodes]).astype(
            np.float32, copy=False
        )

    for idx, tx_id in enumerate(ordered_nodes):
        attrs = graph.nodes[tx_id]
        timesteps[idx] = int(attrs["timestep"])
        lbl_str = str(attrs["label"])
        labels[idx] = LABEL_TO_INT.get(lbl_str, -1)
        is_lbl = bool(attrs["is_labeled"]) and labels[idx] in (0, 1)
        labeled_mask[idx] = is_lbl
        split_str = str(attrs["split"])
        if split_str == "train":
            train_mask[idx] = True
        elif split_str == "val":
            val_mask[idx] = True
        elif split_str == "test":
            test_mask[idx] = True

    edges_list = list(graph.edges(data=True))
    if edges_list:
        src_indices = [node_to_idx[s] for s, _, _ in edges_list]
        dst_indices = [node_to_idx[d] for _, d, _ in edges_list]
        edge_ts = [int(attrs.get("effective_timestep", graph.nodes[d]["timestep"])) for _, d, attrs in edges_list]
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_timestep = torch.tensor(edge_ts, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_timestep = torch.empty((0,), dtype=torch.long)

    data = Data(
        x=torch.from_numpy(x_np),
        edge_index=edge_index,
        y=torch.from_numpy(labels),
        tx_id=torch.tensor(ordered_nodes, dtype=torch.long),
        timestep=torch.from_numpy(timesteps),
        edge_timestep=edge_timestep,
        labeled_mask=torch.from_numpy(labeled_mask),
        train_mask=torch.from_numpy(train_mask),
        val_mask=torch.from_numpy(val_mask),
        test_mask=torch.from_numpy(test_mask),
        num_nodes=num_nodes,
    )
    data.validate(raise_on_error=True)
    return data
