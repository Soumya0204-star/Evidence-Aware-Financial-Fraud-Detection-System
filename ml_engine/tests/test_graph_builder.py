"""Unit tests for Phase 2 temporal transaction graph construction and PyG conversion."""

import json
from pathlib import Path
import sys

import networkx as nx
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.graph_builder import (  # noqa: E402
    ELLIPTIC_GRAPH_SCHEMA,
    GraphConstructionError,
    Phase2Config,
    TemporalGraphLeakageError,
    build_networkx_snapshot,
    compute_graph_statistics,
    get_graph_status,
    get_sample_seed_nodes,
    networkx_to_pyg_data,
    query_neighborhood,
    query_timestep_snapshot,
    run_phase2_pipeline,
    verify_snapshot_temporal_consistency,
)


def _write_phase1_fixtures(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    # 8 transactions across timesteps 1..4 (train: t1-t2, val: t3, test: t4)
    tx_df = pd.DataFrame(
        {
            "tx_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "timestep": [1, 1, 2, 2, 3, 3, 4, 4],
            "split": ["train", "train", "train", "train", "val", "val", "test", "test"],
            "label": [
                "illicit",
                "licit",
                "unknown",
                "licit",
                "illicit",
                "unknown",
                "licit",
                "illicit",
            ],
            "is_labeled": [True, True, False, True, True, False, True, True],
            "feat_1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "feat_2": [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8],
        }
    )
    edges_df = pd.DataFrame(
        {
            "src_tx_id": [1, 3, 1, 5, 4, 7],
            "dst_tx_id": [2, 4, 3, 6, 5, 8],
        }
    )
    tx_df.to_csv(processed_dir / "transactions_clean.csv", index=False)
    edges_df.to_csv(processed_dir / "edges_clean.csv", index=False)
    (processed_dir / "_phase1_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )


def _make_phase2_config(tmp_path: Path) -> Phase2Config:
    graphs_dir = tmp_path / "processed" / "graphs"
    return Phase2Config(
        processed_dir=tmp_path / "processed",
        graphs_dir=graphs_dir,
        snapshots_dir=graphs_dir / "snapshots",
        splits_dir=graphs_dir / "splits",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
    )


def test_schema_documents_transaction_only_and_rejects_invented_entities() -> None:
    schema = ELLIPTIC_GRAPH_SCHEMA.to_dict()
    assert schema["node_types"] == ("transaction",)
    assert schema["edge_types"] == ("transaction_flow",)
    unsupported = {item["entity"]: item["status"] for item in schema["unsupported_entities"]}
    assert unsupported["Account / Wallet"] == "NOT_SUPPORTED"
    assert unsupported["Merchant"] == "NOT_SUPPORTED"
    assert unsupported["Device / IP"] == "NOT_SUPPORTED"


def test_temporal_snapshot_prevents_future_edges_and_nodes(tmp_path: Path) -> None:
    _write_phase1_fixtures(tmp_path / "processed")
    tx_df = pd.read_csv(tmp_path / "processed" / "transactions_clean.csv")
    edges_df = pd.read_csv(tmp_path / "processed" / "edges_clean.csv")

    # Cutoff at t=2 must exclude nodes 5,6,7,8 AND future edge (4 -> 5) and (1 -> 3)?
    # Note: 1->3 has src t=1, dst t=2 -> allowed in cumulative t<=2, excluded in exact t=1!
    cum_t2 = build_networkx_snapshot(tx_df, edges_df, max_timestep=2)
    verify_snapshot_temporal_consistency(cum_t2, max_allowed_timestep=2)
    assert set(cum_t2.nodes()) == {1, 2, 3, 4}
    assert cum_t2.has_edge(1, 3)
    assert not cum_t2.has_edge(4, 5)

    snap_t1 = build_networkx_snapshot(tx_df, edges_df, exact_timestep=1)
    verify_snapshot_temporal_consistency(snap_t1, max_allowed_timestep=1, exact_timestep=1)
    assert set(snap_t1.nodes()) == {1, 2}
    assert snap_t1.has_edge(1, 2)
    assert not snap_t1.has_edge(1, 3)


def test_temporal_consistency_checker_raises_on_leaked_future_edge() -> None:
    bad = nx.DiGraph()
    bad.add_node(1, tx_id=1, timestep=1, split="train", label="illicit", is_labeled=True)
    bad.add_node(9, tx_id=9, timestep=5, split="test", label="licit", is_labeled=True)
    bad.add_edge(1, 9, src_timestep=1, dst_timestep=5, effective_timestep=5)

    with pytest.raises(TemporalGraphLeakageError):
        verify_snapshot_temporal_consistency(bad, max_allowed_timestep=2)


def test_networkx_to_pyg_conversion_and_unknown_label_mask(tmp_path: Path) -> None:
    _write_phase1_fixtures(tmp_path / "processed")
    tx_df = pd.read_csv(tmp_path / "processed" / "transactions_clean.csv")
    edges_df = pd.read_csv(tmp_path / "processed" / "edges_clean.csv")

    nx_graph = build_networkx_snapshot(tx_df, edges_df, include_features=True)
    pyg_data = networkx_to_pyg_data(nx_graph)

    assert pyg_data.num_nodes == 8
    assert pyg_data.x.shape == (8, 2)
    assert pyg_data.edge_index.shape == (2, 6)
    assert pyg_data.x.dtype == torch.float32
    # Unknown nodes (tx 3 and tx 6) must be -1 and excluded from labeled_mask
    y_list = pyg_data.y.tolist()
    mask_list = pyg_data.labeled_mask.tolist()
    tx_list = pyg_data.tx_id.tolist()
    for tx_id, y_val, is_lbl in zip(tx_list, y_list, mask_list):
        if tx_id in (3, 6):
            assert y_val == -1
            assert is_lbl is False
        else:
            assert y_val in (0, 1)
            assert is_lbl is True


def test_graph_statistics_exact_counts() -> None:
    g = nx.DiGraph()
    g.add_node(1, label="illicit")
    g.add_node(2, label="licit")
    g.add_node(3, label="unknown")
    g.add_edge(1, 2)
    stats = compute_graph_statistics(g)
    assert stats["node_count"] == 3
    assert stats["edge_count"] == 1
    assert stats["isolated_nodes"] == 1
    assert stats["connected_components"]["weakly_connected_count"] == 2
    assert stats["connected_components"]["largest_wcc_size"] == 2


def test_full_phase2_pipeline_artifacts_and_queries(tmp_path: Path) -> None:
    cfg = _make_phase2_config(tmp_path)
    with pytest.raises(GraphConstructionError):
        run_phase2_pipeline(cfg)

    _write_phase1_fixtures(cfg.processed_dir)
    report = run_phase2_pipeline(cfg)

    assert report["global_statistics"]["node_count"] == 8
    assert report["global_statistics"]["edge_count"] == 6
    assert len(report["temporal_growth"]) == 4

    status = get_graph_status(cfg)
    assert status["graph_ready"] is True
    assert status["snapshot_count"] == 4

    # Verify serialized PyG snapshots & split graphs
    for t in range(1, 5):
        snap_pt = cfg.snapshots_dir / f"timestep_{t:02d}.pt"
        assert snap_pt.exists()
        loaded = torch.load(snap_pt, weights_only=False)
        assert int(loaded.timestep.max()) == t

    train_pt = torch.load(cfg.splits_dir / "train_graph.pt", weights_only=False)
    assert int(train_pt.timestep.max()) == 2
    assert train_pt.num_nodes == 4

    # Verify neighborhood query respects max_timestep cutoff
    nbr_full = query_neighborhood(cfg, tx_id=4, hops=1)
    assert {n["tx_id"] for n in nbr_full["nodes"]} == {3, 4, 5}

    nbr_cutoff = query_neighborhood(cfg, tx_id=4, hops=1, max_timestep=2)
    assert {n["tx_id"] for n in nbr_cutoff["nodes"]} == {3, 4}

    snap_q = query_timestep_snapshot(cfg, timestep=1)
    assert snap_q["node_count"] == 2

    seeds = get_sample_seed_nodes(cfg, limit=6)
    assert len(seeds) >= 1
