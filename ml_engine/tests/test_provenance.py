"""Unit and leakage tests for Phase 6 partial observability and provenance engine."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.provenance import (
    PROVENANCE_STATES,
    Phase6Config,
    ReferenceGraphOracle,
    ReferenceLeakageError,
    assert_no_hidden_edge_leakage,
    build_observed_view_from_ledger,
    compute_graph_structural_metrics,
    get_provenance_edge_detail,
    query_provenance_edges,
    run_phase6_provenance_pipeline,
    simulate_provenance_ledger,
    summarize_ledger_states,
)


def _build_synthetic_reference_graph(num_nodes: int = 80, seed: int = 42) -> Data:
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.normal(0.0, 1.0, size=(num_nodes, 8)), dtype=torch.float32)

    tx_id = torch.arange(1000, 1000 + num_nodes, dtype=torch.long)
    n_train = num_nodes // 2
    n_val = num_nodes // 4
    n_test = num_nodes - n_train - n_val
    timesteps = torch.cat(
        [
            torch.linspace(1, 30, n_train).long(),
            torch.linspace(35, 42, n_val).long(),
            torch.linspace(43, 49, n_test).long(),
        ]
    )
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:n_train] = True
    val_mask[n_train : n_train + n_val] = True
    test_mask[n_train + n_val :] = True

    y = torch.zeros(num_nodes, dtype=torch.long)
    y[::5] = 1
    labeled_mask = torch.ones(num_nodes, dtype=torch.bool)
    labeled_mask[1::7] = False
    y[~labeled_mask] = -1

    src: list[int] = []
    dst: list[int] = []
    seen_edges: set[tuple[int, int]] = set()
    # Chain edges + unique hub edges on test nodes so selective_regional has a clear target region
    for i in range(num_nodes - 1):
        src.append(i)
        dst.append(i + 1)
        seen_edges.add((i, i + 1))
    test_start = n_train + n_val
    for hub in range(test_start, min(test_start + 5, num_nodes - 1)):
        for target in range(hub + 1, min(test_start + 18, num_nodes)):
            if (hub, target) not in seen_edges and int(timesteps[hub]) <= int(timesteps[target]):
                src.append(hub)
                dst.append(target)
                seen_edges.add((hub, target))

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        tx_id=tx_id,
        timestep=timesteps,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        labeled_mask=labeled_mask,
    )


def seed_synthetic_phase6_workspace(tmp_path: Path) -> Phase6Config:
    """Create minimal Phase 2 graph + Phase 4 GNN checkpoints for Phase 6 testing."""
    data = _build_synthetic_reference_graph()
    splits_dir = tmp_path / "data" / "processed" / "graphs" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    torch.save(data, splits_dir / "full_graph.pt")

    gnn_dir = tmp_path / "data" / "processed" / "models" / "gnn"
    gnn_dir.mkdir(parents=True, exist_ok=True)

    sage_kwargs = {"in_channels": 8, "hidden_channels": 16, "dropout": 0.1}
    sage = GraphSAGEFraudNet(**sage_kwargs)
    torch.save(
        {
            "model_key": "graphsage",
            "display_name": "GraphSAGE",
            "state_dict": sage.state_dict(),
            "model_init_kwargs": sage_kwargs,
            "threshold": 0.5,
            "feature_mean": torch.zeros(8),
            "feature_std": torch.ones(8),
            "bidirectional": True,
        },
        gnn_dir / "graphsage.pt",
    )

    gat_kwargs = {"in_channels": 8, "hidden_per_head": 4, "heads": 2, "dropout": 0.1, "attn_dropout": 0.1}
    gat = GATFraudNet(**gat_kwargs)
    torch.save(
        {
            "model_key": "gat",
            "display_name": "GAT",
            "state_dict": gat.state_dict(),
            "model_init_kwargs": gat_kwargs,
            "threshold": 0.5,
            "feature_mean": torch.zeros(8),
            "feature_std": torch.ones(8),
            "bidirectional": True,
        },
        gnn_dir / "gat.pt",
    )

    return Phase6Config(
        graphs_splits_dir=splits_dir,
        gnn_dir=gnn_dir,
        provenance_dir=tmp_path / "data" / "processed" / "provenance",
        reference_graph_dir=tmp_path / "data" / "reference",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        missing_rates=[0.05, 0.10, 0.20, 0.40],
        mechanisms=["random", "temporal_delay", "selective_regional"],
        default_active_mechanism="selective_regional",
        default_active_rate=0.20,
    )


def test_hidden_edge_leakage_prevention() -> None:
    ref_data = _build_synthetic_reference_graph()
    ledger = simulate_provenance_ledger(
        ref_data, mechanism="random", missing_rate=0.20, seed=42
    )
    oracle = ReferenceGraphOracle(reference_data=ref_data, edge_ledger_df=ledger)
    view = build_observed_view_from_ledger(ref_data, ledger)

    # Clean ObservedGraphView passes leakage check and holds fewer edges than reference
    assert_no_hidden_edge_leakage(view.observed_data, ledger)
    assert view.observed_edge_count < oracle.num_reference_edges
    assert set(view.public_ledger["state"]).issubset(set(PROVENANCE_STATES))

    # Passing the complete reference edge_index where hidden edges exist MUST raise ReferenceLeakageError
    with pytest.raises(ReferenceLeakageError):
        assert_no_hidden_edge_leakage(ref_data, ledger)

    # Re-injecting even a single hidden edge into observed_data MUST raise ReferenceLeakageError
    hidden_row = ledger[ledger["state"] != "observed"].iloc[0]
    tx_to_idx = {int(tx): idx for idx, tx in enumerate(ref_data.tx_id.numpy().tolist())}
    leaked_edge = torch.tensor(
        [[tx_to_idx[int(hidden_row["src_tx_id"])]], [tx_to_idx[int(hidden_row["dst_tx_id"])]]],
        dtype=torch.long,
    )
    tampered_data = ref_data.clone()
    tampered_data.edge_index = torch.cat([view.observed_data.edge_index, leaked_edge], dim=1)
    with pytest.raises(ReferenceLeakageError):
        assert_no_hidden_edge_leakage(tampered_data, ledger)


@pytest.mark.parametrize("rate", [0.05, 0.10, 0.20, 0.40])
@pytest.mark.parametrize("mechanism", ["random", "temporal_delay", "selective_regional"])
def test_simulation_mechanisms_and_rates(rate: float, mechanism: str) -> None:
    ref_data = _build_synthetic_reference_graph(num_nodes=100)
    high_risk = {1060, 1061, 1062}
    ledger = simulate_provenance_ledger(
        ref_data,
        mechanism=mechanism,  # type: ignore[arg-type]
        missing_rate=rate,
        seed=42,
        high_risk_tx_ids=high_risk,
    )
    summary = summarize_ledger_states(ledger)
    assert summary["total_reference_edges"] == int(ref_data.edge_index.shape[1])
    assert summary["is_simulated"] is True
    assert bool(ledger["is_simulated"].all())

    expected_hidden = int(round(int(ref_data.edge_index.shape[1]) * rate))
    assert summary["hidden_edges_count"] == expected_hidden
    assert summary["observed_edges_in_view"] + summary["hidden_edges_count"] == summary["total_reference_edges"]

    view = build_observed_view_from_ledger(ref_data, ledger)
    assert_no_hidden_edge_leakage(view.observed_data, ledger)

    struct = compute_graph_structural_metrics(view.observed_data, reference_edge_count=summary["total_reference_edges"])
    assert struct["edge_count"] == view.observed_edge_count


def test_phase6_full_pipeline_and_ledger_queries(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase6_workspace(tmp_path)
    report = run_phase6_provenance_pipeline(
        config=cfg,
        mechanism="selective_regional",
        missing_rate=0.20,
        run_benchmark=True,
    )

    assert report["disclosure"]["is_simulated"] is True
    assert (cfg.reference_graph_dir / "reference_graph.pt").exists()
    assert (cfg.provenance_dir / "observed_graph.pt").exists()
    assert (cfg.provenance_dir / "provenance_ledger.csv").exists()
    assert (cfg.reports_dir / "provenance_observability_report.json").exists()
    assert (cfg.figures_dir / "provenance_performance_degradation.png").exists()
    assert (cfg.figures_dir / "provenance_observed_vs_reference_structure.png").exists()

    # 3 mechanisms * (0% + 5, 10, 20, 40%) = 15 conditions
    conditions = report["benchmark"]["conditions"]
    assert len(conditions) == 15
    assert set(report["benchmark"]["models_evaluated"]) == {"gat", "graphsage"}

    # Verify saved observed_graph passes leakage check against persisted ledger
    import pandas as pd

    obs_loaded = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    assert_no_hidden_edge_leakage(obs_loaded, ledger_df)

    # Verify query filtering by missing/delayed/unverified/observed & edge detail lookup
    missing_q = query_provenance_edges(config=cfg, state="missing", limit=5)
    assert missing_q["available"] is True
    assert missing_q["total_matching"] > 0
    edge_id = missing_q["items"][0]["edge_id"]
    detail = get_provenance_edge_detail(config=cfg, edge_id=edge_id)
    assert detail["provenance_state"] == "missing"
    assert detail["in_observed_graph"] is False
    assert detail["disclosure"]["is_simulated"] is True
