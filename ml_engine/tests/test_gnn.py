"""Unit tests for Phase 4 GraphSAGE & GAT models, leakage guards, and explanations."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.models import (  # noqa: E402
    GATFraudNet,
    GNNDataNotReadyError,
    GraphSAGEFraudNet,
    Phase4Config,
    explain_transaction_neighborhood,
    get_gnn_status,
    predict_transaction_gnn_and_baselines,
    prepare_gnn_graphs,
    run_phase4_gnn_pipeline,
)


def _build_synthetic_split_graphs(splits_dir: Path) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 60 nodes total: 30 train (t=1,2), 15 val (t=3), 15 test (t=4)
    n_total = 60
    timesteps = np.array([1] * 15 + [2] * 15 + [3] * 15 + [4] * 15, dtype=np.int64)
    tx_ids = np.arange(1000, 1000 + n_total, dtype=np.int64)

    y = np.zeros(n_total, dtype=np.int64)
    labeled_mask = np.ones(n_total, dtype=bool)
    x = np.zeros((n_total, 8), dtype=np.float32)

    for i in range(n_total):
        if i % 5 == 0:
            y[i] = -1
            labeled_mask[i] = False
            x[i] = rng.normal(0.0, 1.0, 8)
        elif i % 5 == 1:
            y[i] = 1
            x[i] = rng.normal(2.0, 0.7, 8)
        else:
            y[i] = 0
            x[i] = rng.normal(-1.0, 0.7, 8)

    # Create intra-timestep chain edges
    edges = []
    for base in (0, 15, 30, 45):
        for j in range(14):
            edges.append((base + j, base + j + 1))

    def _make_sub_data(end_n: int) -> Data:
        sub_edges = [(u, v) for (u, v) in edges if u < end_n and v < end_n]
        edge_index = torch.tensor(sub_edges, dtype=torch.long).t().contiguous()
        t_sub = timesteps[:end_n]
        return Data(
            x=torch.from_numpy(x[:end_n].copy()),
            edge_index=edge_index,
            y=torch.from_numpy(y[:end_n].copy()),
            tx_id=torch.from_numpy(tx_ids[:end_n].copy()),
            timestep=torch.from_numpy(t_sub.copy()),
            labeled_mask=torch.from_numpy(labeled_mask[:end_n].copy()),
            train_mask=torch.from_numpy((t_sub <= 2).copy()),
            val_mask=torch.from_numpy((t_sub == 3).copy()),
            test_mask=torch.from_numpy((t_sub == 4).copy()),
            num_nodes=end_n,
        )

    torch.save(_make_sub_data(30), splits_dir / "train_graph.pt")
    torch.save(_make_sub_data(45), splits_dir / "val_cumulative_graph.pt")
    torch.save(_make_sub_data(60), splits_dir / "full_graph.pt")
    (splits_dir.parent / "_phase2_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )


def _make_phase4_config(tmp_path: Path) -> Phase4Config:
    return Phase4Config(
        processed_dir=tmp_path / "processed",
        graphs_splits_dir=tmp_path / "processed" / "graphs" / "splits",
        gnn_dir=tmp_path / "processed" / "models" / "gnn",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        bidirectional_message_passing=True,
        max_epochs=12,
        patience=5,
        sage_grid=[{"hidden_channels": 16, "dropout": 0.2, "lr": 0.01, "weight_decay": 1e-4}],
        gat_grid=[{"hidden_per_head": 8, "heads": 2, "dropout": 0.2, "attn_dropout": 0.1, "lr": 0.01, "weight_decay": 1e-4}],
    )


def test_prepare_gnn_graphs_normalizes_using_train_only(tmp_path: Path) -> None:
    splits_dir = tmp_path / "processed" / "graphs" / "splits"
    _build_synthetic_split_graphs(splits_dir)

    tr = torch.load(splits_dir / "train_graph.pt", weights_only=False)
    va = torch.load(splits_dir / "val_cumulative_graph.pt", weights_only=False)
    fu = torch.load(splits_dir / "full_graph.pt", weights_only=False)
    # Inject extreme outlier in test features; train normalization must ignore it
    fu.x[fu.test_mask] = 10000.0

    prepared = prepare_gnn_graphs(tr, va, fu)
    assert float(prepared.train_data.x.mean().abs()) < 1e-4
    assert float(prepared.feature_mean.abs().max()) < 5.0
    assert prepared.split_metadata["train_labeled_nodes"] == 24  # 30 minus 6 unknown (-1)


def test_models_forward_and_gat_attention() -> None:
    x = torch.randn(10, 8)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)

    sage = GraphSAGEFraudNet(in_channels=8, hidden_channels=16)
    sage_logits = sage(x, edge_index)
    assert sage_logits.shape == (10,)

    gat = GATFraudNet(in_channels=8, hidden_per_head=8, heads=2)
    gat_logits, attn = gat.forward_with_attention(x, edge_index, return_attention=True)
    assert gat_logits.shape == (10,)
    assert attn is not None
    att_edges, att_w = attn
    assert att_edges.shape[0] == 2
    assert att_w.shape[0] == att_edges.shape[1]


def test_full_phase4_gnn_pipeline_predictions_and_explanations(tmp_path: Path) -> None:
    cfg = _make_phase4_config(tmp_path)
    with pytest.raises(GNNDataNotReadyError):
        run_phase4_gnn_pipeline(cfg)

    _build_synthetic_split_graphs(cfg.graphs_splits_dir)
    report = run_phase4_gnn_pipeline(cfg)

    status = get_gnn_status(cfg)
    assert status["gnn_ready"] is True
    assert set(status["models"]) == {"graphsage", "gat"}
    assert len(report["models"]) == 2

    for fig in (
        "gnn_pr_curves.png",
        "gnn_confusion_matrices.png",
        "gnn_vs_baselines_comparison.png",
    ):
        assert (cfg.figures_dir / fig).exists()

    # Check separate reliability field on prediction
    pred = predict_transaction_gnn_and_baselines(cfg, tx_id=1046)
    assert pred["tx_id"] == 1046
    assert len(pred["gnn_predictions"]) == 2
    assert pred["evidence_reliability"]["status"] == "not_assessed"
    assert pred["evidence_reliability"]["is_reliability_computed"] is False

    # Check GAT & GraphSAGE neighborhood explanations
    gat_exp = explain_transaction_neighborhood(cfg, tx_id=1047, model_key="gat", hops=2)
    assert gat_exp["tx_id"] == 1047
    assert any(e["weight_type"] == "gat_attention" for e in gat_exp["edges"])
    assert gat_exp["evidence_reliability"]["status"] == "not_assessed"

    sage_exp = explain_transaction_neighborhood(cfg, tx_id=1047, model_key="graphsage", hops=2)
    assert any(e["weight_type"] == "sage_gradient_influence" for e in sage_exp["edges"])
