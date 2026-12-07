"""Unit tests for Phase 5 suspicious group extraction, motifs, and evaluation."""

import json
from pathlib import Path
import pickle
import sys

import networkx as nx
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.group_analysis import (  # noqa: E402
    GroupDataNotReadyError,
    Phase5Config,
    compute_group_features_and_score,
    extract_suspicious_and_control_groups,
    get_group_detail,
    get_groups_status,
    list_groups,
    run_phase5_group_pipeline,
)


def _seed_synthetic_graph_and_preds(tmp_path: Path) -> Phase5Config:
    graphs_dir = tmp_path / "processed" / "graphs"
    gnn_dir = tmp_path / "processed" / "models" / "gnn"
    groups_dir = tmp_path / "processed" / "groups"
    reports_dir = tmp_path / "reports"
    figures_dir = reports_dir / "figures"

    graphs_dir.mkdir(parents=True, exist_ok=True)
    gnn_dir.mkdir(parents=True, exist_ok=True)

    g = nx.DiGraph()
    # Suspicious cluster 1 (tx 1..5): cyclic + diamond + high-risk
    for n, lbl in ((1, "illicit"), (2, "illicit"), (3, "unknown"), (4, "illicit"), (5, "licit")):
        g.add_node(n, tx_id=n, timestep=1, split="train", label=lbl, is_labeled=(lbl != "unknown"))
    g.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 1), (1, 3), (2, 5)])

    # Benign control cluster 2 (tx 10..13): low risk connected component
    for n in (10, 11, 12, 13):
        g.add_node(n, tx_id=n, timestep=2, split="test", label="licit", is_labeled=True)
    g.add_edges_from([(10, 11), (11, 12), (12, 13)])

    with (graphs_dir / "nx_graph.pkl").open("wb") as f:
        pickle.dump(g, f)
    (graphs_dir / "_phase2_manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    preds = pd.DataFrame(
        [
            {"tx_id": 1, "timestep": 1, "split": "train", "label": "illicit", "is_labeled": True, "prob_gat": 0.92, "prob_graphsage": 0.89},
            {"tx_id": 2, "timestep": 1, "split": "train", "label": "illicit", "is_labeled": True, "prob_gat": 0.88, "prob_graphsage": 0.85},
            {"tx_id": 3, "timestep": 1, "split": "train", "label": "unknown", "is_labeled": False, "prob_gat": 0.45, "prob_graphsage": 0.50},
            {"tx_id": 4, "timestep": 1, "split": "train", "label": "illicit", "is_labeled": True, "prob_gat": 0.90, "prob_graphsage": 0.91},
            {"tx_id": 5, "timestep": 1, "split": "train", "label": "licit", "is_labeled": True, "prob_gat": 0.20, "prob_graphsage": 0.15},
            {"tx_id": 10, "timestep": 2, "split": "test", "label": "licit", "is_labeled": True, "prob_gat": 0.10, "prob_graphsage": 0.08},
            {"tx_id": 11, "timestep": 2, "split": "test", "label": "licit", "is_labeled": True, "prob_gat": 0.12, "prob_graphsage": 0.09},
            {"tx_id": 12, "timestep": 2, "split": "test", "label": "licit", "is_labeled": True, "prob_gat": 0.07, "prob_graphsage": 0.11},
            {"tx_id": 13, "timestep": 2, "split": "test", "label": "licit", "is_labeled": True, "prob_gat": 0.05, "prob_graphsage": 0.06},
        ]
    )
    preds.to_csv(gnn_dir / "gnn_predictions.csv", index=False)
    (gnn_dir / "_phase4_manifest.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    return Phase5Config(
        graphs_dir=graphs_dir,
        gnn_dir=gnn_dir,
        groups_dir=groups_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed_prob_threshold=0.70,
        min_group_size=3,
        max_group_size=30,
        max_suspicious_groups=20,
        max_control_groups=10,
        include_1hop_bridges=True,
    )


def test_cycle_and_diamond_motif_detection_without_label_leakage() -> None:
    sub = nx.DiGraph()
    for n in (1, 2, 3, 4):
        sub.add_node(n, tx_id=n, timestep=1, split="test", label="licit", is_labeled=True)
    # 1->2->3->1 cycle + 1->4->3 diamond
    sub.add_edges_from([(1, 2), (2, 3), (3, 1), (1, 4), (4, 3)])

    prob_lookup = {
        n: {"prob_gat": 0.90, "prob_graphsage": 0.85, "prob_combined": 0.90}
        for n in (1, 2, 3, 4)
    }
    res = compute_group_features_and_score("SG-TEST", "suspicious", sub, prob_lookup, high_risk_cutoff=0.70)
    assert res["features"]["is_dag"] is False
    assert res["features"]["cycle_count"] >= 1
    assert res["features"]["diamond_parallel_pairs"] >= 1
    # Even though true labels are licit, group_risk_score uses predictions + topology only
    assert res["group_risk_score"] > 0.70
    assert res["posthoc_evaluation"]["known_illicit"] == 0
    assert res["posthoc_evaluation"]["known_licit"] == 4


def test_pipeline_separates_suspicious_and_control_regions(tmp_path: Path) -> None:
    cfg = Phase5Config(
        graphs_dir=tmp_path / "missing",
        gnn_dir=tmp_path / "missing_gnn",
        groups_dir=tmp_path / "groups",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed_prob_threshold=0.70,
        min_group_size=3,
        max_group_size=30,
        max_suspicious_groups=10,
        max_control_groups=10,
        include_1hop_bridges=True,
    )
    with pytest.raises(GroupDataNotReadyError):
        run_phase5_group_pipeline(cfg)

    cfg = _seed_synthetic_graph_and_preds(tmp_path)
    report = run_phase5_group_pipeline(cfg)

    status = get_groups_status(cfg)
    assert status["groups_ready"] is True
    assert status["explicit_group_labels_available"] is False
    assert status["suspicious_group_count"] == 1
    assert status["control_group_count"] == 1

    ev = report["evaluation"]
    assert ev["explicit_group_labels_available"] is False
    assert ev["suspicious_summary"]["mean_group_risk_score"] > ev["control_summary"]["mean_group_risk_score"]
    # Bridge node 3 ('unknown') must be surfaced inside the suspicious group via 1-hop bridge rule
    assert ev["group_vs_transaction_comparison"]["unknown_nodes_surfaced_in_groups"] == 1

    susp_list = list_groups(cfg, group_type="suspicious")
    assert susp_list["total_matching"] == 1
    detail = get_group_detail(cfg, susp_list["items"][0]["group_id"])
    assert {m["tx_id"] for m in detail["members"]} == {1, 2, 3, 4}

    for fig in (
        "group_risk_distribution.png",
        "group_vs_tx_comparison.png",
        "top_suspicious_group_subgraph.png",
    ):
        assert (cfg.figures_dir / fig).exists()
