"""Unit, isolation, calibration, and pipeline tests for Phase 7 evidence reliability."""

from pathlib import Path

import numpy as np
import torch

from ml_engine.models.gnn import GATFraudNet
from ml_engine.provenance import (
    Phase6Config,
    build_observed_view_from_ledger,
    run_phase6_provenance_pipeline,
    simulate_provenance_ledger,
)
from ml_engine.reliability import (
    Phase7Config,
    assess_node_reliability,
    compute_calibration_metrics,
    compute_node_evidence_coverage,
    evaluate_perturbation_stability,
    get_transaction_reliability_detail,
    query_node_reliability,
    run_phase7_reliability_pipeline,
)
from ml_engine.tests.test_provenance import (
    _build_synthetic_reference_graph,
    seed_synthetic_phase6_workspace,
)


def seed_synthetic_phase7_workspace(tmp_path: Path) -> Phase7Config:
    """Create Phase 2 + Phase 4 + Phase 6 synthetic artifacts for Phase 7 testing."""
    p6_cfg: Phase6Config = seed_synthetic_phase6_workspace(tmp_path)
    run_phase6_provenance_pipeline(
        config=p6_cfg,
        mechanism="selective_regional",
        missing_rate=0.20,
        run_benchmark=False,
    )
    return Phase7Config(
        graphs_splits_dir=p6_cfg.graphs_splits_dir,
        gnn_dir=p6_cfg.gnn_dir,
        provenance_dir=p6_cfg.provenance_dir,
        reliability_dir=tmp_path / "data" / "processed" / "reliability",
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        num_perturbations=4,
        perturbation_drop_rate=0.20,
        coverage_weight=0.45,
        stability_weight=0.40,
        structural_weight=0.15,
        explanation_sample_size=20,
        calibration_bins=5,
        missing_rate_sweep=[0.05, 0.10, 0.20, 0.40],
    )


def test_calibration_metrics_exact_behavior() -> None:
    y_true = np.array([1, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
    cal = compute_calibration_metrics(y_true, y_prob, num_bins=5)
    assert cal["sample_count"] == 4
    assert np.isclose(cal["brier_score"], (0.1**2 + 0.2**2 + 0.2**2 + 0.1**2) / 4.0, atol=1e-5)
    assert cal["ece"] < 0.20


def test_high_fraud_probability_with_low_reliability_is_representable() -> None:
    """Verify fraud risk probability and evidence reliability are genuinely decoupled."""
    ref_data = _build_synthetic_reference_graph(num_nodes=80)
    # Remove 40% of edges AND explicitly isolate tx 1000's edges as missing
    ledger = simulate_provenance_ledger(
        ref_data, mechanism="selective_regional", missing_rate=0.40, seed=42
    )
    ledger.loc[
        (ledger["src_tx_id"] == 1000) | (ledger["dst_tx_id"] == 1000),
        "state",
    ] = "missing"
    view = build_observed_view_from_ledger(ref_data, ledger)

    # Set up GAT with positive bias on skip layer so fraud prob is high (~0.85) even for isolated nodes
    gat = GATFraudNet(in_channels=8, hidden_per_head=4, heads=2, dropout=0.0, attn_dropout=0.0)
    with torch.no_grad():
        gat.head.bias.fill_(2.0)
    gat.eval()

    cov = compute_node_evidence_coverage(view)
    stab = evaluate_perturbation_stability(
        observed_view=view,
        x_norm=view.observed_data.x.float(),
        model=gat,
        threshold=0.50,
        num_perturbations=4,
        drop_rate=0.20,
        seed=42,
    )
    rel_df = assess_node_reliability(
        observed_view=view,
        stability_metrics=stab,
        coverage_metrics=cov,
        threshold=0.50,
    )

    isolated_missing = rel_df[
        (rel_df["observed_incident_edges"] == 0)
        & ((rel_df["missing_incident_edges"] + rel_df["delayed_incident_edges"] + rel_df["unverified_incident_edges"]) > 0)
    ]
    assert len(isolated_missing) > 0
    sample_row = isolated_missing.iloc[0]
    assert sample_row["fraud_probability"] > 0.70
    assert sample_row["evidence_reliability_score"] < 0.50
    assert sample_row["risk_reliability_quadrant"] == "high_risk_low_reliability"


def test_phase7_pipeline_isolated_from_reference_graph(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase7_workspace(tmp_path)
    # Physically delete reference_graph.pt and full_graph.pt to prove Phase 7 active
    # reliability computation operates strictly on ObservedGraphView
    ref_pt = tmp_path / "data" / "reference" / "reference_graph.pt"
    if ref_pt.exists():
        ref_pt.unlink()
    full_pt = cfg.graphs_splits_dir / "full_graph.pt"
    if full_pt.exists():
        full_pt.unlink()

    report = run_phase7_reliability_pipeline(config=cfg, model_key="gat")
    assert report["model_key"] == "gat"
    assert len(report["missingness_comparison"]) == 4
    assert (cfg.reliability_dir / "node_reliability.csv").exists()
    assert (cfg.reports_dir / "reliability_assessment_report.json").exists()
    assert (cfg.figures_dir / "reliability_vs_risk_scatter.png").exists()
    assert (cfg.figures_dir / "reliability_calibration_curve.png").exists()
    assert (cfg.figures_dir / "reliability_missingness_comparison.png").exists()

    dep_query = query_node_reliability(config=cfg, dependent_only=True, limit=10)
    assert dep_query["available"] is True
    assert dep_query["total_matching"] > 0

    tx_id = int(dep_query["items"][0]["tx_id"])
    detail = get_transaction_reliability_detail(config=cfg, tx_id=tx_id)
    assert detail["tx_id"] == tx_id
    assert len(detail["supporting_region"]["nodes"]) >= 1
    assert len(detail["supporting_region"]["edges"]) >= 1
