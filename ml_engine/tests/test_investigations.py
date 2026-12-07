"""Unit, ranking-metric, exposure-support, and feedback-validation tests for Phase 11."""

from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.investigations import (
    Phase11Config,
    build_investigation_cases,
    compute_ranking_metrics_at_k,
    filter_validated_feedback,
    get_investigation_case_detail,
    query_investigation_cases,
    run_phase11_prioritisation_pipeline,
)
from ml_engine.provenance import run_phase6_provenance_pipeline
from ml_engine.reliability import Phase7Config, run_phase7_reliability_pipeline
from ml_engine.tests.test_provenance import seed_synthetic_phase6_workspace


def seed_synthetic_phase11_workspace(tmp_path: Path) -> Phase11Config:
    p6_cfg = seed_synthetic_phase6_workspace(tmp_path)
    run_phase6_provenance_pipeline(
        config=p6_cfg,
        mechanism="selective_regional",
        missing_rate=0.30,
        run_benchmark=False,
    )
    p7_cfg = Phase7Config(
        graphs_splits_dir=p6_cfg.graphs_splits_dir,
        gnn_dir=p6_cfg.gnn_dir,
        provenance_dir=p6_cfg.provenance_dir,
        reliability_dir=tmp_path / "data" / "processed" / "reliability",
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        num_perturbations=3,
        perturbation_drop_rate=0.20,
        coverage_weight=0.45,
        stability_weight=0.40,
        structural_weight=0.15,
        explanation_sample_size=15,
        calibration_bins=5,
        missing_rate_sweep=[0.05, 0.20],
    )
    run_phase7_reliability_pipeline(config=p7_cfg, model_key="gat")
    return Phase11Config(
        gnn_dir=p6_cfg.gnn_dir,
        groups_dir=tmp_path / "data" / "processed" / "groups",
        provenance_dir=p6_cfg.provenance_dir,
        reliability_dir=p7_cfg.reliability_dir,
        acquisition_dir=tmp_path / "data" / "processed" / "acquisition",
        investigations_dir=tmp_path / "data" / "processed" / "investigations",
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        default_capacity=15,
        capacities_sweep=[5, 15],
        weights={
            "base_risk": 0.50,
            "evidenced_risk": 0.20,
            "improvable_uncertainty": 0.20,
            "group_context": 0.10,
        },
    )


def test_exposure_only_included_when_supported_and_ranking_metrics() -> None:
    rel_df = pd.DataFrame(
        {
            "tx_id": [1, 2, 3, 4],
            "timestep": [45, 45, 45, 45],
            "split": ["test", "test", "test", "test"],
            "y_true": [1, 0, 1, 0],
            "true_label": ["illicit", "licit", "illicit", "licit"],
            "fraud_probability": [0.80, 0.80, 0.40, 0.20],
            "evidence_reliability_score": [0.90, 0.30, 0.80, 0.90],
            "coverage_score": [0.95, 0.30, 0.90, 1.00],
            "missing_incident_edges": [0, 2, 0, 0],
            "delayed_incident_edges": [0, 0, 0, 0],
            "unverified_incident_edges": [0, 0, 0, 0],
        }
    )

    cases_no_exp, exp_sup_false = build_investigation_cases(rel_df)
    assert exp_sup_false is False
    assert cases_no_exp["financial_exposure"].isna().all()
    # Tx 1 (high reliability) must rank above Tx 2 (same risk, low reliability)
    assert int(cases_no_exp.iloc[0]["tx_id"]) == 1

    cases_with_exp, exp_sup_true = build_investigation_cases(
        rel_df, exposure_by_tx={1: 100.0, 2: 50000.0, 3: 500.0, 4: 10.0}
    )
    assert exp_sup_true is True
    assert not cases_with_exp["financial_exposure"].isna().any()

    m = compute_ranking_metrics_at_k(
        y_true=np.array([1, 0, 1, 0]),
        ordered_indices=np.array([0, 1, 2, 3]),
        reliability=np.array([0.9, 0.3, 0.8, 0.9]),
        improvable_flag=np.array([False, True, False, False]),
        k=2,
    )
    assert m["precision_at_k"] == 0.5
    assert m["recall_at_k"] == 0.5
    assert m["ndcg_at_k"] > 0.5


def test_filter_validated_feedback_excludes_unvalidated_and_deferred() -> None:
    pool = [
        {"tx_id": 1, "disposition": "confirmed_suspicious_pattern", "is_validated": True, "provenance": "audit"},
        {"tx_id": 2, "disposition": "false_positive_benign", "is_validated": False, "provenance": "scratch"},
        {"tx_id": 3, "disposition": "insufficient_evidence_defer", "is_validated": True, "provenance": "audit"},
        {"tx_id": 4, "disposition": "confirmed_benign", "is_validated": True, "provenance": ""},
    ]
    accepted, excluded = filter_validated_feedback(pool)
    assert len(accepted) == 1
    assert accepted[0]["tx_id"] == 1
    assert accepted[0]["mapped_label"] == 1
    assert len(excluded) == 3


def test_phase11_pipeline_queries_and_detail(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase11_workspace(tmp_path)
    report = run_phase11_prioritisation_pipeline(config=cfg)

    assert report["exposure_supported"] is False
    assert report["total_cases"] == 80
    assert len(report["ranking_evaluation"]["rows"]) == 6  # 3 rankers * 2 capacities
    assert len(report["feedback_experiment"]["results"]) == 3
    assert (cfg.investigations_dir / "prioritised_cases.csv").exists()
    assert (cfg.reports_dir / "investigation_prioritisation_report.json").exists()
    assert (cfg.figures_dir / "investigation_ranking_comparison.png").exists()

    q = query_investigation_cases(config=cfg, capacity=10, limit=10)
    assert q["available"] is True
    assert q["total_matching"] == 10
    cid = q["items"][0]["case_id"]
    detail = get_investigation_case_detail(config=cfg, case_id=cid)
    assert detail["case_id"] == cid
    assert "DECISION-SUPPORT" in detail["decision_support_disclaimer"]
