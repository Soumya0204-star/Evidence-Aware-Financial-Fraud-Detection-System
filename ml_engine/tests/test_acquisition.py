"""Unit, verification-gate, label-free scoring, and benchmark tests for Phase 8 acquisition."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml_engine.acquisition import (
    Phase8Config,
    UtilityWeights,
    compute_candidate_features_and_utilities,
    execute_acquisition_episode,
    query_acquisition_candidates,
    reset_acquisition_workspace,
    run_phase8_acquisition_experiments,
    select_candidates_under_budget,
    verify_retrieved_evidence_record,
)
from ml_engine.acquisition.experiments import _summarize_state_metrics
from ml_engine.acquisition.pipeline import _build_reference_oracle, _load_gnn_bundle
from ml_engine.provenance import (
    assert_no_hidden_edge_leakage,
    run_phase6_provenance_pipeline,
)
from ml_engine.reliability import Phase7Config, run_phase7_reliability_pipeline
from ml_engine.tests.test_provenance import seed_synthetic_phase6_workspace


def seed_synthetic_phase8_workspace(tmp_path: Path) -> Phase8Config:
    """Create Phase 2 + Phase 4 + Phase 6 + Phase 7 artifacts for Phase 8 tests."""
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

    return Phase8Config(
        gnn_dir=p6_cfg.gnn_dir,
        groups_dir=tmp_path / "data" / "processed" / "groups",
        provenance_dir=p6_cfg.provenance_dir,
        reliability_dir=p7_cfg.reliability_dir,
        acquisition_dir=tmp_path / "data" / "processed" / "acquisition",
        reference_graph_dir=p6_cfg.reference_graph_dir,
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        default_budget=15.0,
        budgets_sweep=[10.0, 20.0],
        max_candidates_pool=500,
        verification_pass_rate=0.95,
        cost_weights={"delayed": 0.95, "unverified": 1.20, "missing": 2.50},
        utility_weights=UtilityWeights(),
        submodular_decay=0.35,
    )


def test_candidate_scoring_is_strictly_label_free_and_respects_budget(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase8_workspace(tmp_path)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    rel_df = pd.read_csv(cfg.reliability_dir / "node_reliability.csv")

    cands_clean = compute_candidate_features_and_utilities(
        ledger_df=ledger_df,
        reliability_df=rel_df,
        decision_threshold=0.50,
    )
    assert len(cands_clean) > 0

    # Strip / corrupt test labels completely: scores must be identical
    rel_no_labels = rel_df.drop(columns=["y_true", "true_label"])
    cands_no_labels = compute_candidate_features_and_utilities(
        ledger_df=ledger_df,
        reliability_df=rel_no_labels,
        decision_threshold=0.50,
    )
    assert np.allclose(
        cands_clean["utility_per_cost"].to_numpy(),
        cands_no_labels["utility_per_cost"].to_numpy(),
    )

    picked = select_candidates_under_budget(
        cands_clean,
        strategy="selective_reliability_aware",
        budget=8.0,
    )
    assert len(picked) > 0
    assert float(picked["retrieval_cost"].sum()) <= 8.0


def test_verification_gate_rejects_unverified_records_without_updating_graph(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase8_workspace(tmp_path)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    rel_df = pd.read_csv(cfg.reliability_dir / "node_reliability.csv")
    ref_data = torch.load(cfg.reference_graph_dir / "reference_graph.pt", weights_only=False)
    oracle = _build_reference_oracle(ref_data, ledger_df)
    bundle = _load_gnn_bundle(cfg, "gat")
    x_norm = (ref_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    cands = compute_candidate_features_and_utilities(
        ledger_df=ledger_df,
        reliability_df=rel_df,
        decision_threshold=bundle["threshold"],
    )
    base_metrics = _summarize_state_metrics(rel_df, threshold=bundle["threshold"])

    # Force 0% verification pass rate -> nothing should be admitted into G_obs
    ep_rejected = execute_acquisition_episode(
        base_ledger_df=ledger_df,
        base_rel_df=rel_df,
        base_metrics=base_metrics,
        candidates_df=cands,
        oracle=oracle,
        reference_data=ref_data,
        x_norm=x_norm,
        model=bundle["model"],
        threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        strategy="selective_reliability_aware",
        budget=8.0,
        pass_rate=0.0,
        num_perturbations=2,
    )
    assert ep_rejected["requests_executed"] > 0
    assert ep_rejected["verified_count"] == 0
    assert ep_rejected["rejected_count"] == ep_rejected["requests_executed"]
    assert int((ep_rejected["updated_ledger_df"]["state"] == "observed").sum()) == int(
        (ledger_df["state"] == "observed").sum()
    )

    # Also test verify_retrieved_evidence_record directly against missing oracle entry
    ok, _ = verify_retrieved_evidence_record(None)
    assert ok is False


def test_phase8_experiments_ablations_and_reset(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase8_workspace(tmp_path)
    report = run_phase8_acquisition_experiments(config=cfg, model_key="gat")

    assert len(report["strategy_comparison"]) == 8  # 4 strategies * 2 budgets
    assert len(report["ablation_results"]) == 7
    assert (cfg.acquisition_dir / "candidates.csv").exists()
    assert (cfg.reports_dir / "acquisition_evaluation_report.json").exists()
    assert (cfg.figures_dir / "acquisition_budget_comparison.png").exists()
    assert (cfg.figures_dir / "acquisition_ablation_comparison.png").exists()

    q = query_acquisition_candidates(config=cfg, limit=5)
    assert q["available"] is True
    assert q["total_matching"] > 0

    rst = reset_acquisition_workspace(config=cfg)
    assert rst["status"] == "reset"
