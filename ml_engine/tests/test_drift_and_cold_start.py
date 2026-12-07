"""Unit tests for Phase 10 temporal drift detectors, adaptation, and cold-start assessment."""

from pathlib import Path

import numpy as np

from ml_engine.adaptation import (
    ADWINDetector,
    PageHinkleyDetector,
    Phase10Config,
    classify_cold_start_nodes,
    compute_psi,
    query_cold_start_nodes,
    run_phase10_drift_and_cold_start_pipeline,
)
from ml_engine.provenance import run_phase6_provenance_pipeline
from ml_engine.tests.test_provenance import seed_synthetic_phase6_workspace


def seed_synthetic_phase10_workspace(tmp_path: Path) -> Phase10Config:
    p6_cfg = seed_synthetic_phase6_workspace(tmp_path)
    run_phase6_provenance_pipeline(
        config=p6_cfg,
        mechanism="random",
        missing_rate=0.30,
        run_benchmark=False,
    )
    return Phase10Config(
        graphs_splits_dir=p6_cfg.graphs_splits_dir,
        baselines_dir=tmp_path / "data" / "processed" / "models" / "baselines",
        gnn_dir=p6_cfg.gnn_dir,
        provenance_dir=p6_cfg.provenance_dir,
        reliability_dir=tmp_path / "data" / "processed" / "reliability",
        drift_dir=tmp_path / "data" / "processed" / "drift",
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        adwin_delta=0.05,
        page_hinkley_delta=0.01,
        page_hinkley_lambda=0.25,
        periodic_retrain_interval=3,
        sliding_window_steps=8,
        cold_start_max_degree=1,
    )


def test_adwin_and_page_hinkley_detect_synthetic_shift() -> None:
    adwin = ADWINDetector(delta=0.05, min_window=8)
    ph = PageHinkleyDetector(delta=0.01, threshold=0.25, min_instances=6)

    rng = np.random.default_rng(42)
    stable = rng.normal(0.10, 0.01, size=15).tolist()
    shifted = rng.normal(0.85, 0.01, size=15).tolist()

    adwin_triggers = [i for i, v in enumerate(stable + shifted) if adwin.update(v)]
    ph_triggers = [i for i, v in enumerate(stable + shifted) if ph.update(v)]

    assert any(idx >= 15 for idx in adwin_triggers)
    assert any(idx >= 15 for idx in ph_triggers)

    psi_same = compute_psi(np.array(stable), np.array(stable))
    psi_diff = compute_psi(np.array(stable), np.array(shifted))
    assert psi_diff > psi_same


def test_phase10_pipeline_cold_start_and_adaptation_strategies(tmp_path: Path) -> None:
    cfg = seed_synthetic_phase10_workspace(tmp_path)
    report = run_phase10_drift_and_cold_start_pipeline(config=cfg)

    assert len(report["drift_analysis"]["timeline"]) > 0
    assert len(report["drift_analysis"]["limitations"]) >= 3
    assert len(report["controlled_drift_experiment"]["scenarios"]) == 3
    assert len(report["adaptation_evaluation"]["post_drift_strategies"]) == 4

    # Cold-start separation: zero/low history isolated without fabricating history
    cs_summary = report["cold_start_analysis"]["summary"]
    assert cs_summary["total_nodes"] == 80
    assert "zero_history" in report["cold_start_analysis"]["tier_evaluation"]
    assert "low_history" in report["cold_start_analysis"]["tier_evaluation"]

    assert (cfg.drift_dir / "cold_start_assessments.csv").exists()
    assert (cfg.reports_dir / "drift_cold_start_report.json").exists()
    assert (cfg.figures_dir / "drift_temporal_timeline.png").exists()
    assert (cfg.figures_dir / "drift_adaptation_comparison.png").exists()
    assert (cfg.figures_dir / "cold_start_tier_comparison.png").exists()

    q = query_cold_start_nodes(config=cfg, limit=10)
    assert q["available"] is True
    assert q["total_matching"] == 80
    for item in q["items"]:
        if item["observed_degree"] <= 1:
            assert item["evidence_availability_score"] < 0.55
            assert item["assessment_status"] in ("inconclusive_low_evidence", "high_risk_low_evidence")
