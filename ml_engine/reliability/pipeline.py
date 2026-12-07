"""Phase 7 evidence reliability assessment pipeline, controlled experiments, and queries."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
import yaml

from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.provenance.ledger import (
    ObservedGraphView,
    assert_no_hidden_edge_leakage,
    build_observed_view_from_ledger,
)
from ml_engine.provenance.simulator import simulate_provenance_ledger
from ml_engine.reliability.assessor import (
    RELIABILITY_MATHEMATICAL_DEFINITIONS,
    assess_node_reliability,
    compute_node_evidence_coverage,
    evaluate_perturbation_stability,
    measure_explanation_stability,
)
from ml_engine.reliability.calibration import compute_calibration_metrics
from ml_engine.reliability.exceptions import ReliabilityDataNotReadyError
from ml_engine.reliability.visualizer import generate_reliability_figures

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE7_MANIFEST = "_phase7_manifest.json"

_RELIABILITY_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass(slots=True)
class Phase7Config:
    """Filesystem paths and hyperparameters for Phase 7 evidence reliability."""

    graphs_splits_dir: Path
    gnn_dir: Path
    provenance_dir: Path
    reliability_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    num_perturbations: int
    perturbation_drop_rate: float
    coverage_weight: float
    stability_weight: float
    structural_weight: float
    explanation_sample_size: int
    calibration_bins: int
    missing_rate_sweep: list[float]


def load_phase7_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase7Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    rel_cfg = raw_cfg.get("reliability", {})

    graphs_dir = root / paths_cfg.get("graphs_dir", "data/processed/graphs")
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")
    provenance_dir = root / paths_cfg.get("provenance_dir", "data/processed/provenance")
    reliability_dir = root / paths_cfg.get("reliability_dir", "data/processed/reliability")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    raw_sweep = rel_cfg.get("missing_rate_sweep", [0.05, 0.10, 0.20, 0.40])

    return Phase7Config(
        graphs_splits_dir=graphs_dir / "splits",
        gnn_dir=models_dir / "gnn",
        provenance_dir=provenance_dir,
        reliability_dir=reliability_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        num_perturbations=int(rel_cfg.get("num_perturbations", 8)),
        perturbation_drop_rate=float(rel_cfg.get("perturbation_drop_rate", 0.20)),
        coverage_weight=float(rel_cfg.get("coverage_weight", 0.45)),
        stability_weight=float(rel_cfg.get("stability_weight", 0.40)),
        structural_weight=float(rel_cfg.get("structural_weight", 0.15)),
        explanation_sample_size=int(rel_cfg.get("explanation_sample_size", 80)),
        calibration_bins=int(rel_cfg.get("calibration_bins", 10)),
        missing_rate_sweep=[float(r) for r in raw_sweep],
    )


def _write_text_atomically(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def _is_inputs_ready(cfg: Phase7Config) -> bool:
    has_gnn = (cfg.gnn_dir / "gat.pt").exists() or (cfg.gnn_dir / "graphsage.pt").exists()
    has_prov = (cfg.provenance_dir / "observed_graph.pt").exists() and (
        cfg.provenance_dir / "provenance_ledger.csv"
    ).exists()
    return has_gnn and has_prov


def _is_phase7_ready(cfg: Phase7Config) -> bool:
    manifest = cfg.reliability_dir / PHASE7_MANIFEST
    report = cfg.reports_dir / "reliability_assessment_report.json"
    nodes_csv = cfg.reliability_dir / "node_reliability.csv"
    if not (manifest.exists() and report.exists() and nodes_csv.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_reliability_status(config: Phase7Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase7_config()
    inputs_ready = _is_inputs_ready(cfg)
    ready = _is_phase7_ready(cfg)
    manifest: dict[str, Any] = {}
    if ready:
        manifest = json.loads((cfg.reliability_dir / PHASE7_MANIFEST).read_text(encoding="utf-8"))

    return {
        "inputs_ready": inputs_ready,
        "reliability_ready": ready,
        "generated_at": manifest.get("completed_at"),
        "model_key": manifest.get("model_key"),
        "num_perturbations": manifest.get("num_perturbations"),
        "artifacts": {
            "node_reliability_csv": (
                str(cfg.reliability_dir / "node_reliability.csv") if ready else None
            ),
            "report_json": (
                str(cfg.reports_dir / "reliability_assessment_report.json") if ready else None
            ),
        },
    }


def _load_gnn_model(cfg: Phase7Config, model_key: str) -> dict[str, Any]:
    candidates = [model_key] if model_key in ("gat", "graphsage") else ["gat", "graphsage"]
    if "gat" not in candidates:
        candidates.append("gat")
    if "graphsage" not in candidates:
        candidates.append("graphsage")

    for mk in candidates:
        ckpt_path = cfg.gnn_dir / f"{mk}.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, weights_only=False)
            cls_ref = GATFraudNet if mk == "gat" else GraphSAGEFraudNet
            model = cls_ref(**ckpt["model_init_kwargs"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            return {
                "model_key": mk,
                "display_name": str(ckpt.get("display_name", mk.upper())),
                "model": model,
                "threshold": float(ckpt["threshold"]),
                "feature_mean": ckpt["feature_mean"].float(),
                "feature_std": ckpt["feature_std"].float(),
                "bidirectional": bool(ckpt.get("bidirectional", True)),
            }

    raise ReliabilityDataNotReadyError(
        "No trained Phase 4 GNN checkpoints (gat.pt / graphsage.pt) were found."
    )


def _validate_against_known_labels(
    rel_df: pd.DataFrame,
    threshold: float,
    cal_bins: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate label-based calibration and error rates across reliability tiers on test split."""
    labeled_test = rel_df[(rel_df["split"] == "test") & (rel_df["y_true"] >= 0)].copy()
    y_test = labeled_test["y_true"].to_numpy(dtype=np.int64)
    p_test = labeled_test["fraud_probability"].to_numpy(dtype=np.float64)
    r_test = labeled_test["evidence_reliability_score"].to_numpy(dtype=np.float64)

    calibration: dict[str, Any] = {
        "overall": compute_calibration_metrics(y_test, p_test, num_bins=cal_bins),
    }

    tier_validation: dict[str, Any] = {}
    for label, mask in (
        ("high_reliability", r_test >= 0.75),
        ("medium_reliability", (r_test >= 0.50) & (r_test < 0.75)),
        ("low_reliability", r_test < 0.50),
    ):
        sub_y = y_test[mask]
        sub_p = p_test[mask]
        cal_sub = compute_calibration_metrics(sub_y, sub_p, num_bins=cal_bins)
        calibration[label] = cal_sub

        if sub_y.size > 0:
            cls_m = compute_classification_metrics(sub_y, sub_p, threshold=threshold)
            pred_cls = (sub_p >= threshold).astype(np.int64)
            err_rate = float(np.mean(pred_cls != sub_y))
            tier_validation[label] = {
                "count": int(sub_y.size),
                "illicit_count": int(np.sum(sub_y == 1)),
                "pr_auc": cls_m["pr_auc"],
                "f1": cls_m["f1"],
                "error_rate": round(err_rate, 5),
                "brier_score": cal_sub["brier_score"],
                "ece": cal_sub["ece"],
                "mean_reliability": round(float(np.mean(r_test[mask])), 4),
            }
        else:
            tier_validation[label] = {
                "count": 0,
                "illicit_count": 0,
                "pr_auc": None,
                "f1": None,
                "error_rate": None,
                "brier_score": None,
                "ece": None,
                "mean_reliability": None,
            }

    return calibration, tier_validation


def _run_controlled_missingness_sweep(
    cfg: Phase7Config,
    observed_base: Data,
    bundle: dict[str, Any],
    x_norm: torch.Tensor,
) -> list[dict[str, Any]]:
    """Simulate 5%/10%/20%/40% controlled missingness over the current graph and compare reliability & calibration.

    Operates strictly on `ObservedGraphView` instances built from each simulated ledger.
    """
    sweep_rows: list[dict[str, Any]] = []
    # Use full_graph.pt ONLY if available to build fresh controlled rates, else subsample observed_base
    full_path = cfg.graphs_splits_dir / "full_graph.pt"
    source_data: Data = (
        torch.load(full_path, weights_only=False) if full_path.exists() else observed_base
    )
    if full_path.exists():
        x_sweep = (source_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]
    else:
        x_sweep = x_norm

    for idx, rate in enumerate(sorted(set(float(r) for r in cfg.missing_rate_sweep))):
        ledger_r = simulate_provenance_ledger(
            reference_data=source_data,
            mechanism="random",
            missing_rate=rate,
            seed=cfg.seed + 500 + idx,
        )
        view_r = build_observed_view_from_ledger(source_data, ledger_r)
        assert_no_hidden_edge_leakage(view_r.observed_data, ledger_r)

        cov_r = compute_node_evidence_coverage(view_r)
        stab_r = evaluate_perturbation_stability(
            observed_view=view_r,
            x_norm=x_sweep,
            model=bundle["model"],
            threshold=bundle["threshold"],
            bidirectional=bundle["bidirectional"],
            num_perturbations=min(4, cfg.num_perturbations),
            drop_rate=cfg.perturbation_drop_rate,
            seed=cfg.seed + 600 + idx,
        )
        rel_df_r = assess_node_reliability(
            observed_view=view_r,
            stability_metrics=stab_r,
            coverage_metrics=cov_r,
            threshold=bundle["threshold"],
            w_coverage=cfg.coverage_weight,
            w_stability=cfg.stability_weight,
            w_structural=cfg.structural_weight,
        )
        labeled_test = rel_df_r[(rel_df_r["split"] == "test") & (rel_df_r["y_true"] >= 0)]
        cal_r = compute_calibration_metrics(
            labeled_test["y_true"].to_numpy(dtype=np.int64),
            labeled_test["fraud_probability"].to_numpy(dtype=np.float64),
            num_bins=cfg.calibration_bins,
        )
        low_pct = float(np.mean(rel_df_r["reliability_tier"] == "low") * 100.0)
        dep_pct = float(np.mean(rel_df_r["dependent_on_incomplete_edges"]) * 100.0)
        sweep_rows.append(
            {
                "missing_rate": round(rate, 4),
                "missing_pct": int(round(rate * 100)),
                "observed_edges": view_r.observed_edge_count,
                "mean_reliability": round(float(rel_df_r["evidence_reliability_score"].mean()), 4),
                "mean_coverage": round(float(rel_df_r["coverage_score"].mean()), 4),
                "mean_stability": round(float(rel_df_r["stability_score"].mean()), 4),
                "low_reliability_share_pct": round(low_pct, 2),
                "incomplete_dependent_share_pct": round(dep_pct, 2),
                "brier_score": cal_r["brier_score"],
                "ece": cal_r["ece"],
            }
        )
    return sweep_rows


def _render_reliability_markdown(report: dict[str, Any]) -> str:
    defs = report["mathematical_definitions"]
    s = report["summary"]
    cal = report["calibration"]["overall"]
    exp = report["explanation_stability"]

    lines = [
        "# Phase 7 — Evidence Reliability Assessment Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Model Assessed:** `{report['display_name']}` (`{report['model_key']}`, decision threshold `{report['model_threshold']}`)",
        f"- **Perturbations:** `{report['num_perturbations']}` alternative graph observations (`drop_rate={report['perturbation_drop_rate']}`)",
        "",
        "## Mathematical Definitions & Assumptions",
        "",
    ]
    for name, formula in defs.items():
        lines.append(f"- **`{name}`:** {formula}")

    lines.extend(
        [
            "",
            "## Summary Across All Transactions",
            "",
            f"- **Transactions Assessed:** {s['total_transactions']:,}",
            f"- **Mean Fraud Probability (p):** `{s['mean_fraud_probability']}`",
            f"- **Mean Evidence Reliability (R):** `{s['mean_reliability']}` (Coverage `{s['mean_coverage']}`, Stability `{s['mean_stability']}`)",
            f"- **High Risk / High Reliability Alerts:** {s['quadrant_counts'].get('high_risk_high_reliability', 0):,}",
            f"- **High Risk / Low Reliability Alerts (Verify First):** {s['quadrant_counts'].get('high_risk_low_reliability', 0):,}",
            f"- **Dependent on Missing/Delayed/Unverified Edges:** {s['dependent_on_incomplete_edges_count']:,}",
            "",
            "## Model Calibration & Label Validation (Test Split)",
            "",
            f"- **Overall Test Calibration:** Brier=`{cal['brier_score']}`, ECE=`{cal['ece']}`, MCE=`{cal['mce']}` (N={cal['sample_count']:,})",
            f"- **Explanation Top-3 Jaccard Stability:** `{exp['mean_top3_jaccard']}` (N={exp['sampled_nodes']})",
            "",
            "| Reliability Tier | Test Count | PR-AUC | F1 | Error Rate | Brier | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tier in ("high_reliability", "medium_reliability", "low_reliability"):
        row = report["tier_label_validation"].get(tier, {})
        lines.append(
            f"| `{tier}` | {row.get('count', 0):,} | {row.get('pr_auc')} | {row.get('f1')} | "
            f"{row.get('error_rate')} | {row.get('brier_score')} | {row.get('ece')} |"
        )

    lines.extend(
        [
            "",
            "## Controlled Missingness Rate Comparison",
            "",
            "| Missing (%) | Mean Reliability | Mean Coverage | Mean Stability | Low-Rel Share (%) | Brier | ECE |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in report.get("missingness_comparison", []):
        lines.append(
            f"| {m['missing_pct']}% | {m['mean_reliability']} | {m['mean_coverage']} | "
            f"{m['mean_stability']} | {m['low_reliability_share_pct']}% | {m['brier_score']} | {m['ece']} |"
        )

    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase7_reliability_pipeline(
    config: Phase7Config | None = None,
    model_key: str = "gat",
) -> dict[str, Any]:
    """Execute Phase 7 evidence reliability, calibration, and explanation stability pipeline.

    Note: NEVER loads `reference_graph.pt` for active scoring; operates strictly on the
    Phase 6 `ObservedGraphView` (`observed_graph.pt` + public `provenance_ledger.csv`).
    """
    t0 = time.perf_counter()
    cfg = config or load_phase7_config()

    obs_path = cfg.provenance_dir / "observed_graph.pt"
    ledger_path = cfg.provenance_dir / "provenance_ledger.csv"
    if not (obs_path.exists() and ledger_path.exists()):
        raise ReliabilityDataNotReadyError(
            "Phase 6 observed_graph.pt and provenance_ledger.csv are required before running Phase 7."
        )

    bundle = _load_gnn_model(cfg, model_key)
    observed_data: Data = torch.load(obs_path, weights_only=False)
    ledger_df = pd.read_csv(ledger_path)
    assert_no_hidden_edge_leakage(observed_data, ledger_df)

    observed_edge_ids = set(
        ledger_df.loc[ledger_df["state"] == "observed", "edge_id"].astype(str).tolist()
    ) if "state" in ledger_df.columns else set()
    observed_view = ObservedGraphView(
        observed_data=observed_data,
        observed_edge_ids=observed_edge_ids,
        public_ledger_df=ledger_df,
    )

    x_norm = (observed_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    # 1. Coverage + Perturbation Stability -> Decoupled Reliability Assessment
    cov_metrics = compute_node_evidence_coverage(observed_view)
    stab_metrics = evaluate_perturbation_stability(
        observed_view=observed_view,
        x_norm=x_norm,
        model=bundle["model"],
        threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        num_perturbations=cfg.num_perturbations,
        drop_rate=cfg.perturbation_drop_rate,
        seed=cfg.seed,
    )
    rel_df = assess_node_reliability(
        observed_view=observed_view,
        stability_metrics=stab_metrics,
        coverage_metrics=cov_metrics,
        threshold=bundle["threshold"],
        w_coverage=cfg.coverage_weight,
        w_stability=cfg.stability_weight,
        w_structural=cfg.structural_weight,
    )

    # 2. Calibration & Label Validation
    calibration, tier_validation = _validate_against_known_labels(
        rel_df=rel_df,
        threshold=bundle["threshold"],
        cal_bins=cfg.calibration_bins,
    )

    # 3. Explanation Stability Across Alternative Observations
    explanation_stability = measure_explanation_stability(
        observed_view=observed_view,
        reliability_df=rel_df,
        x_norm=x_norm,
        model=bundle["model"],
        model_key=bundle["model_key"],
        bidirectional=bundle["bidirectional"],
        sample_size=cfg.explanation_sample_size,
        drop_rate=cfg.perturbation_drop_rate,
        seed=cfg.seed,
    )

    # 4. Controlled Missingness Comparison (5%, 10%, 20%, 40%)
    missingness_comparison = _run_controlled_missingness_sweep(
        cfg=cfg,
        observed_base=observed_data,
        bundle=bundle,
        x_norm=x_norm,
    )

    # 5. Persist Node Reliability Table Atomically
    cfg.reliability_dir.mkdir(parents=True, exist_ok=True)
    nodes_csv_path = cfg.reliability_dir / "node_reliability.csv"
    tmp_csv = nodes_csv_path.with_name(f"{nodes_csv_path.name}.tmp")
    rel_df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, nodes_csv_path)

    tier_counts = rel_df["reliability_tier"].value_counts().to_dict()
    quad_counts = rel_df["risk_reliability_quadrant"].value_counts().to_dict()

    # Sample up to 2,500 points (including all high-risk nodes first) for UI scatter & static plot
    high_risk_df = rel_df[rel_df["predicted_illicit"]].head(1200)
    other_df = rel_df[~rel_df["predicted_illicit"]].sample(
        n=min(1300, int((~rel_df["predicted_illicit"]).sum())),
        random_state=cfg.seed,
    )
    scatter_sample = pd.concat([high_risk_df, other_df], ignore_index=True)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_key": bundle["model_key"],
        "display_name": bundle["display_name"],
        "model_threshold": round(bundle["threshold"], 4),
        "num_perturbations": cfg.num_perturbations,
        "perturbation_drop_rate": cfg.perturbation_drop_rate,
        "weights": {
            "coverage": cfg.coverage_weight,
            "stability": cfg.stability_weight,
            "structural_support": cfg.structural_weight,
        },
        "assumptions": [
            "Alternative observations perturb G_obs only; hidden reference edges remain inaccessible.",
            "Reliability score R measures evidential support and stability, never raw fraud probability p.",
            "Observability metadata reflects Phase 6 simulated provenance states.",
        ],
        "mathematical_definitions": RELIABILITY_MATHEMATICAL_DEFINITIONS,
        "summary": {
            "total_transactions": int(len(rel_df)),
            "mean_fraud_probability": round(float(rel_df["fraud_probability"].mean()), 4),
            "mean_reliability": round(float(rel_df["evidence_reliability_score"].mean()), 4),
            "mean_coverage": round(float(rel_df["coverage_score"].mean()), 4),
            "mean_stability": round(float(rel_df["stability_score"].mean()), 4),
            "tier_counts": {k: int(v) for k, v in tier_counts.items()},
            "quadrant_counts": {k: int(v) for k, v in quad_counts.items()},
            "dependent_on_incomplete_edges_count": int(
                rel_df["dependent_on_incomplete_edges"].sum()
            ),
        },
        "calibration": calibration,
        "tier_label_validation": tier_validation,
        "explanation_stability": explanation_stability,
        "missingness_comparison": missingness_comparison,
        "scatter_sample": [
            {
                "tx_id": int(r["tx_id"]),
                "fraud_probability": float(r["fraud_probability"]),
                "evidence_reliability_score": float(r["evidence_reliability_score"]),
                "coverage_score": float(r["coverage_score"]),
                "stability_score": float(r["stability_score"]),
                "quadrant": str(r["risk_reliability_quadrant"]),
                "true_label": str(r["true_label"]),
            }
            for r in scatter_sample.head(600).to_dict(orient="records")
        ],
        "total_pipeline_seconds": 0.0,
    }

    figures = generate_reliability_figures(report, scatter_sample, cfg.figures_dir)
    report["figures"] = figures
    report["total_pipeline_seconds"] = round(time.perf_counter() - t0, 2)

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "reliability_assessment_report.json",
    )
    _write_text_atomically(
        _render_reliability_markdown(report),
        cfg.reports_dir / "reliability_assessment_report.md",
    )
    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "model_key": bundle["model_key"],
        "num_perturbations": cfg.num_perturbations,
        "total_transactions": int(len(rel_df)),
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.reliability_dir / PHASE7_MANIFEST)
    _RELIABILITY_CACHE.clear()
    logger.info("Phase 7 reliability assessment completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_reliability_report(config: Phase7Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase7_config()
    path = cfg.reports_dir / "reliability_assessment_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_node_reliability_cached(cfg: Phase7Config) -> dict[str, Any] | None:
    csv_path = cfg.reliability_dir / "node_reliability.csv"
    if not csv_path.exists():
        return None
    mtime_ns = csv_path.stat().st_mtime_ns
    key = (str(csv_path.resolve()), mtime_ns)
    if key in _RELIABILITY_CACHE:
        return _RELIABILITY_CACHE[key]

    df = pd.read_csv(csv_path)
    by_tx = df.set_index("tx_id", drop=False)
    ledger_path = cfg.provenance_dir / "provenance_ledger.csv"
    ledger_df = pd.read_csv(ledger_path) if ledger_path.exists() else None
    entry = {"df": df, "by_tx": by_tx, "ledger_df": ledger_df}
    _RELIABILITY_CACHE.clear()
    _RELIABILITY_CACHE[key] = entry
    return entry


def _serialize_node_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "tx_id": int(r["tx_id"]),
        "timestep": int(r["timestep"]),
        "split": str(r["split"]),
        "true_label": str(r["true_label"]),
        "fraud_probability": float(r["fraud_probability"]),
        "predicted_illicit": bool(r["predicted_illicit"]),
        "evidence_reliability_score": float(r["evidence_reliability_score"]),
        "reliability_tier": str(r["reliability_tier"]),
        "risk_reliability_quadrant": str(r["risk_reliability_quadrant"]),
        "coverage_score": float(r["coverage_score"]),
        "coverage_1hop": float(r["coverage_1hop"]),
        "coverage_2hop": float(r["coverage_2hop"]),
        "stability_score": float(r["stability_score"]),
        "structural_support": float(r["structural_support"]),
        "prob_std": float(r["prob_std"]),
        "prob_range": float(r["prob_range"]),
        "perturbation_flip_rate": float(r["perturbation_flip_rate"]),
        "observed_incident_edges": int(r["observed_incident_edges"]),
        "missing_incident_edges": int(r["missing_incident_edges"]),
        "delayed_incident_edges": int(r["delayed_incident_edges"]),
        "unverified_incident_edges": int(r["unverified_incident_edges"]),
        "dependent_on_incomplete_edges": bool(r["dependent_on_incomplete_edges"]),
        "reliability_reason": str(r["reliability_reason"]),
    }


def query_node_reliability(
    config: Phase7Config | None = None,
    tier: str | None = None,
    quadrant: str | None = None,
    split: str | None = None,
    dependent_only: bool = False,
    tx_id: int | None = None,
    sort_by: str = "high_risk_low_reliability",
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase7_config()
    cached = _load_node_reliability_cached(cfg)
    if cached is None:
        return {"available": False, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    df: pd.DataFrame = cached["df"]
    mask = pd.Series(True, index=df.index)
    if tier:
        mask &= df["reliability_tier"] == tier
    if quadrant:
        mask &= df["risk_reliability_quadrant"] == quadrant
    if split:
        mask &= df["split"] == split
    if dependent_only:
        mask &= df["dependent_on_incomplete_edges"].astype(bool)
    if tx_id is not None:
        mask &= df["tx_id"] == int(tx_id)

    filtered = df.loc[mask].copy()
    if sort_by == "lowest_reliability":
        filtered = filtered.sort_values(
            ["evidence_reliability_score", "fraud_probability"], ascending=[True, False]
        )
    elif sort_by == "highest_risk":
        filtered = filtered.sort_values(
            ["fraud_probability", "evidence_reliability_score"], ascending=[False, True]
        )
    else:
        # Prioritize uncertain high-risk predictions (high p * (1 - R))
        filtered["_prio"] = filtered["fraud_probability"] * (
            1.05 - filtered["evidence_reliability_score"]
        )
        filtered = filtered.sort_values("_prio", ascending=False)

    total = int(len(filtered))
    sliced = filtered.iloc[offset : offset + limit]
    items = [_serialize_node_row(r) for r in sliced.to_dict(orient="records")]
    return {"available": True, "total_matching": total, "limit": limit, "offset": offset, "items": items}


def get_transaction_reliability_detail(
    config: Phase7Config | None = None,
    tx_id: int = 0,
    max_region_edges: int = 60,
) -> dict[str, Any]:
    """Return full decomposed reliability metrics plus the transaction's supporting graph region."""
    cfg = config or load_phase7_config()
    cached = _load_node_reliability_cached(cfg)
    if cached is None:
        raise ReliabilityDataNotReadyError("Phase 7 reliability assessment has not been run yet.")

    by_tx: pd.DataFrame = cached["by_tx"]
    if tx_id not in by_tx.index:
        raise KeyError(f"Transaction ID {tx_id} not found in reliability assessment.")

    row = by_tx.loc[tx_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    node_info = _serialize_node_row(row.to_dict())

    # Extract 1-hop / 2-hop supporting region strictly from cached public provenance ledger
    region_nodes: list[dict[str, Any]] = []
    region_edges: list[dict[str, Any]] = []

    ledger_df: pd.DataFrame | None = cached.get("ledger_df")
    if ledger_df is not None:
        state_col = "provenance_state" if "provenance_state" in ledger_df.columns else "state"

        # 1-hop neighbors across observed edges first
        obs_inc = ledger_df[
            (ledger_df[state_col] == "observed")
            & ((ledger_df["src_tx_id"] == tx_id) | (ledger_df["dst_tx_id"] == tx_id))
        ]
        nbr_1hop = set(obs_inc["src_tx_id"].astype(int).tolist()) | set(
            obs_inc["dst_tx_id"].astype(int).tolist()
        )
        nbr_1hop.add(tx_id)

        # Include all public ledger rows touching the center node or its observed 1-hop neighbors
        region_df = ledger_df[
            (ledger_df["src_tx_id"] == tx_id)
            | (ledger_df["dst_tx_id"] == tx_id)
            | (ledger_df["src_tx_id"].isin(nbr_1hop) & ledger_df["dst_tx_id"].isin(nbr_1hop))
        ].head(max_region_edges)

        region_tx_ids = (
            {tx_id}
            | set(region_df["src_tx_id"].astype(int).tolist())
            | set(region_df["dst_tx_id"].astype(int).tolist())
        )
        for r_tx in sorted(region_tx_ids):
            if r_tx in by_tx.index:
                r_row = by_tx.loc[r_tx]
                if isinstance(r_row, pd.DataFrame):
                    r_row = r_row.iloc[0]
                region_nodes.append(
                    {
                        "tx_id": int(r_tx),
                        "timestep": int(r_row["timestep"]),
                        "true_label": str(r_row["true_label"]),
                        "fraud_probability": float(r_row["fraud_probability"]),
                        "evidence_reliability_score": float(r_row["evidence_reliability_score"]),
                        "reliability_tier": str(r_row["reliability_tier"]),
                        "is_center": int(r_tx) == int(tx_id),
                    }
                )

        for e_row in region_df.to_dict(orient="records"):
            region_edges.append(
                {
                    "edge_id": str(e_row["edge_id"]),
                    "src_tx_id": int(e_row["src_tx_id"]),
                    "dst_tx_id": int(e_row["dst_tx_id"]),
                    "provenance_state": str(e_row[state_col]),
                    "verification_state": str(e_row["verification_state"]),
                    "reason": str(e_row["reason"]),
                    "is_simulated": bool(e_row["is_simulated"]),
                }
            )

    return {
        **node_info,
        "supporting_region": {
            "center_tx_id": int(tx_id),
            "nodes": region_nodes,
            "edges": region_edges,
        },
    }
