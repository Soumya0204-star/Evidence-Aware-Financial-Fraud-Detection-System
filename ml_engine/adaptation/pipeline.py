"""Phase 10 temporal drift monitoring, adaptation benchmark, and cold-start fraud pipeline."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import yaml

from ml_engine.adaptation.adaptation_strategies import (
    evaluate_adaptation_strategies,
    run_controlled_drift_experiment,
)
from ml_engine.adaptation.cold_start import (
    COLD_START_LIMITATION_NOTE,
    classify_cold_start_nodes,
    evaluate_cold_start_models,
)
from ml_engine.adaptation.drift_detectors import (
    DRIFT_SIGNAL_LIMITATIONS,
    compute_temporal_drift_timeline,
)
from ml_engine.adaptation.exceptions import AdaptationDataNotReadyError
from ml_engine.adaptation.visualizer import generate_drift_and_cold_start_figures
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE10_MANIFEST = "_phase10_manifest.json"

_DRIFT_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass(slots=True)
class Phase10Config:
    """Filesystem paths and parameters for Phase 10 drift and cold-start analysis."""

    graphs_splits_dir: Path
    baselines_dir: Path
    gnn_dir: Path
    provenance_dir: Path
    reliability_dir: Path
    drift_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    adwin_delta: float
    page_hinkley_delta: float
    page_hinkley_lambda: float
    periodic_retrain_interval: int
    sliding_window_steps: int
    cold_start_max_degree: int


def load_phase10_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase10Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    drift_cfg = raw_cfg.get("drift", {})
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")

    return Phase10Config(
        graphs_splits_dir=root / paths_cfg.get("graphs_dir", "data/processed/graphs") / "splits",
        baselines_dir=models_dir / "baselines",
        gnn_dir=models_dir / "gnn",
        provenance_dir=root / paths_cfg.get("provenance_dir", "data/processed/provenance"),
        reliability_dir=root / paths_cfg.get("reliability_dir", "data/processed/reliability"),
        drift_dir=root / paths_cfg.get("drift_dir", "data/processed/drift"),
        reports_dir=root / paths_cfg.get("reports_dir", "reports"),
        figures_dir=root / paths_cfg.get("figures_dir", "reports/figures"),
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        adwin_delta=float(drift_cfg.get("adwin_delta", 0.05)),
        page_hinkley_delta=float(drift_cfg.get("page_hinkley_delta", 0.01)),
        page_hinkley_lambda=float(drift_cfg.get("page_hinkley_lambda", 0.25)),
        periodic_retrain_interval=int(drift_cfg.get("periodic_retrain_interval", 4)),
        sliding_window_steps=int(drift_cfg.get("sliding_window_steps", 12)),
        cold_start_max_degree=int(drift_cfg.get("cold_start_max_degree", 1)),
    )


def _write_text_atomically(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def _save_csv_atomically(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, target)


def _is_inputs_ready(cfg: Phase10Config) -> bool:
    has_graph = (cfg.provenance_dir / "observed_graph.pt").exists() or (
        cfg.graphs_splits_dir / "full_graph.pt"
    ).exists()
    has_gnn = (cfg.gnn_dir / "gat.pt").exists() and (cfg.gnn_dir / "graphsage.pt").exists()
    return has_graph and has_gnn


def _is_phase10_ready(cfg: Phase10Config) -> bool:
    manifest = cfg.drift_dir / PHASE10_MANIFEST
    report = cfg.reports_dir / "drift_cold_start_report.json"
    cold_csv = cfg.drift_dir / "cold_start_assessments.csv"
    if not (manifest.exists() and report.exists() and cold_csv.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_drift_status(config: Phase10Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase10_config()
    inputs_ready = _is_inputs_ready(cfg)
    ready = _is_phase10_ready(cfg)
    manifest: dict[str, Any] = {}
    if ready:
        manifest = json.loads((cfg.drift_dir / PHASE10_MANIFEST).read_text(encoding="utf-8"))

    return {
        "inputs_ready": inputs_ready,
        "drift_ready": ready,
        "generated_at": manifest.get("completed_at"),
        "cold_start_total": manifest.get("cold_start_total"),
        "adwin_alerts_count": manifest.get("adwin_alerts_count"),
        "limitations": DRIFT_SIGNAL_LIMITATIONS,
        "cold_start_note": COLD_START_LIMITATION_NOTE,
        "artifacts": {
            "cold_start_csv": str(cfg.drift_dir / "cold_start_assessments.csv") if ready else None,
            "report_json": (
                str(cfg.reports_dir / "drift_cold_start_report.json") if ready else None
            ),
        },
    }


def _load_gnn_ckpt(cfg: Phase10Config, model_key: str) -> dict[str, Any]:
    ckpt_path = cfg.gnn_dir / f"{model_key}.pt"
    if not ckpt_path.exists():
        raise AdaptationDataNotReadyError(f"Missing GNN checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, weights_only=False)
    cls_ref = GATFraudNet if model_key == "gat" else GraphSAGEFraudNet
    model = cls_ref(**ckpt["model_init_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {
        "model": model,
        "model_init_kwargs": ckpt["model_init_kwargs"],
        "state_dict": ckpt["state_dict"],
        "threshold": float(ckpt["threshold"]),
        "feature_mean": ckpt["feature_mean"].float(),
        "feature_std": ckpt["feature_std"].float(),
        "bidirectional": bool(ckpt.get("bidirectional", True)),
    }


def _load_xgboost_probs(cfg: Phase10Config, data: Data) -> tuple[np.ndarray | None, float]:
    xgb_path = cfg.baselines_dir / "xgboost.joblib"
    if not xgb_path.exists():
        return None, 0.50
    try:
        payload = joblib.load(xgb_path)
        estimator = payload["estimator"]
        thr = float(payload.get("threshold", 0.50))
        x_np = data.x.numpy()
        probs = estimator.predict_proba(x_np)[:, 1].astype(np.float64)
        return probs, thr
    except Exception as exc:
        logger.warning("Could not score XGBoost baseline for cold-start comparison: %s", exc)
        return None, 0.50


def _render_phase10_markdown(report: dict[str, Any]) -> str:
    alerts = report["drift_analysis"]["alerts_summary"]
    cs = report["cold_start_analysis"]["summary"]
    lines = [
        "# Phase 10 — Temporal Drift Monitoring & Cold-Start Fraud Assessment Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **ADWIN Feature Alerts (Timesteps):** `{alerts['adwin_feature_timesteps']}`",
        f"- **Page-Hinkley Feature Alerts:** `{alerts['ph_feature_timesteps']}`",
        f"- **ADWIN Graph Structure Alerts:** `{alerts['adwin_structure_timesteps']}`",
        f"- **ADWIN Delayed Concept Alerts:** `{alerts['adwin_concept_timesteps']}`",
        "",
        "## Drift Signal Limitations (Covariate != Concept Drift)",
        "",
    ]
    for lim in report["drift_analysis"]["limitations"]:
        lines.append(f"- {lim}")

    lines.extend(
        [
            "",
            "## Controlled Drift Comparison (Clean vs Covariate vs Concept Shift)",
            "",
            "| Scenario | Feature PSI (L2) | PR-AUC | ROC-AUC | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for sc in report["controlled_drift_experiment"].get("scenarios", []):
        lines.append(
            f"| {sc['label']} | {sc['feature_psi_l2']} | {sc['pr_auc']} | {sc['roc_auc']} | {sc['f1']} |"
        )

    lines.extend(
        [
            "",
            "## Adaptation Strategy Comparison (Held-Out Test t43–t49)",
            "",
            "| Strategy | Adaptations | Overhead (s) | Test PR-AUC | Test F1 | Test Brier |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for st in report["adaptation_evaluation"]["post_drift_strategies"]:
        lines.append(
            f"| {st['label']} | {st['adaptation_frequency']} | {st['overhead_seconds']} | "
            f"{st['test_pr_auc']} | {st['test_f1']} | {st['test_brier']} |"
        )

    lines.extend(
        [
            "",
            "## Cold-Start Fraud Assessment (Without Fabricating History)",
            "",
            f"- **Limitation Note:** {cs['limitation_note']}",
            f"- **Cold-Start Nodes (Zero + Low History):** {cs['cold_start_total']:,} ({cs['cold_start_share_pct']}%)",
            "",
            "| History Tier | Test Labeled | Model | PR-AUC | ROC-AUC | F1 | Brier |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for tier, t_info in report["cold_start_analysis"]["tier_evaluation"].items():
        for m_key, m_val in t_info.get("models", {}).items():
            lines.append(
                f"| `{tier}` | {t_info['test_labeled_count']:,} | `{m_key}` | "
                f"{m_val['pr_auc']} | {m_val['roc_auc']} | {m_val['f1']} | {m_val['brier_score']} |"
            )

    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase10_drift_and_cold_start_pipeline(
    config: Phase10Config | None = None,
) -> dict[str, Any]:
    """Execute temporal drift monitoring, controlled adaptation, and cold-start evaluation."""
    t0 = time.perf_counter()
    cfg = config or load_phase10_config()
    if not _is_inputs_ready(cfg):
        raise AdaptationDataNotReadyError(
            "Observed graph (Phase 6/2) and GNN checkpoints (Phase 4) are required."
        )

    obs_path = cfg.provenance_dir / "observed_graph.pt"
    graph_path = obs_path if obs_path.exists() else cfg.graphs_splits_dir / "full_graph.pt"
    data: Data = torch.load(graph_path, weights_only=False)

    rel_path = cfg.reliability_dir / "node_reliability.csv"
    reliability_df = pd.read_csv(rel_path) if rel_path.exists() else None

    gat = _load_gnn_ckpt(cfg, "gat")
    sage = _load_gnn_ckpt(cfg, "graphsage")

    x_gat = (data.x.float() - gat["feature_mean"]) / gat["feature_std"]
    x_sage = (data.x.float() - sage["feature_mean"]) / sage["feature_std"]
    num_nodes = int(data.num_nodes)
    mp_edges = (
        to_undirected(data.edge_index, num_nodes=num_nodes)
        if gat["bidirectional"] and data.edge_index.shape[1] > 0
        else data.edge_index
    )

    with torch.no_grad():
        probs_gat = torch.sigmoid(gat["model"](x_gat, mp_edges)).cpu().numpy()
        probs_sage = torch.sigmoid(sage["model"](x_sage, mp_edges)).cpu().numpy()

    probs_xgb, xgb_thr = _load_xgboost_probs(cfg, data)

    # 1. Temporal Drift Monitoring (ADWIN, Page-Hinkley, PSI, KS, Graph Structure, Per-Step Performance)
    drift_analysis = compute_temporal_drift_timeline(
        data=data,
        probs=probs_gat,
        probs_xgb=probs_xgb,
        gat_threshold=gat["threshold"],
        xgb_threshold=xgb_thr,
        adwin_delta=cfg.adwin_delta,
        ph_delta=cfg.page_hinkley_delta,
        ph_lambda=cfg.page_hinkley_lambda,
    )

    # 2. Controlled Covariate vs Concept Drift Experiment
    controlled_exp = run_controlled_drift_experiment(
        data=data,
        x_norm=x_gat,
        mp_edges=mp_edges,
        model=gat["model"],
        threshold=gat["threshold"],
        seed=cfg.seed,
    )

    # 3. Retraining / Adaptation Strategy Comparison
    adaptation_eval = evaluate_adaptation_strategies(
        data=data,
        x_norm=x_gat,
        mp_edges=mp_edges,
        model_key="gat",
        model_init_kwargs=gat["model_init_kwargs"],
        base_state_dict=gat["state_dict"],
        threshold=gat["threshold"],
        timeline=drift_analysis["timeline"],
        periodic_interval=cfg.periodic_retrain_interval,
        sliding_window_steps=cfg.sliding_window_steps,
    )

    # 4. Cold-Start Assessment (Strictly Without History Fabrication)
    cold_df = classify_cold_start_nodes(
        observed_data=data,
        reliability_df=reliability_df,
        cold_start_max_degree=cfg.cold_start_max_degree,
    )
    cold_eval = evaluate_cold_start_models(
        cold_df=cold_df,
        probs_gat=probs_gat,
        probs_sage=probs_sage,
        probs_xgb=probs_xgb,
        gat_threshold=gat["threshold"],
        sage_threshold=sage["threshold"],
        xgb_threshold=xgb_thr,
    )

    scored_df: pd.DataFrame = cold_eval.pop("scored_df")
    _save_csv_atomically(scored_df, cfg.drift_dir / "cold_start_assessments.csv")

    figures = generate_drift_and_cold_start_figures(
        timeline=drift_analysis["timeline"],
        adaptation_strategies=adaptation_eval["post_drift_strategies"],
        cold_start_tier_eval=cold_eval["tier_evaluation"],
        figures_dir=cfg.figures_dir,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "graph_source": str(graph_path),
        "drift_analysis": drift_analysis,
        "controlled_drift_experiment": controlled_exp,
        "adaptation_evaluation": adaptation_eval,
        "cold_start_analysis": cold_eval,
        "figures": figures,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "drift_cold_start_report.json",
    )
    _write_text_atomically(
        _render_phase10_markdown(report),
        cfg.reports_dir / "drift_cold_start_report.md",
    )

    alerts = drift_analysis["alerts_summary"]
    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "cold_start_total": cold_eval["summary"]["cold_start_total"],
        "adwin_alerts_count": (
            len(alerts["adwin_feature_timesteps"])
            + len(alerts["adwin_structure_timesteps"])
            + len(alerts["adwin_concept_timesteps"])
        ),
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.drift_dir / PHASE10_MANIFEST)
    _DRIFT_CACHE.clear()
    logger.info("Phase 10 drift & cold-start pipeline completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_drift_report(config: Phase10Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase10_config()
    path = cfg.reports_dir / "drift_cold_start_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def query_cold_start_nodes(
    config: Phase10Config | None = None,
    history_tier: str | None = None,
    assessment_status: str | None = None,
    split: str | None = None,
    tx_id: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase10_config()
    csv_path = cfg.drift_dir / "cold_start_assessments.csv"
    if not csv_path.exists():
        return {"available": False, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    mtime_ns = csv_path.stat().st_mtime_ns
    key = (str(csv_path.resolve()), mtime_ns)
    if key not in _DRIFT_CACHE:
        df_loaded = pd.read_csv(csv_path)
        _DRIFT_CACHE.clear()
        _DRIFT_CACHE[key] = {"df": df_loaded}

    df: pd.DataFrame = _DRIFT_CACHE[key]["df"]
    mask = pd.Series(True, index=df.index)
    if history_tier:
        mask &= df["history_tier"] == history_tier
    if assessment_status:
        mask &= df["assessment_status"] == assessment_status
    if split:
        mask &= df["split"] == split
    if tx_id is not None:
        mask &= df["tx_id"] == int(tx_id)

    filtered = df.loc[mask].sort_values(
        ["prob_cold_start_hybrid", "evidence_availability_score"],
        ascending=[False, True],
    )
    total = int(len(filtered))
    sliced = filtered.iloc[offset : offset + limit]
    items = [
        {
            "tx_id": int(r["tx_id"]),
            "timestep": int(r["timestep"]),
            "split": str(r["split"]),
            "observed_degree": int(r["observed_degree"]),
            "history_tier": str(r["history_tier"]),
            "is_cold_start": bool(r["is_cold_start"]),
            "evidence_availability_score": float(r["evidence_availability_score"]),
            "evidence_reliability_score": float(r["evidence_reliability_score"]),
            "prob_gat": float(r["prob_gat"]),
            "prob_xgboost": float(r["prob_xgboost"]),
            "prob_cold_start_hybrid": float(r["prob_cold_start_hybrid"]),
            "assessment_status": str(r["assessment_status"]),
            "uncertain_due_to_history": float(r["evidence_availability_score"]) < 0.55
            or bool(r["is_cold_start"]),
            "uncertainty_reason": (
                f"Uncertain — sparse history ({int(r['observed_degree'])} verified link(s), "
                f"availability={float(r['evidence_availability_score']):.0%}); do not equate with low fraud risk."
                if (float(r["evidence_availability_score"]) < 0.55 or bool(r["is_cold_start"]))
                else f"Sufficient observed neighborhood history ({int(r['observed_degree'])} links)."
            ),
        }
        for r in sliced.to_dict(orient="records")
    ]
    return {"available": True, "total_matching": total, "limit": limit, "offset": offset, "items": items}
