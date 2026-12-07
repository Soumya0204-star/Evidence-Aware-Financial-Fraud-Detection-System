"""Phase 8 provenance-aware selective evidence acquisition pipeline, interactive execution, and persistence."""

from dataclasses import asdict, dataclass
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

from ml_engine.acquisition.exceptions import AcquisitionDataNotReadyError
from ml_engine.acquisition.experiments import (
    _summarize_state_metrics,
    execute_acquisition_episode,
    run_strategy_and_ablation_suite,
)
from ml_engine.acquisition.strategy import (
    AcquisitionStrategyName,
    FormulationName,
    UtilityWeights,
    compute_candidate_features_and_utilities,
)
from ml_engine.acquisition.visualizer import generate_acquisition_figures
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.provenance.ledger import ReferenceGraphOracle, assert_no_hidden_edge_leakage

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE8_MANIFEST = "_phase8_manifest.json"


@dataclass(slots=True)
class Phase8Config:
    """Filesystem paths and hyperparameters for Phase 8 selective evidence acquisition."""

    gnn_dir: Path
    groups_dir: Path
    provenance_dir: Path
    reliability_dir: Path
    acquisition_dir: Path
    reference_graph_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    default_budget: float
    budgets_sweep: list[float]
    max_candidates_pool: int
    verification_pass_rate: float
    cost_weights: dict[str, float]
    utility_weights: UtilityWeights
    submodular_decay: float


def load_phase8_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase8Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    acq_cfg = raw_cfg.get("acquisition", {})
    uw = acq_cfg.get("utility_weights", {})
    cw = acq_cfg.get("cost_weights", {})

    return Phase8Config(
        gnn_dir=root / paths_cfg.get("models_dir", "data/processed/models") / "gnn",
        groups_dir=root / paths_cfg.get("groups_dir", "data/processed/groups"),
        provenance_dir=root / paths_cfg.get("provenance_dir", "data/processed/provenance"),
        reliability_dir=root / paths_cfg.get("reliability_dir", "data/processed/reliability"),
        acquisition_dir=root / paths_cfg.get("acquisition_dir", "data/processed/acquisition"),
        reference_graph_dir=root / paths_cfg.get("reference_graph_dir", "data/reference"),
        reports_dir=root / paths_cfg.get("reports_dir", "reports"),
        figures_dir=root / paths_cfg.get("figures_dir", "reports/figures"),
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        default_budget=float(acq_cfg.get("default_budget", 150.0)),
        budgets_sweep=[float(b) for b in acq_cfg.get("budgets_sweep", [50.0, 125.0, 250.0, 500.0])],
        max_candidates_pool=int(acq_cfg.get("max_candidates_pool", 6000)),
        verification_pass_rate=float(acq_cfg.get("verification_pass_rate", 0.96)),
        cost_weights={
            "delayed": float(cw.get("delayed", 0.95)),
            "unverified": float(cw.get("unverified", 1.20)),
            "missing": float(cw.get("missing", 2.50)),
        },
        utility_weights=UtilityWeights(
            urgency=float(uw.get("urgency", 0.35)),
            coverage=float(uw.get("coverage", 0.25)),
            stability=float(uw.get("stability", 0.20)),
            calibration=float(uw.get("calibration", 0.10)),
            group=float(uw.get("group", 0.10)),
        ),
        submodular_decay=float(acq_cfg.get("submodular_decay", 0.35)),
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


def _is_inputs_ready(cfg: Phase8Config) -> bool:
    return (
        (cfg.provenance_dir / "provenance_ledger.csv").exists()
        and (cfg.provenance_dir / "observed_graph.pt").exists()
        and (cfg.reliability_dir / "node_reliability.csv").exists()
        and (cfg.reference_graph_dir / "reference_graph.pt").exists()
        and ((cfg.gnn_dir / "gat.pt").exists() or (cfg.gnn_dir / "graphsage.pt").exists())
    )


def _is_phase8_ready(cfg: Phase8Config) -> bool:
    manifest = cfg.acquisition_dir / PHASE8_MANIFEST
    report = cfg.reports_dir / "acquisition_evaluation_report.json"
    cands = cfg.acquisition_dir / "candidates.csv"
    if not (manifest.exists() and report.exists() and cands.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_acquisition_status(config: Phase8Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase8_config()
    inputs_ready = _is_inputs_ready(cfg)
    ready = _is_phase8_ready(cfg)
    manifest: dict[str, Any] = {}
    if ready:
        manifest = json.loads((cfg.acquisition_dir / PHASE8_MANIFEST).read_text(encoding="utf-8"))

    return {
        "inputs_ready": inputs_ready,
        "acquisition_ready": ready,
        "generated_at": manifest.get("completed_at"),
        "default_budget": cfg.default_budget,
        "cost_weights": cfg.cost_weights,
        "active_requests_executed": manifest.get("active_requests_executed", 0),
        "artifacts": {
            "candidates_csv": str(cfg.acquisition_dir / "candidates.csv") if ready else None,
            "report_json": (
                str(cfg.reports_dir / "acquisition_evaluation_report.json") if ready else None
            ),
        },
    }


def _load_gnn_bundle(cfg: Phase8Config, model_key: str) -> dict[str, Any]:
    order = [model_key] if model_key in ("gat", "graphsage") else ["gat", "graphsage"]
    for mk in order:
        p = cfg.gnn_dir / f"{mk}.pt"
        if p.exists():
            ckpt = torch.load(p, weights_only=False)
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
    raise AcquisitionDataNotReadyError("Trained Phase 4 GNN checkpoints are required for Phase 8.")


def _load_suspicious_group_lookup(cfg: Phase8Config) -> dict[int, list[str]]:
    groups_path = cfg.groups_dir / "suspicious_groups.json"
    if not groups_path.exists():
        return {}
    try:
        raw = json.loads(groups_path.read_text(encoding="utf-8"))
        mapping: dict[int, list[str]] = {}
        for grp in raw.get("suspicious_groups", []):
            gid = str(grp.get("group_id", ""))
            for m in grp.get("members", []):
                mapping.setdefault(int(m["tx_id"]), []).append(gid)
        return mapping
    except Exception:
        return {}


def _build_reference_oracle(
    reference_data: Data,
    ledger_df: pd.DataFrame,
) -> ReferenceGraphOracle:
    """Create simulated ReferenceGraphOracle STRICTLY for retrieval execution & post-hoc evaluation."""
    ref_np = reference_data.edge_index.numpy()
    tx_ids = reference_data.tx_id.numpy().astype(np.int64)
    timesteps = reference_data.timestep.numpy().astype(np.int64)

    ref_records = pd.DataFrame(
        {
            "edge_id": [
                f"{int(tx_ids[u])}->{int(tx_ids[v])}"
                for u, v in zip(ref_np[0].tolist(), ref_np[1].tolist())
            ],
            "src_tx_id": tx_ids[ref_np[0]],
            "dst_tx_id": tx_ids[ref_np[1]],
            "timestep": np.maximum(timesteps[ref_np[0]], timesteps[ref_np[1]]),
        }
    )
    # Merge simulated reason/metadata if needed while preserving all authoritative reference pairs
    return ReferenceGraphOracle(reference_data=reference_data, edge_ledger_df=ref_records)


def _render_acquisition_markdown(report: dict[str, Any]) -> str:
    b = report["baseline_metrics"]
    lines = [
        "# Phase 8 — Provenance-Aware Selective Evidence Acquisition Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Model Assessed:** `{report['model_key']}` (threshold `{report['model_threshold']}`)",
        f"- **Primary Candidate Objective:** `a* = argmax E[ΔQ(a)] / C(a)` (with submodular diminishing-returns comparison)",
        f"- **Baseline State:** Mean Reliability=`{b['mean_reliability']}`, Coverage=`{b['mean_coverage']}`, "
        f"High-Risk/Low-Rel Alerts=`{b['high_risk_low_reliability_count']:,}`, Test Brier=`{b['test_brier']}`",
        "",
        "## Mathematical Formulation & Assumptions",
        "",
        "- Candidates are generated strictly from `ObservedGraphView` and public provenance ledger states (`missing`, `delayed`, `unverified`) without using hidden test labels (`y_true`) or unretrieved `ReferenceGraphOracle` edges.",
        "- Costs reflect simulated operational feeds (`delayed=0.95`, `unverified=1.20`, `missing=2.50`, plus `+0.15` when touching cross-group alerts).",
        "- Every retrieved edge passes a simulated verification protocol (`pass_rate=0.96`) before updating `ObservedGraphView`.",
        "- No claims of live bank integration or private external record access are made.",
        "",
        "## Strategy Comparison Across Budgets",
        "",
        "| Budget | Strategy | Requests | Verified | Total Cost | Cum Rel Gain | Touched Rel Gain | HR/LR Resolved | Gain / Cost |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("strategy_comparison", []):
        lines.append(
            f"| {row['budget']} | `{row['strategy']}` | {row['requests_executed']} | "
            f"{row['verified_count']} | {row['total_cost']} | {row['cumulative_reliability_gain']} | "
            f"{row['touched_reliability_gain']} | {row['hr_lr_reduction']} | {row['quality_gain_per_cost']} |"
        )

    lines.extend(
        [
            "",
            "## Ablations & Alternative Formulations (Budget = " + str(report["default_budget"]) + ")",
            "",
            "| Variant | Requests | Verified | Cost | Cum Rel Gain | Gain / Request | Gain / Cost |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report.get("ablation_results", []):
        lines.append(
            f"| {row['label']} | {row['requests_executed']} | {row['verified_count']} | "
            f"{row['total_cost']} | {row['cumulative_reliability_gain']} | "
            f"{row['quality_gain_per_request']} | {row['quality_gain_per_cost']} |"
        )

    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase8_acquisition_experiments(
    config: Phase8Config | None = None,
    model_key: str = "gat",
) -> dict[str, Any]:
    """Run Phase 8 candidate scoring, multi-strategy budget sweep, and ablations."""
    t0 = time.perf_counter()
    cfg = config or load_phase8_config()
    if not _is_inputs_ready(cfg):
        raise AcquisitionDataNotReadyError(
            "Phase 4 GNN checkpoints, Phase 6 observed/reference graphs, and Phase 7 reliability scores are required."
        )

    bundle = _load_gnn_bundle(cfg, model_key)
    base_ledger = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    base_rel = pd.read_csv(cfg.reliability_dir / "node_reliability.csv")
    observed_data: Data = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    assert_no_hidden_edge_leakage(observed_data, base_ledger)

    # Candidate identification & scoring happen STRICTLY before creating/exposing oracle
    group_map = _load_suspicious_group_lookup(cfg)
    candidates_df = compute_candidate_features_and_utilities(
        ledger_df=base_ledger,
        reliability_df=base_rel,
        decision_threshold=bundle["threshold"],
        suspicious_group_by_tx=group_map,
        cost_by_state=cfg.cost_weights,
        weights=cfg.utility_weights,
        max_candidates=cfg.max_candidates_pool,
    )
    _save_csv_atomically(candidates_df, cfg.acquisition_dir / "candidates.csv")

    # Initialize active workspace snapshots at baseline
    _save_csv_atomically(base_ledger, cfg.acquisition_dir / "active_ledger.csv")
    _save_csv_atomically(base_rel, cfg.acquisition_dir / "active_reliability.csv")

    # Build ReferenceGraphOracle strictly for controlled benchmark episodes
    reference_data: Data = torch.load(cfg.reference_graph_dir / "reference_graph.pt", weights_only=False)
    oracle = _build_reference_oracle(reference_data, base_ledger)
    x_norm = (reference_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    suite = run_strategy_and_ablation_suite(
        base_ledger_df=base_ledger,
        base_rel_df=base_rel,
        oracle=oracle,
        reference_data=reference_data,
        x_norm=x_norm,
        model=bundle["model"],
        threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        suspicious_group_by_tx=group_map,
        budgets=cfg.budgets_sweep,
        default_budget=cfg.default_budget,
        cost_by_state=cfg.cost_weights,
        weights=cfg.utility_weights,
        pass_rate=cfg.verification_pass_rate,
        submodular_decay=cfg.submodular_decay,
        max_candidates=cfg.max_candidates_pool,
        seed=cfg.seed,
    )

    figures = generate_acquisition_figures(
        strategy_comparison=suite["strategy_comparison"],
        ablation_results=suite["ablation_results"],
        figures_dir=cfg.figures_dir,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_key": bundle["model_key"],
        "display_name": bundle["display_name"],
        "model_threshold": round(bundle["threshold"], 4),
        "default_budget": cfg.default_budget,
        "cost_weights": cfg.cost_weights,
        "utility_weights": asdict(cfg.utility_weights),
        "total_candidates_evaluated": int(len(candidates_df)),
        "baseline_metrics": suite["baseline_metrics"],
        "strategy_comparison": suite["strategy_comparison"],
        "ablation_results": suite["ablation_results"],
        "figures": figures,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "acquisition_evaluation_report.json",
    )
    _write_text_atomically(
        _render_acquisition_markdown(report),
        cfg.reports_dir / "acquisition_evaluation_report.md",
    )
    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "model_key": bundle["model_key"],
        "active_requests_executed": 0,
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.acquisition_dir / PHASE8_MANIFEST)
    logger.info("Phase 8 acquisition benchmark completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_acquisition_report(config: Phase8Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase8_config()
    path = cfg.reports_dir / "acquisition_evaluation_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def query_acquisition_candidates(
    config: Phase8Config | None = None,
    state: str | None = None,
    split: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase8_config()
    cands_path = cfg.acquisition_dir / "candidates.csv"
    if not cands_path.exists():
        return {"available": False, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    df = pd.read_csv(cands_path)
    df["affected_groups"] = df["affected_groups"].fillna("")
    mask = pd.Series(True, index=df.index)
    if state:
        mask &= df["provenance_state"] == state
    if split:
        mask &= df["split"] == split
    filtered = df.loc[mask]
    total = int(len(filtered))
    sliced = filtered.iloc[offset : offset + limit]
    items = [
        {
            "edge_id": str(r["edge_id"]),
            "src_tx_id": int(r["src_tx_id"]),
            "dst_tx_id": int(r["dst_tx_id"]),
            "timestep": int(r["timestep"]),
            "split": str(r["split"]),
            "provenance_state": str(r["provenance_state"]),
            "affected_groups": [g for g in str(r["affected_groups"]).split(",") if g],
            "max_endpoint_risk": float(r["max_endpoint_risk"]),
            "min_endpoint_reliability": float(r["min_endpoint_reliability"]),
            "expected_delta_q": float(r["expected_delta_q"]),
            "retrieval_cost": float(r["retrieval_cost"]),
            "utility_per_cost": float(r["utility_per_cost"]),
            "selection_reason": str(r["selection_reason"]),
        }
        for r in sliced.to_dict(orient="records")
    ]
    return {"available": True, "total_matching": total, "limit": limit, "offset": offset, "items": items}


def execute_interactive_acquisition(
    config: Phase8Config | None = None,
    strategy: AcquisitionStrategyName = "selective_reliability_aware",
    budget: float = 50.0,
    formulation: FormulationName = "submodular_ratio",
    model_key: str = "gat",
) -> dict[str, Any]:
    """Execute one simulated budgeted acquisition cycle on the active working observed graph."""
    cfg = config or load_phase8_config()
    if not _is_inputs_ready(cfg):
        raise AcquisitionDataNotReadyError("Phase 4, Phase 6, and Phase 7 outputs must be ready first.")

    bundle = _load_gnn_bundle(cfg, model_key)
    active_ledger_path = cfg.acquisition_dir / "active_ledger.csv"
    active_rel_path = cfg.acquisition_dir / "active_reliability.csv"
    base_ledger = (
        pd.read_csv(active_ledger_path)
        if active_ledger_path.exists()
        else pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    )
    base_rel = (
        pd.read_csv(active_rel_path)
        if active_rel_path.exists()
        else pd.read_csv(cfg.reliability_dir / "node_reliability.csv")
    )
    base_metrics = _summarize_state_metrics(base_rel, threshold=bundle["threshold"])

    group_map = _load_suspicious_group_lookup(cfg)
    candidates_df = compute_candidate_features_and_utilities(
        ledger_df=base_ledger,
        reliability_df=base_rel,
        decision_threshold=bundle["threshold"],
        suspicious_group_by_tx=group_map,
        cost_by_state=cfg.cost_weights,
        weights=cfg.utility_weights,
        max_candidates=cfg.max_candidates_pool,
    )

    reference_data: Data = torch.load(cfg.reference_graph_dir / "reference_graph.pt", weights_only=False)
    oracle = _build_reference_oracle(reference_data, base_ledger)
    x_norm = (reference_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    ep = execute_acquisition_episode(
        base_ledger_df=base_ledger,
        base_rel_df=base_rel,
        base_metrics=base_metrics,
        candidates_df=candidates_df,
        oracle=oracle,
        reference_data=reference_data,
        x_norm=x_norm,
        model=bundle["model"],
        threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        strategy=strategy,
        budget=budget,
        formulation=formulation,
        pass_rate=cfg.verification_pass_rate,
        submodular_decay=cfg.submodular_decay,
        seed=cfg.seed,
        num_perturbations=2,
    )

    updated_ledger: pd.DataFrame = ep.pop("updated_ledger_df")
    updated_rel: pd.DataFrame = ep.pop("updated_rel_df")
    _save_csv_atomically(updated_ledger, active_ledger_path)
    _save_csv_atomically(updated_rel, active_rel_path)

    # Refresh remaining ranked candidates list
    rem_cands = compute_candidate_features_and_utilities(
        ledger_df=updated_ledger,
        reliability_df=updated_rel,
        decision_threshold=bundle["threshold"],
        suspicious_group_by_tx=group_map,
        cost_by_state=cfg.cost_weights,
        weights=cfg.utility_weights,
        max_candidates=cfg.max_candidates_pool,
    )
    _save_csv_atomically(rem_cands, cfg.acquisition_dir / "candidates.csv")

    manifest_path = cfg.acquisition_dir / PHASE8_MANIFEST
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest["status"] = "completed"
    manifest["completed_at"] = manifest.get("completed_at", datetime.now(timezone.utc).isoformat())
    manifest["model_key"] = bundle["model_key"]
    manifest["active_requests_executed"] = int(manifest.get("active_requests_executed", 0)) + ep["requests_executed"]
    _write_text_atomically(json.dumps(manifest, indent=2), manifest_path)

    return {
        "before_metrics": base_metrics,
        **ep,
    }


def reset_acquisition_workspace(config: Phase8Config | None = None) -> dict[str, Any]:
    """Reset working acquisition ledger/reliability back to Phase 6/7 baseline."""
    cfg = config or load_phase8_config()
    if not _is_inputs_ready(cfg):
        raise AcquisitionDataNotReadyError("Phase 6 & Phase 7 baselines not available.")

    bundle = _load_gnn_bundle(cfg, "gat")
    base_ledger = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    base_rel = pd.read_csv(cfg.reliability_dir / "node_reliability.csv")
    _save_csv_atomically(base_ledger, cfg.acquisition_dir / "active_ledger.csv")
    _save_csv_atomically(base_rel, cfg.acquisition_dir / "active_reliability.csv")

    group_map = _load_suspicious_group_lookup(cfg)
    cands = compute_candidate_features_and_utilities(
        ledger_df=base_ledger,
        reliability_df=base_rel,
        decision_threshold=bundle["threshold"],
        suspicious_group_by_tx=group_map,
        cost_by_state=cfg.cost_weights,
        weights=cfg.utility_weights,
        max_candidates=cfg.max_candidates_pool,
    )
    _save_csv_atomically(cands, cfg.acquisition_dir / "candidates.csv")
    manifest_path = cfg.acquisition_dir / PHASE8_MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["active_requests_executed"] = 0
        _write_text_atomically(json.dumps(manifest, indent=2), manifest_path)

    return {
        "status": "reset",
        "remaining_candidates": int(len(cands)),
        "baseline_metrics": _summarize_state_metrics(base_rel, threshold=bundle["threshold"]),
    }
