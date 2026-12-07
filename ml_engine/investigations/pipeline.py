"""Phase 11 evidence-aware investigation prioritisation pipeline and case queries."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import yaml

from ml_engine.investigations.exceptions import InvestigationDataNotReadyError
from ml_engine.investigations.feedback_experiments import (
    run_controlled_feedback_update_experiment,
)
from ml_engine.investigations.prioritizer import (
    DECISION_SUPPORT_DISCLAIMER,
    EXPOSURE_AVAILABILITY_NOTE,
    build_investigation_cases,
    evaluate_prioritisation_vs_baselines,
)
from ml_engine.investigations.visualizer import generate_investigation_figures
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE11_MANIFEST = "_phase11_manifest.json"

_INV_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass(slots=True)
class Phase11Config:
    """Filesystem paths and prioritisation parameters for Phase 11."""

    gnn_dir: Path
    groups_dir: Path
    provenance_dir: Path
    reliability_dir: Path
    acquisition_dir: Path
    investigations_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    default_capacity: int
    capacities_sweep: list[int]
    weights: dict[str, float]


def load_phase11_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase11Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    inv_cfg = raw_cfg.get("investigations", {})
    w = inv_cfg.get("weights", {})

    return Phase11Config(
        gnn_dir=root / paths_cfg.get("models_dir", "data/processed/models") / "gnn",
        groups_dir=root / paths_cfg.get("groups_dir", "data/processed/groups"),
        provenance_dir=root / paths_cfg.get("provenance_dir", "data/processed/provenance"),
        reliability_dir=root / paths_cfg.get("reliability_dir", "data/processed/reliability"),
        acquisition_dir=root / paths_cfg.get("acquisition_dir", "data/processed/acquisition"),
        investigations_dir=root / paths_cfg.get("investigations_dir", "data/processed/investigations"),
        reports_dir=root / paths_cfg.get("reports_dir", "reports"),
        figures_dir=root / paths_cfg.get("figures_dir", "reports/figures"),
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        default_capacity=int(inv_cfg.get("default_capacity", 100)),
        capacities_sweep=[int(k) for k in inv_cfg.get("capacities_sweep", [25, 50, 100, 250, 500])],
        weights={
            "base_risk": float(w.get("base_risk", 0.50)),
            "evidenced_risk": float(w.get("evidenced_risk", 0.20)),
            "improvable_uncertainty": float(w.get("improvable_uncertainty", 0.20)),
            "group_context": float(w.get("group_context", 0.10)),
        },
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


def _is_inputs_ready(cfg: Phase11Config) -> bool:
    return (
        (cfg.reliability_dir / "node_reliability.csv").exists()
        and (cfg.provenance_dir / "observed_graph.pt").exists()
        and ((cfg.gnn_dir / "gat.pt").exists() or (cfg.gnn_dir / "graphsage.pt").exists())
    )


def _is_phase11_ready(cfg: Phase11Config) -> bool:
    manifest = cfg.investigations_dir / PHASE11_MANIFEST
    report = cfg.reports_dir / "investigation_prioritisation_report.json"
    cases = cfg.investigations_dir / "prioritised_cases.csv"
    if not (manifest.exists() and report.exists() and cases.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_investigations_status(config: Phase11Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase11_config()
    inputs_ready = _is_inputs_ready(cfg)
    ready = _is_phase11_ready(cfg)
    manifest: dict[str, Any] = {}
    if ready:
        manifest = json.loads((cfg.investigations_dir / PHASE11_MANIFEST).read_text(encoding="utf-8"))

    return {
        "inputs_ready": inputs_ready,
        "investigations_ready": ready,
        "generated_at": manifest.get("completed_at"),
        "default_capacity": cfg.default_capacity,
        "exposure_supported": bool(manifest.get("exposure_supported", False)),
        "decision_support_disclaimer": DECISION_SUPPORT_DISCLAIMER,
        "exposure_note": EXPOSURE_AVAILABILITY_NOTE,
        "artifacts": {
            "cases_csv": str(cfg.investigations_dir / "prioritised_cases.csv") if ready else None,
            "report_json": (
                str(cfg.reports_dir / "investigation_prioritisation_report.json") if ready else None
            ),
        },
    }


def _load_group_lookup(cfg: Phase11Config) -> dict[int, list[str]]:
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


def _load_gnn_ckpt(cfg: Phase11Config, model_key: str) -> dict[str, Any]:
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
                "model": model,
                "model_init_kwargs": ckpt["model_init_kwargs"],
                "state_dict": ckpt["state_dict"],
                "threshold": float(ckpt["threshold"]),
                "feature_mean": ckpt["feature_mean"].float(),
                "feature_std": ckpt["feature_std"].float(),
                "bidirectional": bool(ckpt.get("bidirectional", True)),
            }
    raise InvestigationDataNotReadyError("Trained GNN checkpoints are required.")


def _render_phase11_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 11 — Evidence-Aware Investigation Prioritisation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Disclaimer:** {report['decision_support_disclaimer']}",
        f"- **Financial Exposure Supported:** `{report['exposure_supported']}` — {report['exposure_note']}",
        "",
        "## Ranking Quality Comparison Across Review Capacities (Held-Out Test)",
        "",
        "| Capacity K | Ranker | Precision@K | Recall@K | NDCG@K | MAP@K | Mean Rel@K | Well-Evidenced@K | Improvable@K |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["ranking_evaluation"].get("rows", []):
        lines.append(
            f"| {r['k']} | `{r['ranker']}` | {r['precision_at_k']} | {r['recall_at_k']} | "
            f"{r['ndcg_at_k']} | {r['map_at_k']} | {r['mean_reliability_at_k']} | "
            f"{r['well_evidenced_share_at_k']} | {r['evidence_improvable_share_at_k']} |"
        )

    lines.extend(
        [
            "",
            "## Controlled Validated Investigator Feedback Experiment",
            "",
            f"- Feedback Pool: `{report['feedback_experiment']['feedback_pool_total']}` "
            f"(Validated Accepted: `{report['feedback_experiment']['validated_feedback_accepted']}`, "
            f"Unvalidated/Deferred Excluded: `{report['feedback_experiment']['unvalidated_or_deferred_excluded']}`)",
            "",
            "| Condition | Feedback Used | Test PR-AUC | Test F1 | Test Brier | Precision@100 | NDCG@100 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["feedback_experiment"].get("results", []):
        lines.append(
            f"| {row['label']} | {row['feedback_records_used']} | {row['test_pr_auc']} | "
            f"{row['test_f1']} | {row['test_brier']} | {row['precision_at_100']} | {row['ndcg_at_100']} |"
        )

    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase11_prioritisation_pipeline(
    config: Phase11Config | None = None,
    exposure_by_tx: dict[int, float] | None = None,
    model_key: str = "gat",
) -> dict[str, Any]:
    """Build evidence-aware case queue, evaluate Precision@K/NDCG@K, and run feedback experiment."""
    t0 = time.perf_counter()
    cfg = config or load_phase11_config()
    if not _is_inputs_ready(cfg):
        raise InvestigationDataNotReadyError(
            "Phase 4 GNN checkpoints, Phase 6 observed_graph.pt, and Phase 7 node_reliability.csv are required."
        )

    rel_df = pd.read_csv(cfg.reliability_dir / "node_reliability.csv")
    cands_path = cfg.acquisition_dir / "candidates.csv"
    cands_df = pd.read_csv(cands_path) if cands_path.exists() else None
    group_map = _load_group_lookup(cfg)

    cases_df, exposure_supported = build_investigation_cases(
        reliability_df=rel_df,
        candidates_df=cands_df,
        suspicious_group_by_tx=group_map,
        exposure_by_tx=exposure_by_tx,
        weights=cfg.weights,
    )
    _save_csv_atomically(cases_df, cfg.investigations_dir / "prioritised_cases.csv")

    ranking_eval = evaluate_prioritisation_vs_baselines(
        cases_df=cases_df,
        capacities=cfg.capacities_sweep,
        seed=cfg.seed,
    )

    # Controlled investigator feedback update experiment (on validation pool ONLY)
    obs_data: Data = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    gnn = _load_gnn_ckpt(cfg, model_key)
    x_norm = (obs_data.x.float() - gnn["feature_mean"]) / gnn["feature_std"]
    mp_edges = (
        to_undirected(obs_data.edge_index, num_nodes=int(obs_data.num_nodes))
        if gnn["bidirectional"] and obs_data.edge_index.shape[1] > 0
        else obs_data.edge_index
    )

    feedback_exp = run_controlled_feedback_update_experiment(
        data=obs_data,
        x_norm=x_norm,
        mp_edges=mp_edges,
        cases_df=cases_df,
        model_key=gnn["model_key"],
        model_init_kwargs=gnn["model_init_kwargs"],
        base_state_dict=gnn["state_dict"],
        threshold=gnn["threshold"],
        seed=cfg.seed,
    )

    figures = generate_investigation_figures(ranking_eval.get("rows", []), cfg.figures_dir)

    action_counts = {
        str(k): int(v) for k, v in cases_df["recommended_action"].value_counts().to_dict().items()
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision_support_disclaimer": DECISION_SUPPORT_DISCLAIMER,
        "exposure_supported": exposure_supported,
        "exposure_note": EXPOSURE_AVAILABILITY_NOTE,
        "weights": cfg.weights,
        "total_cases": int(len(cases_df)),
        "action_counts": action_counts,
        "ranking_evaluation": ranking_eval,
        "feedback_experiment": feedback_exp,
        "figures": figures,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "investigation_prioritisation_report.json",
    )
    _write_text_atomically(
        _render_phase11_markdown(report),
        cfg.reports_dir / "investigation_prioritisation_report.md",
    )

    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "exposure_supported": exposure_supported,
        "total_cases": int(len(cases_df)),
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.investigations_dir / PHASE11_MANIFEST)
    _INV_CACHE.clear()
    logger.info("Phase 11 prioritisation pipeline completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_investigations_report(config: Phase11Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase11_config()
    path = cfg.reports_dir / "investigation_prioritisation_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_cases_cached(cfg: Phase11Config) -> dict[str, Any] | None:
    csv_path = cfg.investigations_dir / "prioritised_cases.csv"
    if not csv_path.exists():
        return None
    mtime_ns = csv_path.stat().st_mtime_ns
    key = (str(csv_path.resolve()), mtime_ns)
    if key in _INV_CACHE:
        return _INV_CACHE[key]

    df = pd.read_csv(csv_path, dtype={"suspicious_groups": "string"}, low_memory=False)
    df["suspicious_groups"] = df["suspicious_groups"].fillna("")
    by_case = df.set_index("case_id", drop=False)
    entry = {"df": df, "by_case": by_case}
    _INV_CACHE.clear()
    _INV_CACHE[key] = entry
    return entry


def _serialize_case_row(r: dict[str, Any]) -> dict[str, Any]:
    exp_val = r.get("financial_exposure")
    groups_str = str(r.get("suspicious_groups") or "")
    return {
        "case_id": str(r["case_id"]),
        "tx_id": int(r["tx_id"]),
        "timestep": int(r["timestep"]),
        "split": str(r["split"]),
        "priority_rank": int(r["priority_rank"]),
        "priority_score": float(r["priority_score"]),
        "fraud_probability": float(r["fraud_probability"]),
        "evidence_reliability_score": float(r["evidence_reliability_score"]),
        "evidence_completeness": float(r["evidence_completeness"]),
        "evidence_improvement_potential": float(r["evidence_improvement_potential"]),
        "non_observed_incident_edges": int(r["non_observed_incident_edges"]),
        "suspicious_groups": [g for g in groups_str.split(",") if g],
        "exposure_supported": bool(r["exposure_supported"]),
        "financial_exposure": None if pd.isna(exp_val) else float(exp_val),
        "recommended_action": str(r["recommended_action"]),
        "priority_reason": str(r["priority_reason"]),
    }


def query_investigation_cases(
    config: Phase11Config | None = None,
    recommended_action: str | None = None,
    split: str | None = None,
    min_risk: float | None = None,
    max_reliability: float | None = None,
    tx_id: int | None = None,
    sort_by: str = "priority_score",
    capacity: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase11_config()
    cached = _load_cases_cached(cfg)
    if cached is None:
        return {"available": False, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    df: pd.DataFrame = cached["df"]
    mask = pd.Series(True, index=df.index)
    if recommended_action:
        mask &= df["recommended_action"] == recommended_action
    if split:
        mask &= df["split"] == split
    if min_risk is not None:
        mask &= df["fraud_probability"] >= float(min_risk)
    if max_reliability is not None:
        mask &= df["evidence_reliability_score"] <= float(max_reliability)
    if tx_id is not None:
        mask &= df["tx_id"] == int(tx_id)

    filtered = df.loc[mask]
    if sort_by == "fraud_probability":
        filtered = filtered.sort_values("fraud_probability", ascending=False)
    elif sort_by == "lowest_reliability":
        filtered = filtered.sort_values("evidence_reliability_score", ascending=True)
    elif sort_by == "improvement_potential":
        filtered = filtered.sort_values("evidence_improvement_potential", ascending=False)
    else:
        filtered = filtered.sort_values("priority_rank", ascending=True)

    if capacity is not None and capacity > 0:
        filtered = filtered.head(int(capacity))

    total = int(len(filtered))
    sliced = filtered.iloc[offset : offset + limit]
    items = [_serialize_case_row(r) for r in sliced.to_dict(orient="records")]
    return {"available": True, "total_matching": total, "limit": limit, "offset": offset, "items": items}


def get_investigation_case_detail(
    config: Phase11Config | None = None,
    case_id: str = "",
) -> dict[str, Any]:
    cfg = config or load_phase11_config()
    cached = _load_cases_cached(cfg)
    if cached is None:
        raise InvestigationDataNotReadyError("Phase 11 investigation queue has not been generated yet.")

    by_case: pd.DataFrame = cached["by_case"]
    if case_id not in by_case.index:
        raise KeyError(f"Case ID '{case_id}' was not found in investigation queue.")

    row = by_case.loc[case_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    detail = _serialize_case_row(row.to_dict())
    detail["decision_support_disclaimer"] = DECISION_SUPPORT_DISCLAIMER
    detail["exposure_note"] = EXPOSURE_AVAILABILITY_NOTE
    return detail
