"""End-to-end Phase 5 suspicious group extraction, evaluation, and query service."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import pickle
import time
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from ml_engine.group_analysis.analyzer import extract_suspicious_and_control_groups
from ml_engine.group_analysis.exceptions import (
    GroupAnalysisError,
    GroupDataNotReadyError,
)
from ml_engine.group_analysis.visualizer import generate_group_figures

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE2_MANIFEST = "_phase2_manifest.json"
PHASE4_MANIFEST = "_phase4_manifest.json"
PHASE5_MANIFEST = "_phase5_manifest.json"

_GROUPS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass(slots=True)
class Phase5Config:
    """Filesystem paths and extraction parameters for Phase 5 group analysis."""

    graphs_dir: Path
    gnn_dir: Path
    groups_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed_prob_threshold: float
    min_group_size: int
    max_group_size: int
    max_suspicious_groups: int
    max_control_groups: int
    include_1hop_bridges: bool


def load_phase5_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase5Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    ga_cfg = raw_cfg.get("group_analysis", {})

    graphs_dir = root / paths_cfg.get("graphs_dir", "data/processed/graphs")
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")
    groups_dir = root / paths_cfg.get("groups_dir", "data/processed/groups")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    return Phase5Config(
        graphs_dir=graphs_dir,
        gnn_dir=models_dir / "gnn",
        groups_dir=groups_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed_prob_threshold=float(ga_cfg.get("seed_prob_threshold", 0.70)),
        min_group_size=int(ga_cfg.get("min_group_size", 3)),
        max_group_size=int(ga_cfg.get("max_group_size", 60)),
        max_suspicious_groups=int(ga_cfg.get("max_suspicious_groups", 150)),
        max_control_groups=int(ga_cfg.get("max_control_groups", 30)),
        include_1hop_bridges=bool(ga_cfg.get("include_1hop_bridges", True)),
    )


def _write_text_atomically(content: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_inputs_ready(cfg: Phase5Config) -> bool:
    return (
        (cfg.graphs_dir / PHASE2_MANIFEST).exists()
        and (cfg.graphs_dir / "nx_graph.pkl").exists()
        and (cfg.gnn_dir / PHASE4_MANIFEST).exists()
        and (cfg.gnn_dir / "gnn_predictions.csv").exists()
    )


def _is_phase5_ready(cfg: Phase5Config) -> bool:
    manifest = cfg.groups_dir / PHASE5_MANIFEST
    groups_json = cfg.groups_dir / "suspicious_groups.json"
    report_json = cfg.reports_dir / "suspicious_groups_report.json"
    if not (manifest.exists() and groups_json.exists() and report_json.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_groups_status(config: Phase5Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase5_config()
    inputs_ready = _is_inputs_ready(cfg)
    groups_ready = _is_phase5_ready(cfg)
    manifest_data: dict[str, Any] = {}
    if groups_ready:
        manifest_data = json.loads((cfg.groups_dir / PHASE5_MANIFEST).read_text(encoding="utf-8"))

    return {
        "inputs_ready": inputs_ready,
        "groups_ready": groups_ready,
        "analyzed_at": manifest_data.get("completed_at"),
        "suspicious_group_count": manifest_data.get("suspicious_group_count", 0),
        "control_group_count": manifest_data.get("control_group_count", 0),
        "explicit_group_labels_available": False,
        "artifacts": {
            "groups_json": str(cfg.groups_dir / "suspicious_groups.json") if groups_ready else None,
            "report_json": str(cfg.reports_dir / "suspicious_groups_report.json") if groups_ready else None,
        },
    }


def _summarize_group_collection(groups: list[dict[str, Any]]) -> dict[str, Any]:
    if not groups:
        return {
            "group_count": 0,
            "total_member_nodes": 0,
            "total_edges": 0,
            "mean_group_risk_score": 0.0,
            "max_group_risk_score": 0.0,
            "known_illicit": 0,
            "known_licit": 0,
            "unknown_nodes": 0,
            "overall_labeled_illicit_purity": None,
            "tier_counts": {"high": 0, "medium": 0, "low": 0},
        }

    illicit = sum(g["posthoc_evaluation"]["known_illicit"] for g in groups)
    licit = sum(g["posthoc_evaluation"]["known_licit"] for g in groups)
    unknown = sum(g["posthoc_evaluation"]["unknown_count"] for g in groups)
    labeled = illicit + licit
    scores = [g["group_risk_score"] for g in groups]

    tier_counts = {"high": 0, "medium": 0, "low": 0}
    for g in groups:
        tier_counts[g["risk_tier"]] = tier_counts.get(g["risk_tier"], 0) + 1

    return {
        "group_count": len(groups),
        "total_member_nodes": sum(g["node_count"] for g in groups),
        "total_edges": sum(g["edge_count"] for g in groups),
        "mean_group_risk_score": round(float(np.mean(scores)), 4),
        "max_group_risk_score": round(float(np.max(scores)), 4),
        "known_illicit": illicit,
        "known_licit": licit,
        "unknown_nodes": unknown,
        "overall_labeled_illicit_purity": round(illicit / labeled, 4) if labeled > 0 else None,
        "tier_counts": tier_counts,
    }


def _build_group_evaluation(
    suspicious_groups: list[dict[str, Any]],
    control_groups: list[dict[str, Any]],
    preds_df: pd.DataFrame,
    seed_prob_threshold: float,
) -> dict[str, Any]:
    susp_summary = _summarize_group_collection(suspicious_groups)
    ctrl_summary = _summarize_group_collection(control_groups)

    labeled_df = preds_df[preds_df["is_labeled"].astype(bool)]
    bg_illicit = int((labeled_df["label"] == "illicit").sum())
    bg_total = int(len(labeled_df))
    bg_rate = round(bg_illicit / max(1, bg_total), 4)

    p_gat = preds_df["prob_gat"].to_numpy() if "prob_gat" in preds_df.columns else np.zeros(len(preds_df))
    p_sage = preds_df["prob_graphsage"].to_numpy() if "prob_graphsage" in preds_df.columns else np.zeros(len(preds_df))
    p_comb = np.maximum(p_gat, p_sage)

    labeled_mask = preds_df["is_labeled"].to_numpy(dtype=bool)
    flagged_labeled = (p_comb >= seed_prob_threshold) & labeled_mask
    tx_flagged_total = int(np.sum(flagged_labeled))
    tx_flagged_illicit = int(
        np.sum(flagged_labeled & (preds_df["label"].to_numpy() == "illicit"))
    )
    tx_precision = round(tx_flagged_illicit / max(1, tx_flagged_total), 4)

    group_purity = susp_summary["overall_labeled_illicit_purity"]
    enrichment_lift = (
        round(group_purity / bg_rate, 2)
        if group_purity is not None and bg_rate > 0
        else None
    )

    # Count how many bridge/unknown or below-threshold nodes sit inside suspicious groups
    bridge_unknown_count = susp_summary["unknown_nodes"]
    below_thr_in_groups = sum(
        sum(1 for m in g["members"] if not m["is_high_risk_node"])
        for g in suspicious_groups
    )

    # Held-out test split group breakdown
    test_susp = [g for g in suspicious_groups if g["split"] == "test"]
    test_summary = _summarize_group_collection(test_susp)

    return {
        "explicit_group_labels_available": False,
        "dataset_limitation_note": (
            "The Elliptic dataset provides transaction-level labels (`illicit`, `licit`, `unknown`) "
            "only and does not provide explicit fraud-ring or coordinated-group ground-truth labels, "
            "nor account/merchant/device entities. Group evaluation therefore uses post-hoc labeled "
            "illicit purity, enrichment lift over the background illicit rate, and separation from "
            "low-risk connected control regions. Not all connected components are assumed fraudulent."
        ),
        "evaluation_criteria": [
            "Illicit Purity Among Labeled Members: fraction of labeled nodes in extracted suspicious groups that are truly illicit.",
            "Enrichment Lift vs. Background: ratio of group illicit purity to overall labeled illicit prevalence.",
            "Suspicious vs. Control Separation: risk score and purity gap between suspicious subgraphs and matched benign connected components.",
            "Structural Bridge Discovery: count of unlabeled (`unknown`) or sub-threshold bridge transactions surfaced via group context.",
        ],
        "suspicious_summary": susp_summary,
        "control_summary": ctrl_summary,
        "test_split_suspicious_summary": test_summary,
        "group_vs_transaction_comparison": {
            "background_labeled_illicit_rate": bg_rate,
            "tx_level_flagged_labeled_count": tx_flagged_total,
            "tx_level_flagged_illicit_count": tx_flagged_illicit,
            "tx_level_flagged_precision": tx_precision,
            "group_level_labeled_illicit_purity": group_purity,
            "group_enrichment_lift_vs_background": enrichment_lift,
            "unknown_nodes_surfaced_in_groups": bridge_unknown_count,
            "sub_threshold_bridge_nodes_in_groups": below_thr_in_groups,
        },
    }


def _render_group_markdown(report: dict[str, Any]) -> str:
    ev = report["evaluation"]
    susp = ev["suspicious_summary"]
    ctrl = ev["control_summary"]
    comp = ev["group_vs_transaction_comparison"]

    lines = [
        "# Phase 5 Suspicious Group & Fraud-Ring Analysis Report",
        "",
        f"- **Generated At (UTC):** {report['generated_at']}",
        f"- **Explicit Group / Fraud-Ring Labels Available:** `{ev['explicit_group_labels_available']}`",
        f"- **Seed Risk Threshold:** `{report['parameters']['seed_prob_threshold']}`",
        "",
        "## Dataset Limitation & Non-Guilt Principle",
        "",
        ev["dataset_limitation_note"],
        "",
        "## Suspicious Subgraphs vs. Control Connected Regions",
        "",
        "| Collection | Groups | Member Nodes | Edges | Mean Risk Score | Known Illicit | Known Licit | Unknown | Labeled Illicit Purity |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Suspicious Subgraphs | {susp['group_count']} | {susp['total_member_nodes']:,} | {susp['total_edges']:,} | "
        f"{susp['mean_group_risk_score']:.4f} | {susp['known_illicit']:,} | {susp['known_licit']:,} | "
        f"{susp['unknown_nodes']:,} | {susp['overall_labeled_illicit_purity'] if susp['overall_labeled_illicit_purity'] is not None else 'N/A'} |",
        f"| Control Connected Regions | {ctrl['group_count']} | {ctrl['total_member_nodes']:,} | {ctrl['total_edges']:,} | "
        f"{ctrl['mean_group_risk_score']:.4f} | {ctrl['known_illicit']:,} | {ctrl['known_licit']:,} | "
        f"{ctrl['unknown_nodes']:,} | {ctrl['overall_labeled_illicit_purity'] if ctrl['overall_labeled_illicit_purity'] is not None else 'N/A'} |",
        "",
        "## Group-Level vs. Transaction-Level Comparison",
        "",
        f"- Background Labeled Illicit Rate: `{comp['background_labeled_illicit_rate']:.4f}`",
        f"- Transaction-Level Flagged Precision (at seed threshold): `{comp['tx_level_flagged_precision']:.4f}`",
        f"- Group-Level Labeled Illicit Purity: `{comp['group_level_labeled_illicit_purity']}`",
        f"- Group Enrichment Lift vs. Background: `{comp['group_enrichment_lift_vs_background']}x`",
        f"- Unlabeled (`unknown`) Nodes Surfaced Inside Suspicious Groups: `{comp['unknown_nodes_surfaced_in_groups']:,}`",
        "",
        "## Top 10 Ranked Suspicious Groups",
        "",
        "| Group ID | Split | Timesteps | Nodes | Edges | Risk Score | Tier | HR Pair Edges | Longest Path | Cycles | Known Illicit / Labeled |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]

    for g in report["top_groups_preview"][:10]:
        f = g["features"]
        pe = g["posthoc_evaluation"]
        labeled = pe["known_illicit"] + pe["known_licit"]
        lines.append(
            f"| `{g['group_id']}` | `{g['split']}` | t{g['timestep_min']}–t{g['timestep_max']} | "
            f"{g['node_count']} | {g['edge_count']} | {g['group_risk_score']:.4f} | {g['risk_tier']} | "
            f"{f['high_risk_pair_edges']} | {f['longest_directed_path']} | {f['cycle_count']} | "
            f"{pe['known_illicit']}/{labeled} |"
        )

    return "\n".join(lines) + "\n"


def run_phase5_group_pipeline(config: Phase5Config | None = None) -> dict[str, Any]:
    """Extract suspicious & control groups, compute risk & evaluation metrics, and save."""
    cfg = config or load_phase5_config()
    if not _is_inputs_ready(cfg):
        raise GroupDataNotReadyError(
            "Phase 2 NetworkX graph and Phase 4 GNN predictions are required before Phase 5."
        )

    start_time = time.perf_counter()
    logger.info("Starting Phase 5 suspicious group analysis...")

    cfg.groups_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cfg.groups_dir / PHASE5_MANIFEST
    manifest_path.unlink(missing_ok=True)

    with (cfg.graphs_dir / "nx_graph.pkl").open("rb") as handle:
        full_graph: nx.DiGraph = pickle.load(handle)

    preds_df = pd.read_csv(cfg.gnn_dir / "gnn_predictions.csv")

    suspicious_groups, control_groups = extract_suspicious_and_control_groups(
        full_graph=full_graph,
        preds_df=preds_df,
        seed_prob_threshold=cfg.seed_prob_threshold,
        min_group_size=cfg.min_group_size,
        max_group_size=cfg.max_group_size,
        max_suspicious_groups=cfg.max_suspicious_groups,
        max_control_groups=cfg.max_control_groups,
        include_1hop_bridges=cfg.include_1hop_bridges,
    )

    evaluation = _build_group_evaluation(
        suspicious_groups=suspicious_groups,
        control_groups=control_groups,
        preds_df=preds_df,
        seed_prob_threshold=cfg.seed_prob_threshold,
    )

    figure_paths = generate_group_figures(
        suspicious_groups=suspicious_groups,
        control_groups=control_groups,
        evaluation=evaluation,
        figures_dir=cfg.figures_dir,
    )

    groups_store = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suspicious_groups": suspicious_groups,
        "control_groups": control_groups,
    }
    _write_text_atomically(
        json.dumps(groups_store, indent=2),
        cfg.groups_dir / "suspicious_groups.json",
    )

    def _strip_members(g: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in g.items() if k not in ("members", "edges")}

    report = {
        "generated_at": groups_store["generated_at"],
        "parameters": {
            "seed_prob_threshold": cfg.seed_prob_threshold,
            "min_group_size": cfg.min_group_size,
            "max_group_size": cfg.max_group_size,
            "include_1hop_bridges": cfg.include_1hop_bridges,
        },
        "evaluation": evaluation,
        "top_groups_preview": [_strip_members(g) for g in suspicious_groups[:20]],
        "figures": figure_paths,
        "total_pipeline_seconds": round(time.perf_counter() - start_time, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "suspicious_groups_report.json",
    )
    _write_text_atomically(
        _render_group_markdown(report),
        cfg.reports_dir / "suspicious_groups_report.md",
    )

    manifest_payload = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "suspicious_group_count": len(suspicious_groups),
        "control_group_count": len(control_groups),
    }
    _write_text_atomically(json.dumps(manifest_payload, indent=2), manifest_path)
    logger.info("Phase 5 group analysis completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_group_report(config: Phase5Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase5_config()
    path = cfg.reports_dir / "suspicious_groups_report.json"
    if not _is_phase5_ready(cfg) or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_groups_store(cfg: Phase5Config) -> dict[str, Any]:
    if not _is_phase5_ready(cfg):
        raise GroupAnalysisError("Suspicious group analysis has not been run yet.")
    store_path = cfg.groups_dir / "suspicious_groups.json"
    mtime_ns = store_path.stat().st_mtime_ns
    cache_key = (str(store_path.resolve()), mtime_ns)
    if cache_key not in _GROUPS_CACHE:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        by_id = {
            g["group_id"]: g
            for g in data.get("suspicious_groups", []) + data.get("control_groups", [])
        }
        _GROUPS_CACHE.clear()
        _GROUPS_CACHE[cache_key] = {**data, "by_id": by_id}
    return _GROUPS_CACHE[cache_key]


def list_groups(
    config: Phase5Config | None = None,
    group_type: str = "suspicious",
    split: str | None = None,
    risk_tier: str | None = None,
    min_size: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase5_config()
    if not _is_phase5_ready(cfg):
        return {"available": False, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    store = _load_groups_store(cfg)
    if group_type == "suspicious":
        pool = list(store["suspicious_groups"])
    elif group_type == "control":
        pool = list(store["control_groups"])
    else:
        pool = list(store["suspicious_groups"]) + list(store["control_groups"])

    if split:
        pool = [g for g in pool if g["split"] == split]
    if risk_tier:
        pool = [g for g in pool if g["risk_tier"] == risk_tier]
    if min_size is not None:
        pool = [g for g in pool if g["node_count"] >= min_size]

    total = len(pool)
    page = pool[offset : offset + limit]
    items = [{k: v for k, v in g.items() if k not in ("members", "edges")} for g in page]
    return {
        "available": True,
        "total_matching": total,
        "limit": limit,
        "offset": offset,
        "items": items,
    }


def get_group_detail(
    config: Phase5Config | None = None,
    group_id: str = "",
) -> dict[str, Any]:
    cfg = config or load_phase5_config()
    store = _load_groups_store(cfg)
    group = store["by_id"].get(group_id)
    if group is None:
        raise KeyError(f"Group '{group_id}' was not found.")
    return group
