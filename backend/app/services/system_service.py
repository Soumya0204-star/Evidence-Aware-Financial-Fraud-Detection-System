"""System-wide Phase 12 services: settings persistence, dashboard aggregation, and tx dossiers."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    AcquisitionEventRecord,
    AcquisitionRun,
    BackgroundJobRecord,
    GraphUpdateOutcomeRecord,
    GraphUpdateRun,
    InvestigationFeedbackRecord,
    SystemSettingsRecord,
)
from app.models.dataset import DatasetIngestionRun
from app.services.acquisition_service import AcquisitionService
from app.services.dataset_service import DatasetService
from app.services.drift_service import DriftService
from app.services.gnn_service import GNNService
from app.services.graph_service import GraphService
from app.services.graph_update_service import GraphUpdateService
from app.services.group_service import GroupAnalysisService
from app.services.investigation_service import InvestigationService
from app.services.model_service import BaselineModelService
from app.services.provenance_service import ProvenanceService
from app.services.reliability_service import ReliabilityService

logger = logging.getLogger(__name__)


def build_data_boundary_metadata() -> dict[str, Any]:
    return {
        "actual_dataset_components": [
            "Elliptic Bitcoin transactions, edges, 165 anonymized features, and sparse illicit/licit labels (data/raw, data/processed)",
            "Temporal splits, baseline/GNN evaluations, connected subgraph motifs, and cold-start structural tiers",
        ],
        "simulated_components": [
            "Phase 6 partial observability (5%-40% masked/delayed edges) & synthetic source provenance labels",
            "Phase 8 budgeted retrieval against reference edges & Phase 9 synthetic edge submissions",
            "Phase 11 hypothetical investigator feedback stored separately in PostgreSQL",
        ],
        "auth_mode_note": (
            "Single-tenant research & analyst workbench: no multi-user login is enforced in local/research mode. "
            "All destructive/stateful analyst actions (acquisition runs, graph updates, validated feedback, settings changes) "
            "are recorded with timestamps and actor attribution in PostgreSQL."
        ),
    }


def _safe_count(db: Session, model: Any) -> int:
    try:
        val = db.execute(select(func.count()).select_from(model)).scalar_one_or_none()
        return int(val or 0)
    except Exception:
        db.rollback()
        return 0


class SystemOpsService:
    """Coordinates Phase 12 settings persistence, cross-phase dashboard KPIs, and dossiers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get_settings_view(self, db: Session) -> dict[str, Any]:
        rows: list[SystemSettingsRecord] = []
        try:
            rows = (
                db.execute(select(SystemSettingsRecord).order_by(SystemSettingsRecord.id.desc()).limit(15))
                .scalars()
                .all()
            )
        except Exception as exc:
            db.rollback()
            logger.warning("Could not query system_settings_audit: %s", exc)

        latest = rows[0] if rows else None
        workbench = {
            "default_capacity": latest.default_capacity if latest else 100,
            "default_acquisition_budget": float(latest.default_acquisition_budget) if latest else 15.0,
            "polling_interval_ms": latest.polling_interval_ms if latest else 4000,
            "reliability_warning_threshold": float(latest.reliability_warning_threshold) if latest else 0.65,
            "auto_refresh_jobs": bool(latest.auto_refresh_jobs) if latest else True,
            "updated_by": latest.updated_by if latest else "system_default",
            "note": latest.note if latest else "Initial default workbench profile",
        }
        recent_changes = [
            {
                "id": r.id,
                "setting_key": r.setting_key,
                "default_capacity": r.default_capacity,
                "default_acquisition_budget": float(r.default_acquisition_budget),
                "polling_interval_ms": r.polling_interval_ms,
                "reliability_warning_threshold": float(r.reliability_warning_threshold),
                "auto_refresh_jobs": bool(r.auto_refresh_jobs),
                "updated_by": r.updated_by,
                "note": r.note,
                "updated_at": r.updated_at,
            }
            for r in rows
        ]
        return {
            "app_name": self._settings.app_name,
            "app_env": self._settings.app_env,
            "app_version": self._settings.app_version,
            "api_v1_prefix": self._settings.api_v1_prefix,
            "database_target": self._settings.masked_database_url,
            "cors_origins": self._settings.cors_origins_list,
            "workbench": workbench,
            "last_updated_at": latest.updated_at if latest else None,
            "data_boundaries": build_data_boundary_metadata(),
            "recent_changes": recent_changes,
        }

    def update_workbench_settings(self, db: Session, payload: dict[str, Any]) -> dict[str, Any]:
        row = SystemSettingsRecord(
            setting_key="default_profile",
            default_capacity=int(payload["default_capacity"]),
            default_acquisition_budget=float(payload["default_acquisition_budget"]),
            polling_interval_ms=int(payload["polling_interval_ms"]),
            reliability_warning_threshold=float(payload["reliability_warning_threshold"]),
            auto_refresh_jobs=bool(payload["auto_refresh_jobs"]),
            updated_by=str(payload["updated_by"]),
            note=str(payload.get("note", "")),
            updated_at=datetime.now(timezone.utc),
        )
        db.add(row)
        db.commit()
        return self.get_settings_view(db)

    def get_dashboard_summary(self, db: Session) -> dict[str, Any]:
        ds = DatasetService()
        gs = GraphService()
        ms = BaselineModelService()
        gnns = GNNService()
        grps = GroupAnalysisService()
        provs = ProvenanceService()
        rels = ReliabilityService()
        acqs = AcquisitionService()
        ups = GraphUpdateService()
        drifts = DriftService()
        invs = InvestigationService()

        ds_status = ds.get_status()
        gs_status = gs.get_status()
        ms_status = ms.get_status()
        gnn_status = gnns.get_status()
        grp_status = grps.get_status()
        prov_status = provs.get_status()
        rel_status = rels.get_status()
        acq_status = acqs.get_status()
        up_status = ups.get_status()
        drift_status = drifts.get_status()
        inv_status = invs.get_status()

        audit = (ds.get_audit_report() or {}).get("audit") or {}
        graph_stats = (gs.get_statistics() or {}).get("statistics") or {}
        baseline_eval = (ms.get_evaluation() or {}).get("report") or {}
        gnn_eval = (gnns.get_evaluation() or {}).get("report") or {}
        group_rep = (grps.get_report() or {}).get("report") or {}
        prov_rep = (provs.get_report() or {}).get("report") or {}
        rel_rep = (rels.get_report() or {}).get("report") or {}
        acq_rep = (acqs.get_report() or {}).get("report") or {}
        up_rep = (ups.get_report() or {}).get("report") or {}
        drift_rep = (drifts.get_report() or {}).get("report") or {}
        inv_rep = (invs.get_report() or {}).get("report") or {}

        readiness = {
            "dataset_processed": bool(ds_status.get("processed_available")),
            "graph_ready": bool(gs_status.get("graph_ready")),
            "baselines_ready": bool(ms_status.get("baselines_ready")),
            "gnn_ready": bool(gnn_status.get("gnn_ready")),
            "groups_ready": bool(grp_status.get("groups_ready")),
            "provenance_ready": bool(prov_status.get("provenance_ready")),
            "reliability_ready": bool(rel_status.get("reliability_ready")),
            "acquisition_ready": bool(acq_status.get("acquisition_ready")),
            "graph_updates_ready": bool(up_status.get("updates_ready")),
            "drift_ready": bool(drift_status.get("drift_ready")),
            "investigations_ready": bool(inv_status.get("investigations_ready")),
        }

        ds_metrics = audit.get("summary_metrics") or {}
        g_global = graph_stats.get("global_statistics") or {}

        # Extract headline baseline & GNN test metrics dynamically from saved reports
        baseline_models = baseline_eval.get("models") or []
        best_baseline = max(
            baseline_models,
            key=lambda m: float((m.get("test_metrics") or {}).get("pr_auc") or 0.0),
            default=None,
        )
        gnn_models = gnn_eval.get("models") or []
        best_gnn = max(
            gnn_models,
            key=lambda m: float((m.get("test_metrics") or {}).get("pr_auc") or 0.0),
            default=None,
        )

        grp_eval = group_rep.get("evaluation") or {}
        grp_sus = grp_eval.get("suspicious_summary") or {}
        grp_ctrl = grp_eval.get("control_summary") or {}
        rel_dist = rel_rep.get("summary") or {}
        rel_cal = rel_rep.get("calibration") or {}
        prov_active = prov_rep.get("active_scenario") or {}
        prov_ledger = prov_active.get("ledger_summary") or {}

        acq_strats = acq_rep.get("strategy_comparison") or []
        selective_rows = [
            row
            for row in acq_strats
            if row.get("strategy") == "selective_reliability_aware"
        ]
        top_acq = selective_rows[-1] if selective_rows else (acq_strats[-1] if acq_strats else {})

        upd_rows = up_rep.get("benchmark_rows") or []
        top_upd = upd_rows[-1] if upd_rows else {}

        drift_timeline = (drift_rep.get("drift_analysis") or {}).get("timeline") or []
        adwin_alerts = sum(
            1
            for t in drift_timeline
            if t.get("adwin_feature_alert") or t.get("adwin_structure_alert") or t.get("adwin_concept_alert")
        )
        cold_tiers = (drift_rep.get("cold_start_analysis") or {}).get("tier_summary") or []
        cold_total = sum(
            int(item.get("node_count") or 0)
            for item in cold_tiers
            if item.get("history_tier") != "established_history"
        )
        zero_total = sum(
            int(item.get("node_count") or 0)
            for item in cold_tiers
            if item.get("history_tier") == "zero_history"
        )
        inv_actions = inv_rep.get("action_counts") or {}

        return {
            "generated_at": datetime.now(timezone.utc),
            "pipeline_readiness": readiness,
            "dataset_summary": {
                "clean_transactions": ds_metrics.get("clean_transactions"),
                "clean_edges": ds_metrics.get("clean_edges"),
                "illicit_count": ds_metrics.get("illicit_count"),
                "licit_count": ds_metrics.get("licit_count"),
                "unknown_count": ds_metrics.get("unknown_count"),
                "timestep_min": ds_metrics.get("timestep_min"),
                "timestep_max": ds_metrics.get("timestep_max"),
            },
            "graph_summary": {
                "num_nodes": g_global.get("num_nodes"),
                "num_edges": g_global.get("num_edges"),
                "mean_degree": g_global.get("mean_degree"),
                "weakly_connected_components": g_global.get("weakly_connected_components"),
            },
            "model_summary": {
                "best_baseline_name": best_baseline.get("model_key") if best_baseline else None,
                "best_baseline_pr_auc": (best_baseline.get("test_metrics") or {}).get("pr_auc") if best_baseline else None,
                "best_gnn_name": best_gnn.get("model_key") if best_gnn else None,
                "best_gnn_pr_auc": (best_gnn.get("test_metrics") or {}).get("pr_auc") if best_gnn else None,
                "best_gnn_roc_auc": (best_gnn.get("test_metrics") or {}).get("roc_auc") if best_gnn else None,
            },
            "group_summary": {
                "suspicious_groups": grp_sus.get("group_count"),
                "control_groups": grp_ctrl.get("group_count"),
                "mean_suspicious_size": grp_sus.get("total_member_nodes")
                and grp_sus.get("group_count")
                and round(float(grp_sus["total_member_nodes"]) / float(grp_sus["group_count"]), 2),
                "labeled_illicit_purity": grp_sus.get("overall_labeled_illicit_purity"),
            },
            "provenance_summary": {
                "mechanism": prov_active.get("mechanism"),
                "missing_rate": prov_active.get("missing_rate"),
                "state_counts": prov_ledger.get("state_counts"),
            },
            "reliability_summary": {
                "mean_reliability": rel_dist.get("mean_reliability"),
                "mean_coverage": rel_dist.get("mean_coverage"),
                "ece": rel_cal.get("ece"),
                "high_risk_low_reliability_count": (rel_dist.get("quadrant_counts") or {}).get(
                    "high_risk_low_reliability"
                ),
            },
            "acquisition_summary": {
                "budget_tested": top_acq.get("budget"),
                "selective_gain": top_acq.get("cumulative_reliability_gain"),
                "selective_hr_lr_reduction": top_acq.get("hr_lr_reduction"),
            },
            "graph_update_summary": {
                "latest_speedup_ratio": top_upd.get("speedup_ratio"),
                "max_abs_diff_vs_full": top_upd.get("max_abs_diff_vs_full"),
            },
            "drift_summary": {
                "adwin_drift_timesteps": adwin_alerts if drift_timeline else None,
                "cold_start_nodes": cold_total if cold_tiers else None,
                "zero_history_nodes": zero_total if cold_tiers else None,
            },
            "investigation_summary": {
                "total_cases": inv_rep.get("total_cases"),
                "exposure_supported": inv_rep.get("exposure_supported"),
                "action_counts": inv_actions,
            },
            "persistence_counts": {
                "dataset_ingestion_runs": _safe_count(db, DatasetIngestionRun),
                "acquisition_runs": _safe_count(db, AcquisitionRun),
                "acquisition_events": _safe_count(db, AcquisitionEventRecord),
                "graph_update_runs": _safe_count(db, GraphUpdateRun),
                "graph_update_outcomes": _safe_count(db, GraphUpdateOutcomeRecord),
                "investigation_feedback": _safe_count(db, InvestigationFeedbackRecord),
                "background_jobs": _safe_count(db, BackgroundJobRecord),
                "settings_audit_entries": _safe_count(db, SystemSettingsRecord),
            },
            "data_boundaries": build_data_boundary_metadata(),
        }

    def get_transaction_dossier(self, tx_id: int) -> dict[str, Any]:
        warnings: list[str] = []
        data_origins: dict[str, str] = {}

        # 1. Dataset base record
        record: dict[str, Any] | None = None
        try:
            ds_res = DatasetService().search_transactions(tx_id=tx_id, limit=1, offset=0)
            items = ds_res.get("items") or []
            if items:
                record = items[0]
                data_origins["record"] = "actual_elliptic_dataset"
        except Exception as exc:
            warnings.append(f"Dataset record lookup unavailable: {exc}")

        if record is None:
            return {
                "tx_id": tx_id,
                "found": False,
                "warnings": warnings,
                "data_origins": data_origins,
            }

        # 2. GNN & Baseline prediction breakdown
        gnn_preds: list[dict[str, Any]] = []
        baseline_preds: list[dict[str, Any]] = []
        try:
            pred_detail = GNNService().predict_transaction(tx_id=tx_id)
            gnn_preds = list(pred_detail.get("gnn_predictions") or [])
            baseline_preds = list(pred_detail.get("baseline_predictions") or [])
            if gnn_preds:
                data_origins["gnn_predictions"] = "model_prediction_actual_graph"
            if baseline_preds:
                data_origins["baseline_predictions"] = "model_prediction_actual_features"
        except Exception as exc:
            warnings.append(f"Model prediction lookup unavailable: {exc}")

        # 3. Evidence reliability (Phase 7)
        reliability: dict[str, Any] | None = None
        try:
            reliability = ReliabilityService().get_transaction_detail(tx_id=tx_id)
            data_origins["reliability"] = "controlled_observability_reliability"
        except Exception as exc:
            warnings.append(f"Reliability lookup unavailable: {exc}")

        # 4. Cold-start / drift membership (Phase 10)
        cold_start_drift: dict[str, Any] | None = None
        try:
            cs_res = DriftService().list_cold_start(tx_id=tx_id, limit=1, offset=0)
            cs_items = cs_res.get("items") or []
            if cs_items:
                cold_start_drift = cs_items[0]
                data_origins["cold_start_drift"] = "actual_temporal_structural_context"
        except Exception as exc:
            warnings.append(f"Cold-start status unavailable: {exc}")

        # 5. Investigation priority case (Phase 11)
        inv_case: dict[str, Any] | None = None
        try:
            inv_res = InvestigationService().list_cases(tx_id=tx_id, limit=1, offset=0)
            inv_items = inv_res.get("items") or []
            if inv_items:
                inv_case = inv_items[0]
                data_origins["investigation_case"] = "decision_support_priority_ranking"
        except Exception as exc:
            warnings.append(f"Investigation queue lookup unavailable: {exc}")

        return {
            "tx_id": tx_id,
            "found": True,
            "record": record,
            "gnn_predictions": gnn_preds,
            "baseline_predictions": baseline_preds,
            "reliability": reliability,
            "cold_start_drift": cold_start_drift,
            "investigation_case": inv_case,
            "data_origins": data_origins,
            "warnings": warnings,
        }
