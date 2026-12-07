"""Cold-start fraud assessment without fabricating history, distinguishing sparsity from low risk."""

from typing import Any

import numpy as np
import pandas as pd
from torch_geometric.data import Data

from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.reliability.calibration import compute_calibration_metrics

COLD_START_LIMITATION_NOTE = (
    "All cold-start assessments use ONLY observed node features and verified observed links "
    "(<=1 observed edge for zero/low-history tiers). Synthetic transaction histories, synthetic "
    "edges, or imputed user tenures are NEVER generated. Predictions with low Evidence Availability "
    "are flagged as evidence-bounded rather than misclassified as confirmed low fraud risk."
)


def classify_cold_start_nodes(
    observed_data: Data,
    reliability_df: pd.DataFrame | None = None,
    cold_start_max_degree: int = 1,
) -> pd.DataFrame:
    """Identify zero-history and low-history nodes strictly from observed graph structure."""
    num_nodes = int(observed_data.num_nodes)
    tx_ids = observed_data.tx_id.numpy().astype(np.int64)
    timesteps = observed_data.timestep.numpy().astype(np.int64)
    y_np = observed_data.y.numpy().astype(np.int64)
    splits = np.where(
        observed_data.train_mask.numpy().astype(bool),
        "train",
        np.where(observed_data.val_mask.numpy().astype(bool), "val", "test"),
    )

    edge_np = observed_data.edge_index.numpy()
    in_deg = np.zeros(num_nodes, dtype=np.int64)
    out_deg = np.zeros(num_nodes, dtype=np.int64)
    if edge_np.shape[1] > 0:
        out_deg = np.bincount(edge_np[0], minlength=num_nodes)
        in_deg = np.bincount(edge_np[1], minlength=num_nodes)
    tot_deg = in_deg + out_deg

    # Evidence Availability Score A_i in [0, 1] reflecting observable graph context ONLY
    # Zero edges -> 0.15 (self attributes only); 1 edge -> 0.45; 2+ edges -> scaled up to 1.0
    base_avail = np.where(
        tot_deg == 0,
        0.15,
        np.where(tot_deg <= cold_start_max_degree, 0.45, np.minimum(1.0, 0.55 + 0.15 * (tot_deg - 1))),
    )
    if reliability_df is not None and len(reliability_df) > 0:
        rel_map = reliability_df.set_index("tx_id")
        cov_arr = rel_map["coverage_score"].reindex(tx_ids).fillna(1.0).to_numpy(dtype=np.float64)
        rel_arr = rel_map["evidence_reliability_score"].reindex(tx_ids).fillna(0.5).to_numpy(dtype=np.float64)
        evidence_avail = np.round(np.clip(base_avail * (0.5 + 0.5 * cov_arr), 0.0, 1.0), 4)
    else:
        evidence_avail = np.round(base_avail, 4)
        rel_arr = evidence_avail.copy()

    history_tier = np.where(
        tot_deg == 0,
        "zero_history",
        np.where(tot_deg <= cold_start_max_degree, "low_history", "established"),
    )
    is_cold_start = tot_deg <= cold_start_max_degree

    return pd.DataFrame(
        {
            "tx_id": tx_ids,
            "timestep": timesteps,
            "split": splits,
            "y_true": y_np,
            "observed_in_degree": in_deg,
            "observed_out_degree": out_deg,
            "observed_degree": tot_deg,
            "history_tier": history_tier,
            "is_cold_start": is_cold_start,
            "evidence_availability_score": evidence_avail,
            "evidence_reliability_score": np.round(rel_arr, 4),
        }
    )


def evaluate_cold_start_models(
    cold_df: pd.DataFrame,
    probs_gat: np.ndarray,
    probs_sage: np.ndarray,
    probs_xgb: np.ndarray | None,
    gat_threshold: float,
    sage_threshold: float,
    xgb_threshold: float = 0.50,
) -> dict[str, Any]:
    """Build evidence-bounded cold-start assessor and compare models across history tiers on test split."""
    df = cold_df.copy()
    df["prob_gat"] = np.round(probs_gat, 6)
    df["prob_graphsage"] = np.round(probs_sage, 6)
    df["prob_xgboost"] = (
        np.round(probs_xgb, 6) if probs_xgb is not None else np.round(probs_sage, 6)
    )

    # Cold-Start Evidence-Bounded Assessor:
    # Weights feature-driven tabular predictions more heavily when graph history is sparse (<= 1 edge)
    # because GNN message passing has zero/minimal verified neighbor signal; preserves risk vs availability separation.
    deg = df["observed_degree"].to_numpy()
    alpha_tab = np.where(deg == 0, 0.80, np.where(deg == 1, 0.60, 0.25))
    cs_prob = alpha_tab * df["prob_xgboost"].to_numpy() + (1.0 - alpha_tab) * df["prob_gat"].to_numpy()
    cs_thr = 0.50 if probs_xgb is not None else gat_threshold
    df["prob_cold_start_hybrid"] = np.round(cs_prob, 6)

    # Explicit semantic decision status separating Low Risk from Low Evidence Availability
    avail = df["evidence_availability_score"].to_numpy()
    pred_high = cs_prob >= cs_thr
    assessment_status = np.where(
        pred_high & (avail >= 0.55),
        "high_risk_evidenced",
        np.where(
            pred_high & (avail < 0.55),
            "high_risk_low_evidence",
            np.where(~pred_high & (avail < 0.55), "inconclusive_low_evidence", "low_risk_evidenced"),
        ),
    )
    df["assessment_status"] = assessment_status

    tiers = ("zero_history", "low_history", "established")
    tier_counts = {t: int((df["history_tier"] == t).sum()) for t in tiers}
    status_counts = {
        k: int(v) for k, v in df["assessment_status"].value_counts().to_dict().items()
    }

    # Evaluate separately on held-out labeled test nodes per history tier
    test_labeled = df[(df["split"] == "test") & (df["y_true"] >= 0)]
    model_specs = [
        ("gat", "GAT (Observed Graph)", "prob_gat", gat_threshold),
        ("graphsage", "GraphSAGE (Observed Graph)", "prob_graphsage", sage_threshold),
    ]
    if probs_xgb is not None:
        model_specs.append(("xgboost", "XGBoost (Tabular Feature-Only Baseline)", "prob_xgboost", xgb_threshold))
    model_specs.append(
        ("cold_start_hybrid", "Evidence-Bounded Cold-Start Assessor", "prob_cold_start_hybrid", cs_thr)
    )

    tier_evaluation: dict[str, dict[str, Any]] = {}
    for tier in tiers:
        sub = test_labeled[test_labeled["history_tier"] == tier]
        y_sub = sub["y_true"].to_numpy(dtype=np.int64)
        tier_entry: dict[str, Any] = {
            "test_labeled_count": int(len(sub)),
            "test_illicit_count": int(np.sum(y_sub == 1)),
            "mean_evidence_availability": round(float(sub["evidence_availability_score"].mean()), 4)
            if len(sub) > 0
            else 0.0,
            "models": {},
        }
        if len(sub) > 0:
            for m_key, m_label, col_name, thr in model_specs:
                p_sub = sub[col_name].to_numpy(dtype=np.float64)
                cm = compute_classification_metrics(y_sub, p_sub, threshold=thr)
                cal = compute_calibration_metrics(y_sub, p_sub, num_bins=10)
                tier_entry["models"][m_key] = {
                    "display_name": m_label,
                    "pr_auc": cm["pr_auc"],
                    "roc_auc": cm["roc_auc"],
                    "f1": cm["f1"],
                    "precision": cm["precision"],
                    "recall": cm["recall"],
                    "brier_score": cal["brier_score"],
                }
        tier_evaluation[tier] = tier_entry

    return {
        "scored_df": df,
        "summary": {
            "total_nodes": int(len(df)),
            "tier_counts": tier_counts,
            "cold_start_total": tier_counts["zero_history"] + tier_counts["low_history"],
            "cold_start_share_pct": round(
                (tier_counts["zero_history"] + tier_counts["low_history"]) / max(1, len(df)) * 100.0, 2
            ),
            "assessment_status_counts": status_counts,
            "limitation_note": COLD_START_LIMITATION_NOTE,
        },
        "tier_evaluation": tier_evaluation,
    }
