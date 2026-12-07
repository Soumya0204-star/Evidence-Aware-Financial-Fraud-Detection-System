"""Transparent evidence-aware case prioritisation, ranking metrics, and exposure checks."""

import math
from typing import Any

import numpy as np
import pandas as pd

DECISION_SUPPORT_DISCLAIMER = (
    "DECISION-SUPPORT NOTICE: This prioritisation queue ranks suspicious cases solely to assist "
    "human analysts under limited review capacity. Model risk scores and heuristic priority "
    "scores are NOT proof of fraud or grounds for automatic enforcement. Unverified predictions "
    "with low evidence reliability require additional evidence acquisition or human corroboration."
)

EXPOSURE_AVAILABILITY_NOTE = (
    "The Elliptic dataset provides 165 anonymized node features without explicit currency amounts "
    "or monetary exposure fields (`exposure_supported = False`). Financial exposure is omitted "
    "(weight = 0.0) rather than fabricated from anonymized features; exposure ranking activates "
    "only when verified transaction amount data is explicitly provided."
)


def compute_ranking_metrics_at_k(
    y_true: np.ndarray,
    ordered_indices: np.ndarray,
    reliability: np.ndarray,
    improvable_flag: np.ndarray,
    k: int,
) -> dict[str, Any]:
    """Compute Precision@K, Recall@K, NDCG@K, MAP@K, and evidence quality metrics at capacity K."""
    n = int(len(y_true))
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return {
            "k": int(k),
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "map_at_k": 0.0,
            "illicit_hits_at_k": 0,
            "mean_reliability_at_k": 0.0,
            "well_evidenced_share_at_k": 0.0,
            "evidence_improvable_share_at_k": 0.0,
        }

    top_idx = ordered_indices[:k_eff]
    rels = y_true[top_idx].astype(np.float64)
    total_pos = int(np.sum(y_true == 1))
    hits = int(np.sum(rels == 1.0))

    precision_k = float(hits / k_eff)
    recall_k = float(hits / total_pos) if total_pos > 0 else 0.0

    # DCG@K and IDCG@K
    discounts = np.array([1.0 / math.log2(rank + 2) for rank in range(k_eff)], dtype=np.float64)
    dcg = float(np.sum(rels * discounts))
    ideal_hits = min(total_pos, k_eff)
    idcg = float(np.sum(discounts[:ideal_hits])) if ideal_hits > 0 else 1.0
    ndcg_k = dcg / max(idcg, 1e-9)

    # MAP@K
    ap_sum = 0.0
    running_hits = 0
    for rank, rel in enumerate(rels.tolist(), start=1):
        if rel == 1.0:
            running_hits += 1
            ap_sum += running_hits / rank
    map_k = ap_sum / max(1, min(total_pos, k_eff))

    top_rel = reliability[top_idx]
    top_imp = improvable_flag[top_idx]

    return {
        "k": int(k),
        "precision_at_k": round(precision_k, 4),
        "recall_at_k": round(recall_k, 4),
        "ndcg_at_k": round(ndcg_k, 4),
        "map_at_k": round(map_k, 4),
        "illicit_hits_at_k": hits,
        "mean_reliability_at_k": round(float(np.mean(top_rel)), 4),
        "well_evidenced_share_at_k": round(float(np.mean(top_rel >= 0.65)), 4),
        "evidence_improvable_share_at_k": round(float(np.mean(top_imp)), 4),
    }


def build_investigation_cases(
    reliability_df: pd.DataFrame,
    candidates_df: pd.DataFrame | None = None,
    suspicious_group_by_tx: dict[int, list[str]] | None = None,
    exposure_by_tx: dict[int, float] | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Compute transparent, decomposed case priority queue keeping risk & reliability separate.

    Returns (cases_df, exposure_supported). Financial exposure is only integrated if
    `exposure_by_tx` is explicitly provided and non-empty.
    """
    w = weights or {
        "base_risk": 0.50,
        "evidenced_risk": 0.20,
        "improvable_uncertainty": 0.20,
        "group_context": 0.10,
    }
    group_map = suspicious_group_by_tx or {}
    df = reliability_df.copy()
    tx_arr = df["tx_id"].to_numpy(dtype=np.int64)

    # 1. Per-node acquisition benefit potential A_i from Phase 8 candidates (strictly label-free)
    acq_gain_by_tx: dict[int, float] = {}
    if candidates_df is not None and len(candidates_df) > 0:
        for row in candidates_df[["src_tx_id", "dst_tx_id", "expected_delta_q"]].to_dict(orient="records"):
            q_val = float(row["expected_delta_q"])
            for endpoint in (int(row["src_tx_id"]), int(row["dst_tx_id"])):
                if q_val > acq_gain_by_tx.get(endpoint, 0.0):
                    acq_gain_by_tx[endpoint] = q_val

    acq_pot = np.array([acq_gain_by_tx.get(int(tx), 0.0) for tx in tx_arr], dtype=np.float64)
    # Normalize acquisition benefit smoothly to [0, 1] relative to max candidate gain
    max_acq = max(float(np.max(acq_pot)) if acq_pot.size > 0 else 1.0, 1e-6)
    norm_acq = np.clip(acq_pot / max_acq, 0.0, 1.0)

    # Also treat any transaction with non-observed incident edges & low coverage as evidence-improvable
    non_obs_edges = (
        df["missing_incident_edges"].to_numpy(dtype=np.int64)
        + df["delayed_incident_edges"].to_numpy(dtype=np.int64)
        + df["unverified_incident_edges"].to_numpy(dtype=np.int64)
    )
    can_improve = (non_obs_edges > 0) & (df["coverage_score"].to_numpy() < 0.90)
    # Ensure nodes with unranked pending edges still retain heuristic improvement signal
    norm_acq = np.where((norm_acq == 0.0) & can_improve, 0.35, norm_acq)

    # 2. Suspicious group structural context (Phase 5)
    group_ids_col: list[str] = []
    group_bonus = np.zeros(len(df), dtype=np.float64)
    for idx, tx in enumerate(tx_arr.tolist()):
        g_list = sorted(set(group_map.get(tx, [])))
        group_ids_col.append(",".join(g_list) if g_list else "")
        if g_list:
            group_bonus[idx] = 1.0

    # 3. Optional supported financial exposure (ONLY when explicitly provided)
    exposure_supported = bool(exposure_by_tx and len(exposure_by_tx) > 0)
    if exposure_supported:
        raw_exp = np.array(
            [float(exposure_by_tx.get(int(tx), 0.0)) for tx in tx_arr],  # type: ignore[union-attr]
            dtype=np.float64,
        )
        max_log_exp = max(float(np.max(np.log1p(np.maximum(0.0, raw_exp)))), 1e-6)
        norm_exp = np.log1p(np.maximum(0.0, raw_exp)) / max_log_exp
    else:
        raw_exp = np.full(len(df), np.nan, dtype=np.float64)
        norm_exp = np.zeros(len(df), dtype=np.float64)

    p = df["fraud_probability"].to_numpy(dtype=np.float64)
    r = df["evidence_reliability_score"].to_numpy(dtype=np.float64)
    cov = df["coverage_score"].to_numpy(dtype=np.float64)

    # Transparent linear/bilinear priority score (distinct from raw fraud_probability)
    priority_core = (
        w["base_risk"] * p
        + w["evidenced_risk"] * (p * r)
        + w["improvable_uncertainty"] * (p * (1.0 - r) * norm_acq)
        + w["group_context"] * group_bonus
    )
    if exposure_supported:
        priority_score = np.clip(0.85 * priority_core + 0.15 * norm_exp, 0.0, 1.0)
    else:
        priority_score = np.clip(priority_core, 0.0, 1.0)

    # Recommended triage action (decision-support workflow, never automatic accusation)
    rec_actions: list[str] = []
    priority_reasons: list[str] = []
    for i in range(len(df)):
        pi = float(p[i])
        ri = float(r[i])
        ai = float(norm_acq[i])
        covi = float(cov[i])
        n_miss = int(non_obs_edges[i])
        g_str = group_ids_col[i]

        if pi >= 0.50 and ri >= 0.65:
            action = "analyst_review_well_evidenced"
            action_txt = "Well-evidenced risk signal; prioritize human analyst corroboration."
        elif pi >= 0.50 and ri < 0.65 and n_miss > 0:
            action = "acquire_evidence_before_escalation"
            action_txt = (
                f"Elevated risk with low reliability (R={ri:.2f}, {n_miss} non-observed link(s)); "
                "acquire verifying evidence before escalation."
            )
        elif pi >= 0.50:
            action = "cautious_review_sparse_context"
            action_txt = "Elevated score under sparse graph context; prediction is uncertain (not proof of fraud)."
        elif ai >= 0.35 and n_miss > 0:
            action = "monitor_incomplete_evidence"
            action_txt = "Moderate/low score but incomplete local provenance could shift risk."
        else:
            action = "routine_monitoring"
            action_txt = "Low model risk with adequate observed context."

        reason_parts = [
            f"Risk p={pi:.2f}, Reliability R={ri:.2f}, Completeness={covi:.0%}",
            action_txt,
        ]
        if g_str:
            reason_parts.append(f"Suspicious group context: {g_str}")
        if exposure_supported and not np.isnan(raw_exp[i]):
            reason_parts.append(f"Reported exposure={raw_exp[i]:,.2f}")

        rec_actions.append(action)
        priority_reasons.append(" | ".join(reason_parts))

    out = pd.DataFrame(
        {
            "case_id": [f"case_{int(tx)}" for tx in tx_arr.tolist()],
            "tx_id": tx_arr,
            "timestep": df["timestep"].to_numpy(dtype=np.int64),
            "split": df["split"].astype(str).to_numpy(),
            "y_true": df["y_true"].to_numpy(dtype=np.int64) if "y_true" in df.columns else -1,
            "true_label": df["true_label"].astype(str).to_numpy() if "true_label" in df.columns else "unknown",
            "fraud_probability": np.round(p, 6),
            "evidence_reliability_score": np.round(r, 6),
            "evidence_completeness": np.round(cov, 6),
            "evidence_improvement_potential": np.round(norm_acq, 4),
            "non_observed_incident_edges": non_obs_edges,
            "suspicious_groups": group_ids_col,
            "exposure_supported": exposure_supported,
            "financial_exposure": raw_exp if exposure_supported else None,
            "priority_score": np.round(priority_score, 6),
            "recommended_action": rec_actions,
            "priority_reason": priority_reasons,
        }
    )
    out = out.sort_values(["priority_score", "fraud_probability"], ascending=[False, False]).reset_index(drop=True)
    out["priority_rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out, exposure_supported


def evaluate_prioritisation_vs_baselines(
    cases_df: pd.DataFrame,
    capacities: list[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Evidence-Aware Ranking vs Fraud-Score-Only Ranking across analyst capacities K."""
    test_labeled = cases_df[(cases_df["split"] == "test") & (cases_df["y_true"] >= 0)].reset_index(drop=True)
    if len(test_labeled) == 0:
        return {"test_labeled_count": 0, "rows": []}

    y_true = test_labeled["y_true"].to_numpy(dtype=np.int64)
    rel = test_labeled["evidence_reliability_score"].to_numpy(dtype=np.float64)
    imp = (test_labeled["evidence_improvement_potential"].to_numpy(dtype=np.float64) > 0.20) & (
        rel < 0.65
    )

    order_ev = np.argsort(-test_labeled["priority_score"].to_numpy(dtype=np.float64), kind="mergesort")
    order_risk = np.argsort(-test_labeled["fraud_probability"].to_numpy(dtype=np.float64), kind="mergesort")
    rng = np.random.default_rng(seed)
    order_rand = rng.permutation(len(test_labeled))

    rows: list[dict[str, Any]] = []
    for k in capacities:
        for ranker_name, order in (
            ("evidence_aware_priority", order_ev),
            ("fraud_score_only", order_risk),
            ("random_capacity", order_rand),
        ):
            m = compute_ranking_metrics_at_k(y_true, order, rel, imp, k=k)
            rows.append({"ranker": ranker_name, **m})

    return {
        "test_labeled_count": int(len(test_labeled)),
        "test_illicit_count": int(np.sum(y_true == 1)),
        "rows": rows,
    }
