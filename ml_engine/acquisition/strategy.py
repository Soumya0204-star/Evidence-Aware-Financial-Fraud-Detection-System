"""Label-free candidate scoring, cost modeling, strategies, and evidence verification."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

AcquisitionStrategyName = Literal[
    "selective_reliability_aware",
    "highest_risk_region",
    "fixed_priority",
    "random",
]

FormulationName = Literal[
    "submodular_ratio",
    "cost_normalized_ratio",
    "lagrangian_penalized",
    "reliability_only_ratio",
]

DEFAULT_COST_BY_STATE: dict[str, float] = {
    "delayed": 0.95,
    "unverified": 1.20,
    "missing": 2.50,
}


@dataclass(frozen=True, slots=True)
class UtilityWeights:
    urgency: float = 0.35
    coverage: float = 0.25
    stability: float = 0.20
    calibration: float = 0.10
    group: float = 0.10


def compute_candidate_features_and_utilities(
    ledger_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
    decision_threshold: float,
    suspicious_group_by_tx: dict[int, list[str]] | None = None,
    cost_by_state: dict[str, float] | None = None,
    weights: UtilityWeights | None = None,
    max_candidates: int = 6000,
    split_filter: str | None = None,
) -> pd.DataFrame:
    """Identify candidate missing/delayed/unverified edges and score label-free utility E[ΔQ(a)] and cost C(a).

    Strictly uses ONLY:
    - Public provenance ledger states (observed/missing/delayed/unverified) — never test labels or reference edge payloads.
    - Phase 7 reliability features (fraud_probability, evidence_reliability_score, coverage, stability, prob_range).
    - Optional Phase 5 suspicious group IDs affecting endpoint regions.
    """
    cost_map = cost_by_state or DEFAULT_COST_BY_STATE
    w = weights or UtilityWeights()
    group_map = suspicious_group_by_tx or {}

    state_col = "provenance_state" if "provenance_state" in ledger_df.columns else "state"
    cand_df = ledger_df[ledger_df[state_col] != "observed"].copy()
    if split_filter and "split" in cand_df.columns:
        cand_df = cand_df[cand_df["split"] == split_filter].copy()

    if len(cand_df) == 0:
        return pd.DataFrame()

    # Pre-index Phase 7 metrics strictly WITHOUT y_true / true_label
    rel_lookup = reliability_df.set_index("tx_id")
    src_arr = cand_df["src_tx_id"].to_numpy(dtype=np.int64)
    dst_arr = cand_df["dst_tx_id"].to_numpy(dtype=np.int64)

    def _col_pair(col_name: str, default: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        s = rel_lookup[col_name] if col_name in rel_lookup.columns else None
        if s is None:
            n = len(src_arr)
            return np.full(n, default), np.full(n, default)
        return (
            s.reindex(src_arr).fillna(default).to_numpy(dtype=np.float64),
            s.reindex(dst_arr).fillna(default).to_numpy(dtype=np.float64),
        )

    p_src, p_dst = _col_pair("fraud_probability", 0.0)
    r_src, r_dst = _col_pair("evidence_reliability_score", 1.0)
    c1_src, c1_dst = _col_pair("coverage_1hop", 1.0)
    range_src, range_dst = _col_pair("prob_range", 0.0)
    flip_src, flip_dst = _col_pair("perturbation_flip_rate", 0.0)
    obs_src, obs_dst = _col_pair("observed_incident_edges", 0.0)
    miss_src, miss_dst = _col_pair("missing_incident_edges", 0.0)
    del_src, del_dst = _col_pair("delayed_incident_edges", 0.0)
    unv_src, unv_dst = _col_pair("unverified_incident_edges", 0.0)

    slots_src = np.maximum(1.0, obs_src + miss_src + del_src + unv_src)
    slots_dst = np.maximum(1.0, obs_dst + miss_dst + del_dst + unv_dst)

    # 1. Risk-Uncertainty Urgency U(a): targets High Risk / Low Reliability endpoints
    urg_src = p_src * (1.0 - r_src)
    urg_dst = p_dst * (1.0 - r_dst)
    urgency = np.maximum(urg_src, urg_dst) + 0.35 * np.minimum(urg_src, urg_dst)

    # 2. Expected Coverage Lift ΔC(a): fractional gain in 1-hop observed ratio at u, v
    delta_cov = 0.5 * ((1.0 / slots_src) * (1.0 - 0.5 * c1_src) + (1.0 / slots_dst) * (1.0 - 0.5 * c1_dst))
    delta_cov = np.clip(delta_cov * 2.0, 0.0, 1.0)

    # 3. Expected Stability & Decision Flip Resolution ΔS(a)
    boundary_src = np.exp(-(((p_src - decision_threshold) / 0.25) ** 2))
    boundary_dst = np.exp(-(((p_dst - decision_threshold) / 0.25) ** 2))
    instab_src = np.clip(range_src + 0.5 * flip_src, 0.0, 1.0)
    instab_dst = np.clip(range_dst + 0.5 * flip_dst, 0.0, 1.0)
    delta_stab = np.clip(
        0.5 * (instab_src * (0.5 + 0.5 * boundary_src) + instab_dst * (0.5 + 0.5 * boundary_dst))
        + np.where((obs_src == 0) | (obs_dst == 0), 0.25, 0.0),
        0.0,
        1.0,
    )

    # 4. Label-Free Expected Calibration / Boundary Clarity Gain ΔCal(a)
    # Highest near uncertain thresholds with low structural coverage
    delta_cal = np.clip(
        0.5 * (boundary_src * (1.0 - c1_src) + boundary_dst * (1.0 - c1_dst)),
        0.0,
        1.0,
    )

    # 5. Suspicious Group Region Impact ΔG(a)
    affected_groups: list[str] = []
    group_bonus = np.zeros(len(cand_df), dtype=np.float64)
    for idx, (s_id, d_id) in enumerate(zip(src_arr.tolist(), dst_arr.tolist())):
        g_set = sorted(set(group_map.get(s_id, [])) | set(group_map.get(d_id, [])))
        affected_groups.append(",".join(g_set) if g_set else "")
        bridge_bonus = 0.25 if (obs_src[idx] == 0 or obs_dst[idx] == 0) else 0.0
        group_bonus[idx] = min(1.0, (0.75 if g_set else 0.0) + bridge_bonus)

    expected_delta_q = (
        w.urgency * urgency
        + w.coverage * delta_cov
        + w.stability * delta_stab
        + w.calibration * delta_cal
        + w.group * group_bonus
    )

    states = cand_df[state_col].astype(str).tolist()
    base_costs = np.array([cost_map.get(st, 2.0) for st in states], dtype=np.float64)
    # Slight verification surcharge when cross-group / blind spot requires deep reconciliation
    total_cost = np.round(base_costs + np.where(group_bonus >= 0.75, 0.15, 0.0), 4)

    max_risk = np.maximum(p_src, p_dst)
    min_rel = np.minimum(r_src, r_dst)
    ratio_score = expected_delta_q / np.maximum(0.1, total_cost)
    lagrangian_score = expected_delta_q - 0.08 * total_cost
    rel_only_score = (0.55 * delta_cov + 0.45 * delta_stab) / np.maximum(0.1, total_cost)

    reasons: list[str] = []
    for i in range(len(cand_df)):
        parts = [f"state={states[i]} (cost={total_cost[i]:.2f})"]
        parts.append(f"max_p={max_risk[i]:.2f}, min_R={min_rel[i]:.2f}")
        if affected_groups[i]:
            parts.append(f"touches_group={affected_groups[i]}")
        if obs_src[i] == 0 or obs_dst[i] == 0:
            parts.append("restores_isolated_node")
        reasons.append("; ".join(parts))

    out = pd.DataFrame(
        {
            "edge_id": cand_df["edge_id"].astype(str).to_numpy(),
            "src_tx_id": src_arr,
            "dst_tx_id": dst_arr,
            "timestep": cand_df["timestep"].to_numpy(dtype=np.int64),
            "split": cand_df["split"].astype(str).to_numpy(),
            "provenance_state": states,
            "affected_groups": affected_groups,
            "src_fraud_prob": np.round(p_src, 4),
            "dst_fraud_prob": np.round(p_dst, 4),
            "max_endpoint_risk": np.round(max_risk, 4),
            "min_endpoint_reliability": np.round(min_rel, 4),
            "urgency_score": np.round(urgency, 5),
            "expected_coverage_gain": np.round(delta_cov, 5),
            "expected_stability_gain": np.round(delta_stab, 5),
            "expected_calibration_gain": np.round(delta_cal, 5),
            "group_impact_score": np.round(group_bonus, 5),
            "expected_delta_q": np.round(expected_delta_q, 5),
            "retrieval_cost": total_cost,
            "utility_per_cost": np.round(ratio_score, 5),
            "lagrangian_utility": np.round(lagrangian_score, 5),
            "reliability_only_ratio": np.round(rel_only_score, 5),
            "selection_reason": reasons,
        }
    )

    if len(out) > max_candidates:
        # Preserve top utility candidates plus stratified high-risk & random sample so comparisons have rich pool
        top_u = out.nlargest(max_candidates // 2, "utility_per_cost")
        top_r = out.nlargest(max_candidates // 4, "max_endpoint_risk")
        rem = out.drop(index=top_u.index.union(top_r.index))
        rand_take = rem.sample(
            n=min(max_candidates - len(top_u.index.union(top_r.index)), len(rem)),
            random_state=42,
        )
        out = pd.concat(
            [out.loc[top_u.index.union(top_r.index)], rand_take],
            ignore_index=True,
        ).drop_duplicates(subset=["edge_id"])

    return out.sort_values("utility_per_cost", ascending=False).reset_index(drop=True)


def select_candidates_under_budget(
    candidates_df: pd.DataFrame,
    strategy: AcquisitionStrategyName,
    budget: float,
    formulation: FormulationName = "submodular_ratio",
    submodular_decay: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
    """Select an ordered list of acquisition actions under a strict cost budget."""
    if len(candidates_df) == 0 or budget <= 0.0:
        return candidates_df.iloc[0:0].copy()

    df = candidates_df.copy()
    if strategy == "random":
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    elif strategy == "fixed_priority":
        priority_rank = {"unverified": 0, "delayed": 1, "missing": 2}
        df["_prio"] = df["provenance_state"].map(priority_rank).fillna(3)
        df = df.sort_values(["_prio", "timestep", "edge_id"], ascending=[True, False, True]).reset_index(drop=True)
    elif strategy == "highest_risk_region":
        df = df.sort_values(
            ["max_endpoint_risk", "expected_delta_q"], ascending=[False, False]
        ).reset_index(drop=True)
    elif strategy == "selective_reliability_aware":
        if formulation == "cost_normalized_ratio":
            df = df.sort_values("utility_per_cost", ascending=False).reset_index(drop=True)
        elif formulation == "lagrangian_penalized":
            df = df.sort_values("lagrangian_utility", ascending=False).reset_index(drop=True)
        elif formulation == "reliability_only_ratio":
            df = df.sort_values("reliability_only_ratio", ascending=False).reset_index(drop=True)
        else:
            # Submodular greedy selection with diminishing returns per endpoint node
            # Operate over top-ranked candidate pool (e.g., top 2000 by base ratio) for speed
            pool = df.sort_values("utility_per_cost", ascending=False).head(min(2500, len(df))).copy()
            records = pool.to_dict(orient="records")
            endpoint_hits: dict[int, int] = {}
            chosen_rows: list[dict[str, Any]] = []
            remaining = list(range(len(records)))
            spent = 0.0

            while remaining:
                best_pos = -1
                best_score = -1e18
                # Evaluate top window of remaining items for fast greedy step
                scan_limit = min(len(remaining), 250)
                for pos in range(scan_limit):
                    r_idx = remaining[pos]
                    rec = records[r_idx]
                    cost = float(rec["retrieval_cost"])
                    if spent + cost > budget:
                        continue
                    hits = endpoint_hits.get(int(rec["src_tx_id"]), 0) + endpoint_hits.get(
                        int(rec["dst_tx_id"]), 0
                    )
                    adj_score = float(rec["utility_per_cost"]) * np.exp(-submodular_decay * hits)
                    if adj_score > best_score:
                        best_score = adj_score
                        best_pos = pos
                if best_pos < 0:
                    # Try all remaining if head had no affordable edge
                    for pos in range(scan_limit, len(remaining)):
                        r_idx = remaining[pos]
                        rec = records[r_idx]
                        cost = float(rec["retrieval_cost"])
                        if spent + cost <= budget:
                            best_pos = pos
                            break
                    if best_pos < 0:
                        break
                picked_idx = remaining.pop(best_pos)
                picked = records[picked_idx]
                spent += float(picked["retrieval_cost"])
                s_id = int(picked["src_tx_id"])
                d_id = int(picked["dst_tx_id"])
                endpoint_hits[s_id] = endpoint_hits.get(s_id, 0) + 1
                endpoint_hits[d_id] = endpoint_hits.get(d_id, 0) + 1
                chosen_rows.append(picked)

            return pd.DataFrame(chosen_rows) if chosen_rows else df.iloc[0:0].copy()
    else:
        raise ValueError(f"Unsupported acquisition strategy: {strategy}")

    # Linear greedy budget sweep for deterministic ranking strategies
    selected_indices: list[int] = []
    spent = 0.0
    costs = df["retrieval_cost"].to_numpy(dtype=np.float64)
    for i, c in enumerate(costs.tolist()):
        if spent + c <= budget:
            selected_indices.append(i)
            spent += c
        if budget - spent < 0.90:
            break
    return df.iloc[selected_indices].reset_index(drop=True)


def verify_retrieved_evidence_record(
    oracle_record: dict[str, Any] | None,
    pass_rate: float = 0.96,
    rng: np.random.Generator | None = None,
) -> tuple[bool, str]:
    """Simulate strict provenance verification gate before admitting retrieved edges into G_obs.

    Verifies:
    1. Record exists in the external oracle snapshot.
    2. Required transaction endpoints and causality metadata are valid.
    3. Verification check succeeds (stochastically rejects ~4% simulated unconfirmed records).
    """
    if oracle_record is None:
        return False, "Rejected: edge record absent from external reference source."

    src_tx = oracle_record.get("src_tx_id")
    dst_tx = oracle_record.get("dst_tx_id")
    ts = oracle_record.get("timestep")
    if src_tx is None or dst_tx is None or ts is None or int(src_tx) == int(dst_tx):
        return False, "Rejected: failed endpoint integrity or self-loop schema validation."

    local_rng = rng or np.random.default_rng(42)
    if float(local_rng.random()) > pass_rate:
        return False, "Rejected: failed simulated cryptographic/counterparty verification check."

    return True, "Verified: source provenance confirmed and admitted into ObservedGraphView."
