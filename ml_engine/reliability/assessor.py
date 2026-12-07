"""Core evidence reliability assessment, coverage, perturbation stability, and explanation drift."""

from collections import deque
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from ml_engine.models.gnn import GATFraudNet
from ml_engine.provenance.ledger import ObservedGraphView

# Canonical mathematical definitions exposed in reports and API metadata
RELIABILITY_MATHEMATICAL_DEFINITIONS: dict[str, str] = {
    "fraud_probability_p": (
        "p_i = sigmoid(f_GNN(X, G_obs)_i). Measures model-estimated illicit risk ONLY; "
        "explicitly decoupled from evidence reliability."
    ),
    "evidence_coverage_C": (
        "C_i = 0.70 * c1_i + 0.30 * c2_i, where c1_i = n_obs(i) / max(1, n_obs(i) + n_missing(i) + n_delayed(i) + n_unverified(i)) "
        "from public ledger slot states and c2_i is the mean c1 across observed 1-hop neighbors."
    ),
    "prediction_stability_S": (
        "Across K controlled alternative observations G^(k) (edge-dropout perturbations of G_obs at rate delta), "
        "S_i = max(0, 1 - (2.0 * sigma_i + 0.50 * range_i + 0.35 * flip_rate_i))."
    ),
    "structural_support_V": (
        "V_i = min(1.0, deg_obs(i) / 3.0), penalizing nodes forced into graph isolation by missing/unverified links "
        "where perturbation variance appears artificially zero."
    ),
    "composite_reliability_R": (
        "R_i = clip(w_C * C_i + w_S * S_i + w_V * V_i, 0, 1), default weights (0.45, 0.40, 0.15). "
        "High p_i with low R_i cleanly separates uncertain alerts from well-evidenced fraud alerts."
    ),
    "calibration_metrics": (
        "ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)| over B uniform bins; "
        "Brier = (1/N) * sum_i (p_i - y_i)^2 on labeled test transactions."
    ),
    "explanation_stability_J": (
        "Top-k neighbor Jaccard similarity J_k(i) = |TopK(G_obs) ∩ TopK(G_alt)| / |TopK(G_obs) ∪ TopK(G_alt)| "
        "computed from GAT attention / SAGE gradient neighbor attributions."
    ),
}


def compute_node_evidence_coverage(
    observed_view: ObservedGraphView,
) -> dict[str, np.ndarray]:
    """Compute per-node 1-hop/2-hop evidence coverage and incident state counts strictly from ObservedGraphView."""
    obs_data = observed_view.observed_data
    num_nodes = int(obs_data.num_nodes)
    tx_ids = obs_data.tx_id.numpy().astype(np.int64)
    tx_to_idx = {int(tx): idx for idx, tx in enumerate(tx_ids.tolist())}

    ledger = observed_view.public_ledger
    state_col = "provenance_state" if "provenance_state" in ledger.columns else "state"

    obs_inc = np.zeros(num_nodes, dtype=np.int64)
    missing_inc = np.zeros(num_nodes, dtype=np.int64)
    delayed_inc = np.zeros(num_nodes, dtype=np.int64)
    unverified_inc = np.zeros(num_nodes, dtype=np.int64)

    if len(ledger) > 0:
        src_idx = ledger["src_tx_id"].map(tx_to_idx).to_numpy(dtype=np.int64)
        dst_idx = ledger["dst_tx_id"].map(tx_to_idx).to_numpy(dtype=np.int64)
        states = ledger[state_col].astype(str).to_numpy()

        for state_val, target_arr in (
            ("observed", obs_inc),
            ("missing", missing_inc),
            ("delayed", delayed_inc),
            ("unverified", unverified_inc),
        ):
            mask = states == state_val
            if np.any(mask):
                target_arr += np.bincount(src_idx[mask], minlength=num_nodes)
                target_arr += np.bincount(dst_idx[mask], minlength=num_nodes)

    known_slots = obs_inc + missing_inc + delayed_inc + unverified_inc
    c1 = np.where(known_slots > 0, obs_inc / np.maximum(1, known_slots), 1.0)

    # 2-hop coverage across actual ObservedGraphView message-passing edges
    edge_np = obs_data.edge_index.numpy()
    if edge_np.shape[1] > 0:
        u = edge_np[0]
        v = edge_np[1]
        deg_obs = np.bincount(u, minlength=num_nodes) + np.bincount(v, minlength=num_nodes)
        nbr_sum = np.bincount(u, weights=c1[v], minlength=num_nodes) + np.bincount(
            v, weights=c1[u], minlength=num_nodes
        )
        c2 = np.where(deg_obs > 0, nbr_sum / np.maximum(1, deg_obs), c1)
    else:
        c2 = c1.copy()

    coverage = np.clip(0.70 * c1 + 0.30 * c2, 0.0, 1.0)
    structural_support = np.minimum(1.0, obs_inc.astype(np.float64) / 3.0)

    return {
        "observed_incident": obs_inc,
        "missing_incident": missing_inc,
        "delayed_incident": delayed_inc,
        "unverified_incident": unverified_inc,
        "known_slots": known_slots,
        "coverage_1hop": c1,
        "coverage_2hop": c2,
        "coverage": coverage,
        "structural_support": structural_support,
    }


def evaluate_perturbation_stability(
    observed_view: ObservedGraphView,
    x_norm: torch.Tensor,
    model: torch.nn.Module,
    threshold: float,
    bidirectional: bool = True,
    num_perturbations: int = 8,
    drop_rate: float = 0.20,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate K alternative observations by perturbing G_obs and measure prediction stability."""
    obs_data = observed_view.observed_data
    num_nodes = int(obs_data.num_nodes)
    obs_edges = obs_data.edge_index
    num_obs_edges = int(obs_edges.shape[1])

    with torch.no_grad():
        mp_base = (
            to_undirected(obs_edges, num_nodes=num_nodes)
            if bidirectional and num_obs_edges > 0
            else obs_edges
        )
        base_probs = torch.sigmoid(model(x_norm, mp_base)).cpu().numpy()

    if num_perturbations <= 0 or num_obs_edges == 0:
        zeros = np.zeros(num_nodes, dtype=np.float64)
        return {
            "fraud_prob": base_probs,
            "prob_std": zeros,
            "prob_range": zeros,
            "flip_rate": zeros,
            "stability": np.ones(num_nodes, dtype=np.float64),
        }

    rng = np.random.default_rng(seed)
    probs_runs = np.empty((num_perturbations, num_nodes), dtype=np.float64)
    keep_prob = max(0.05, 1.0 - float(drop_rate))

    with torch.no_grad():
        for k in range(num_perturbations):
            keep_mask = rng.random(num_obs_edges) < keep_prob
            if not np.any(keep_mask):
                alt_edges = torch.empty((2, 0), dtype=torch.long)
            else:
                idx_t = torch.from_numpy(np.nonzero(keep_mask)[0]).long()
                alt_edges = obs_edges[:, idx_t]
            mp_alt = (
                to_undirected(alt_edges, num_nodes=num_nodes)
                if bidirectional and alt_edges.shape[1] > 0
                else alt_edges
            )
            probs_runs[k] = torch.sigmoid(model(x_norm, mp_alt)).cpu().numpy()

    prob_std = np.std(probs_runs, axis=0)
    prob_range = np.max(probs_runs, axis=0) - np.min(probs_runs, axis=0)
    base_pred = base_probs >= threshold
    alt_preds = probs_runs >= threshold
    flip_rate = np.mean(alt_preds != base_pred[None, :], axis=0)

    stability = np.clip(
        1.0 - (2.0 * prob_std + 0.50 * prob_range + 0.35 * flip_rate),
        0.0,
        1.0,
    )

    return {
        "fraud_prob": base_probs,
        "prob_std": prob_std,
        "prob_range": prob_range,
        "flip_rate": flip_rate,
        "stability": stability,
    }


def assess_node_reliability(
    observed_view: ObservedGraphView,
    stability_metrics: dict[str, np.ndarray],
    coverage_metrics: dict[str, np.ndarray],
    threshold: float,
    w_coverage: float = 0.45,
    w_stability: float = 0.40,
    w_structural: float = 0.15,
) -> pd.DataFrame:
    """Combine decoupled coverage, perturbation stability, and structural support into a node reliability table."""
    obs_data = observed_view.observed_data
    num_nodes = int(obs_data.num_nodes)

    tx_ids = obs_data.tx_id.numpy().astype(np.int64)
    timesteps = obs_data.timestep.numpy().astype(np.int64)
    y_np = obs_data.y.numpy().astype(np.int64)
    train_mask = obs_data.train_mask.numpy().astype(bool)
    val_mask = obs_data.val_mask.numpy().astype(bool)
    splits = np.where(train_mask, "train", np.where(val_mask, "val", "test"))

    label_map = {0: "licit", 1: "illicit", -1: "unknown"}
    labels = [label_map.get(int(v), "unknown") for v in y_np.tolist()]

    cov = coverage_metrics["coverage"]
    stab = stability_metrics["stability"]
    struct_sup = coverage_metrics["structural_support"]

    reliability = np.clip(
        w_coverage * cov + w_stability * stab + w_structural * struct_sup,
        0.0,
        1.0,
    )

    p_obs = stability_metrics["fraud_prob"]
    prob_std = stability_metrics["prob_std"]
    prob_range = stability_metrics["prob_range"]
    flip_rate = stability_metrics["flip_rate"]

    obs_inc = coverage_metrics["observed_incident"]
    miss_inc = coverage_metrics["missing_incident"]
    del_inc = coverage_metrics["delayed_incident"]
    unv_inc = coverage_metrics["unverified_incident"]
    non_obs_inc = miss_inc + del_inc + unv_inc
    c1 = coverage_metrics["coverage_1hop"]

    tiers = np.where(
        reliability >= 0.75,
        "high",
        np.where(reliability >= 0.50, "medium", "low"),
    )
    high_risk = p_obs >= threshold
    rel_ok = reliability >= 0.55
    quadrants = np.where(
        high_risk & rel_ok,
        "high_risk_high_reliability",
        np.where(
            high_risk & ~rel_ok,
            "high_risk_low_reliability",
            np.where(~high_risk & rel_ok, "low_risk_high_reliability", "low_risk_low_reliability"),
        ),
    )

    dependent_flag = (non_obs_inc > 0) & (
        (prob_range >= 0.05) | (obs_inc == 0) | (c1 < 0.75) | (flip_rate > 0.0)
    )

    # Human-readable reasons explaining why each prediction is reliable or less reliable
    reasons: list[str] = []
    for i in range(num_nodes):
        parts: list[str] = []
        if obs_inc[i] == 0 and non_obs_inc[i] > 0:
            parts.append(
                f"Isolated in G_obs ({int(non_obs_inc[i])} incident links missing/delayed/unverified); predicting blind from node features."
            )
        elif non_obs_inc[i] > 0:
            parts.append(
                f"{int(non_obs_inc[i])}/{int(obs_inc[i] + non_obs_inc[i])} incident links non-observed "
                f"(missing={int(miss_inc[i])}, delayed={int(del_inc[i])}, unverified={int(unv_inc[i])})."
            )
        if flip_rate[i] > 0.0 or prob_range[i] >= 0.08:
            parts.append(
                f"Unstable under alternative graph observations (range={prob_range[i]:.3f}, flip_rate={flip_rate[i]:.0%})."
            )
        if c1[i] >= 0.99 and cov[i] < 0.85:
            parts.append("2-hop neighbors have incomplete evidence coverage.")
        if not parts:
            if obs_inc[i] == 0:
                parts.append("Zero edges in neighborhood (structural support = 0.0); prediction relies purely on node attributes.")
            else:
                parts.append("All local edges observed and prediction stable across perturbations.")
        reasons.append(" ".join(parts))

    return pd.DataFrame(
        {
            "tx_id": tx_ids,
            "timestep": timesteps,
            "split": splits,
            "true_label": labels,
            "y_true": y_np,
            "fraud_probability": np.round(p_obs, 6),
            "predicted_illicit": high_risk,
            "evidence_reliability_score": np.round(reliability, 6),
            "reliability_tier": tiers,
            "risk_reliability_quadrant": quadrants,
            "coverage_score": np.round(cov, 6),
            "coverage_1hop": np.round(c1, 6),
            "coverage_2hop": np.round(coverage_metrics["coverage_2hop"], 6),
            "stability_score": np.round(stab, 6),
            "structural_support": np.round(struct_sup, 6),
            "prob_std": np.round(prob_std, 6),
            "prob_range": np.round(prob_range, 6),
            "perturbation_flip_rate": np.round(flip_rate, 6),
            "observed_incident_edges": obs_inc,
            "missing_incident_edges": miss_inc,
            "delayed_incident_edges": del_inc,
            "unverified_incident_edges": unv_inc,
            "dependent_on_incomplete_edges": dependent_flag,
            "reliability_reason": reasons,
        }
    )


def _top_k_neighbors_for_node(
    node_idx: int,
    adj: dict[int, list[int]],
    obs_data: Data,
    x_norm: torch.Tensor,
    model: torch.nn.Module,
    model_key: str,
    bidirectional: bool,
    hops: int = 2,
    max_nodes: int = 40,
    top_k: int = 3,
) -> tuple[set[int], dict[int, float]]:
    """Compute local neighbor importance ranking and top-k neighbor global indices."""
    center_t = int(obs_data.timestep[node_idx].item())
    visited = {node_idx}
    ordered = [node_idx]
    q: deque[tuple[int, int]] = deque([(node_idx, 0)])
    while q and len(ordered) < max_nodes:
        cur, depth = q.popleft()
        if depth >= hops:
            continue
        for nbr in adj.get(cur, []):
            if nbr in visited or int(obs_data.timestep[nbr].item()) > center_t:
                continue
            visited.add(nbr)
            ordered.append(nbr)
            q.append((nbr, depth + 1))
            if len(ordered) >= max_nodes:
                break

    if len(ordered) <= 1:
        return set(), {}

    g2l = {g: l for l, g in enumerate(ordered)}
    edge_np = obs_data.edge_index.numpy()
    l_src: list[int] = []
    l_dst: list[int] = []
    for u, v in zip(edge_np[0].tolist(), edge_np[1].tolist()):
        if u in g2l and v in g2l:
            l_src.append(g2l[u])
            l_dst.append(g2l[v])

    if not l_src:
        return set(), {}

    dir_edge = torch.tensor([l_src, l_dst], dtype=torch.long)
    mp_edge = to_undirected(dir_edge, num_nodes=len(ordered)) if bidirectional else dir_edge
    x_sub = x_norm[ordered]

    scores_local: dict[int, float] = {}
    if model_key == "gat" and isinstance(model, GATFraudNet):
        with torch.no_grad():
            _, attn_info = model.forward_with_attention(x_sub, mp_edge, return_attention=True)
        if attn_info is not None:
            att_edges, att_w = attn_info
            att_arr = att_edges.numpy()
            w_arr = att_w.mean(dim=-1).numpy()
            for u_l, v_l, w in zip(att_arr[0].tolist(), att_arr[1].tolist(), w_arr.tolist()):
                if u_l == 0 and v_l != 0:
                    scores_local[v_l] = max(scores_local.get(v_l, 0.0), float(w))
                elif v_l == 0 and u_l != 0:
                    scores_local[u_l] = max(scores_local.get(u_l, 0.0), float(w))

    if not scores_local:
        x_grad = x_sub.clone().detach().requires_grad_(True)
        logits = model(x_grad, mp_edge)
        model.zero_grad()
        logits[0].backward()
        norms = x_grad.grad.detach().norm(p=2, dim=1).numpy()
        max_n = max(float(np.max(norms)), 1e-8)
        for l_idx in range(1, len(ordered)):
            scores_local[l_idx] = float(norms[l_idx] / max_n)

    ranked = sorted(scores_local.items(), key=lambda item: item[1], reverse=True)
    top_global = {ordered[l_idx] for l_idx, _ in ranked[:top_k]}
    score_map = {ordered[l_idx]: round(val, 4) for l_idx, val in ranked[:top_k]}
    return top_global, score_map


def measure_explanation_stability(
    observed_view: ObservedGraphView,
    reliability_df: pd.DataFrame,
    x_norm: torch.Tensor,
    model: torch.nn.Module,
    model_key: str = "gat",
    bidirectional: bool = True,
    sample_size: int = 80,
    drop_rate: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate how stable top-k explanation neighbors remain across alternative observations."""
    obs_data = observed_view.observed_data
    num_nodes = int(obs_data.num_nodes)
    edge_np = obs_data.edge_index.numpy()

    def _build_adj(e_np: np.ndarray) -> dict[int, list[int]]:
        adj_map: dict[int, list[int]] = {}
        for u, v in zip(e_np[0].tolist(), e_np[1].tolist()):
            adj_map.setdefault(u, []).append(v)
            adj_map.setdefault(v, []).append(u)
        return adj_map

    base_adj = _build_adj(edge_np)

    # Stratified sample across tiers among connected test/val nodes
    connected_mask = (reliability_df["observed_incident_edges"] > 0).to_numpy()
    test_val_mask = reliability_df["split"].isin(["test", "val"]).to_numpy()
    elig_df = reliability_df[connected_mask & test_val_mask]
    if len(elig_df) < 10:
        elig_df = reliability_df[connected_mask]
    if len(elig_df) == 0:
        return {
            "sampled_nodes": 0,
            "mean_top3_jaccard": 1.0,
            "by_tier": {},
            "note": "No connected nodes in G_obs to evaluate neighborhood explanation stability.",
        }

    rng = np.random.default_rng(seed)
    tx_to_idx = {
        int(tx): idx for idx, tx in enumerate(obs_data.tx_id.numpy().astype(np.int64).tolist())
    }
    chosen_indices: list[int] = []
    per_tier = max(5, sample_size // 3)
    for tier in ("low", "medium", "high"):
        sub = elig_df[elig_df["reliability_tier"] == tier]
        if len(sub) > 0:
            take = min(per_tier, len(sub))
            picked_tx = rng.choice(sub["tx_id"].to_numpy(), size=take, replace=False)
            chosen_indices.extend(tx_to_idx[int(tx)] for tx in picked_tx)

    if len(chosen_indices) < min(sample_size, len(elig_df)):
        remaining = [
            tx_to_idx[int(tx)]
            for tx in elig_df["tx_id"].to_numpy()
            if tx_to_idx[int(tx)] not in set(chosen_indices)
        ]
        extra_take = min(sample_size - len(chosen_indices), len(remaining))
        if extra_take > 0:
            chosen_indices.extend(rng.choice(remaining, size=extra_take, replace=False).tolist())

    # Build 3 alternative perturbed graph views strictly from G_obs
    num_obs_edges = int(obs_data.edge_index.shape[1])
    alt_views: list[tuple[Data, dict[int, list[int]]]] = []
    for k in range(3):
        keep = rng.random(num_obs_edges) >= drop_rate
        alt_data = obs_data.clone()
        if np.any(keep):
            alt_data.edge_index = obs_data.edge_index[:, torch.from_numpy(np.nonzero(keep)[0]).long()]
        else:
            alt_data.edge_index = torch.empty((2, 0), dtype=torch.long)
        alt_views.append((alt_data, _build_adj(alt_data.edge_index.numpy())))

    tier_by_idx = reliability_df["reliability_tier"].to_numpy()
    jaccards_all: list[float] = []
    jaccards_by_tier: dict[str, list[float]] = {"high": [], "medium": [], "low": []}

    for g_idx in chosen_indices:
        base_top, _ = _top_k_neighbors_for_node(
            g_idx, base_adj, obs_data, x_norm, model, model_key, bidirectional
        )
        if not base_top:
            continue
        node_jaccards: list[float] = []
        for alt_data, alt_adj in alt_views:
            alt_top, _ = _top_k_neighbors_for_node(
                g_idx, alt_adj, alt_data, x_norm, model, model_key, bidirectional
            )
            union_len = len(base_top | alt_top)
            j = len(base_top & alt_top) / union_len if union_len > 0 else 1.0
            node_jaccards.append(j)
        mean_j = float(np.mean(node_jaccards))
        jaccards_all.append(mean_j)
        tier_val = str(tier_by_idx[g_idx])
        if tier_val in jaccards_by_tier:
            jaccards_by_tier[tier_val].append(mean_j)

    tier_summary = {
        t: {
            "count": len(vals),
            "mean_top3_jaccard": round(float(np.mean(vals)), 4) if vals else None,
        }
        for t, vals in jaccards_by_tier.items()
    }

    return {
        "sampled_nodes": len(jaccards_all),
        "mean_top3_jaccard": round(float(np.mean(jaccards_all)), 4) if jaccards_all else 1.0,
        "by_tier": tier_summary,
        "note": (
            "Measures overlap of top-3 neighborhood explanations between G_obs and perturbed "
            "alternative observations; higher Jaccard indicates more stable graph explanations."
        ),
    }
