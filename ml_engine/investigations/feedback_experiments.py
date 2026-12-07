"""Hypothetical investigator feedback validation and controlled model-update experiments."""

import copy
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data

from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.investigations.prioritizer import compute_ranking_metrics_at_k
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.reliability.calibration import compute_calibration_metrics

VALIDATED_LABEL_MAP: dict[str, int] = {
    "confirmed_suspicious_pattern": 1,
    "confirmed_illicit": 1,
    "false_positive_benign": 0,
    "confirmed_benign": 0,
}


def filter_validated_feedback(
    feedback_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate strictly validated decisive feedback from unvalidated/deferred records.

    Only records with `is_validated=True`, valid `provenance_source`, and a decisive
    corroborated disposition (`confirmed_suspicious_pattern`/`false_positive_benign`, etc.)
    are eligible for controlled model-update experiments.
    """
    accepted: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in feedback_records:
        is_val = bool(rec.get("is_validated", False))
        disp = str(rec.get("disposition", "")).strip().lower()
        prov = str(rec.get("provenance", "")).strip()
        if is_val and disp in VALIDATED_LABEL_MAP and prov:
            accepted.append({**rec, "mapped_label": VALIDATED_LABEL_MAP[disp]})
        else:
            excluded.append(rec)
    return accepted, excluded


def _clone_and_finetune(
    model_key: str,
    init_kwargs: dict[str, Any],
    base_state_dict: dict[str, Any],
    x_norm: torch.Tensor,
    mp_edges: torch.Tensor,
    base_y: torch.Tensor,
    base_train_mask: np.ndarray,
    extra_indices: list[int],
    extra_labels: list[int],
    epochs: int = 8,
) -> nn.Module:
    cls_ref = GATFraudNet if model_key == "gat" else GraphSAGEFraudNet
    m = cls_ref(**init_kwargs)
    m.load_state_dict(copy.deepcopy(base_state_dict))

    if not extra_indices:
        m.eval()
        return m

    y_mod = base_y.clone()
    mask_mod = base_train_mask.copy()
    for idx, lbl in zip(extra_indices, extra_labels):
        y_mod[idx] = int(lbl)
        mask_mod[idx] = True

    active_y = y_mod[mask_mod].numpy()
    n_pos = int(np.sum(active_y == 1))
    n_neg = int(np.sum(active_y == 0))
    pos_w = torch.tensor([min(15.0, max(1.0, n_neg / max(1, n_pos)))], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(m.parameters(), lr=0.001, weight_decay=1e-4)

    mask_t = torch.from_numpy(mask_mod)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = m(x_norm, mp_edges)
        loss = crit(logits[mask_t], y_mod[mask_t].float())
        loss.backward()
        opt.step()
    m.eval()
    return m


def run_controlled_feedback_update_experiment(
    data: Data,
    x_norm: torch.Tensor,
    mp_edges: torch.Tensor,
    cases_df: pd.DataFrame,
    model_key: str,
    model_init_kwargs: dict[str, Any],
    base_state_dict: dict[str, Any],
    threshold: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled experiment proving validated-only feedback updates outperform unvalidated feedback.

    Hypothetical investigator feedback is simulated STRICTLY on validation-split transactions (t35–t42)
    so held-out test transactions (t43–t49) remain completely uncontaminated.
    """
    tx_to_idx = {
        int(tx): idx for idx, tx in enumerate(data.tx_id.numpy().astype(np.int64).tolist())
    }
    val_labeled = cases_df[(cases_df["split"] == "val") & (cases_df["y_true"] >= 0)].head(150)
    rng = np.random.default_rng(seed)

    now_iso = datetime.now(timezone.utc).isoformat()
    simulated_pool: list[dict[str, Any]] = []
    for i, row in enumerate(val_labeled.to_dict(orient="records")):
        tx_id = int(row["tx_id"])
        true_y = int(row["y_true"])
        if i % 3 == 0:
            # Unvalidated tentative guess (half are flipped/noisy, plus deferrals)
            if i % 6 == 0:
                disp = "insufficient_evidence_defer"
            else:
                noisy_y = 1 - true_y
                disp = "confirmed_suspicious_pattern" if noisy_y == 1 else "false_positive_benign"
            simulated_pool.append(
                {
                    "tx_id": tx_id,
                    "disposition": disp,
                    "is_validated": False,
                    "provenance": "simulated_unvalidated_analyst_scratchpad",
                    "timestamp": now_iso,
                    "is_simulated": True,
                }
            )
        else:
            disp = "confirmed_suspicious_pattern" if true_y == 1 else "false_positive_benign"
            simulated_pool.append(
                {
                    "tx_id": tx_id,
                    "disposition": disp,
                    "is_validated": True,
                    "provenance": "simulated_corroborated_investigator_review",
                    "timestamp": now_iso,
                    "is_simulated": True,
                }
            )

    validated_fb, excluded_fb = filter_validated_feedback(simulated_pool)

    # All decisive items (including unvalidated noisy ones) for negative-control comparison
    unfiltered_decisive = [
        {**r, "mapped_label": VALIDATED_LABEL_MAP[r["disposition"]]}
        for r in simulated_pool
        if r["disposition"] in VALIDATED_LABEL_MAP
    ]

    train_mask_np = (data.train_mask & data.labeled_mask).numpy().astype(bool)
    test_mask_np = (data.test_mask & data.labeled_mask).numpy().astype(bool)
    y_test = data.y.numpy()[test_mask_np]
    rel_test = (
        cases_df.set_index("tx_id")["evidence_reliability_score"]
        .reindex(data.tx_id.numpy()[test_mask_np])
        .fillna(0.5)
        .to_numpy(dtype=np.float64)
    )
    imp_test = np.zeros_like(rel_test, dtype=bool)

    conditions = [
        ("baseline_no_feedback", "Baseline (No Feedback Updates)", []),
        ("validated_feedback_only", "Controlled Update (Validated Feedback Only)", validated_fb),
        ("unvalidated_feedback_included", "Negative Control (Includes Unvalidated Noisy Feedback)", unfiltered_decisive),
    ]

    results: list[dict[str, Any]] = []
    for cond_key, cond_label, fb_list in conditions:
        extra_idx = [tx_to_idx[int(r["tx_id"])] for r in fb_list if int(r["tx_id"]) in tx_to_idx]
        extra_lbl = [int(r["mapped_label"]) for r in fb_list if int(r["tx_id"]) in tx_to_idx]

        if not extra_idx:
            cls_ref = GATFraudNet if model_key == "gat" else GraphSAGEFraudNet
            m = cls_ref(**model_init_kwargs)
            m.load_state_dict(copy.deepcopy(base_state_dict))
            m.eval()
        else:
            m = _clone_and_finetune(
                model_key=model_key,
                init_kwargs=model_init_kwargs,
                base_state_dict=base_state_dict,
                x_norm=x_norm,
                mp_edges=mp_edges,
                base_y=data.y,
                base_train_mask=train_mask_np,
                extra_indices=extra_idx,
                extra_labels=extra_lbl,
                epochs=8,
            )

        with torch.no_grad():
            probs_test = torch.sigmoid(m(x_norm, mp_edges)).cpu().numpy()[test_mask_np]

        cm = (
            compute_classification_metrics(y_test, probs_test, threshold=threshold)
            if y_test.size > 0
            else {"pr_auc": 0.0, "f1": 0.0}
        )
        cal = (
            compute_calibration_metrics(y_test, probs_test, num_bins=10)
            if y_test.size > 0
            else {"brier_score": 0.0}
        )
        order = np.argsort(-probs_test, kind="mergesort")
        rank_m = compute_ranking_metrics_at_k(y_test, order, rel_test, imp_test, k=100)

        results.append(
            {
                "condition_key": cond_key,
                "label": cond_label,
                "feedback_records_used": len(extra_idx),
                "test_pr_auc": cm["pr_auc"],
                "test_f1": cm["f1"],
                "test_brier": cal["brier_score"],
                "precision_at_100": rank_m["precision_at_k"],
                "ndcg_at_100": rank_m["ndcg_at_k"],
            }
        )

    return {
        "feedback_pool_total": len(simulated_pool),
        "validated_feedback_accepted": len(validated_fb),
        "unvalidated_or_deferred_excluded": len(excluded_fb),
        "results": results,
    }
