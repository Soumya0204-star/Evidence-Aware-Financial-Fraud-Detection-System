"""Controlled temporal drift experiments and retraining/adaptation strategy comparisons."""

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from ml_engine.adaptation.drift_detectors import ADWINDetector, PageHinkleyDetector, compute_psi
from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.reliability.calibration import compute_calibration_metrics


def _clone_gnn_model(
    model_key: str,
    model_init_kwargs: dict[str, Any],
    state_dict: dict[str, Any],
) -> nn.Module:
    cls_ref = GATFraudNet if model_key == "gat" else GraphSAGEFraudNet
    cloned = cls_ref(**model_init_kwargs)
    cloned.load_state_dict(copy.deepcopy(state_dict))
    return cloned


def _finetune_on_window(
    model: nn.Module,
    x_norm: torch.Tensor,
    mp_edges: torch.Tensor,
    y_tensor: torch.Tensor,
    train_mask_bool: np.ndarray,
    epochs: int = 12,
    lr: float = 0.001,
) -> float:
    """Perform short incremental fine-tuning strictly on revealed past labeled nodes."""
    t0 = time.perf_counter()
    idx = np.nonzero(train_mask_bool)[0]
    if idx.size < 10:
        return 0.0

    y_sub = y_tensor[idx].numpy()
    n_pos = int(np.sum(y_sub == 1))
    n_neg = int(np.sum(y_sub == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0

    pos_weight = torch.tensor([min(15.0, n_neg / max(1, n_pos))], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    mask_t = torch.from_numpy(train_mask_bool)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x_norm, mp_edges)
        loss = criterion(logits[mask_t], y_tensor[mask_t].float())
        loss.backward()
        optimizer.step()
    model.eval()
    return time.perf_counter() - t0


def run_controlled_drift_experiment(
    data: Data,
    x_norm: torch.Tensor,
    mp_edges: torch.Tensor,
    model: nn.Module,
    threshold: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare clean held-out test performance against controlled covariate-only vs concept-drift scenarios.

    Demonstrates empirically why a detected feature distribution shift (covariate drift) does NOT
    always imply equivalent fraud-concept degradation.
    """
    test_mask = (data.test_mask & data.labeled_mask).numpy().astype(bool)
    y_test = data.y.numpy()[test_mask]
    if y_test.size == 0 or len(np.unique(y_test)) < 2:
        return {"available": False, "scenarios": []}

    rng = np.random.default_rng(seed)

    # 1. Clean observed test baseline (post-t43 natural Elliptic period)
    with torch.no_grad():
        probs_clean = torch.sigmoid(model(x_norm, mp_edges)).cpu().numpy()[test_mask]
    m_clean = compute_classification_metrics(y_test, probs_clean, threshold=threshold)

    # 2. Covariate-Only Shift: apply benign scale/offset shift on transaction features while label mapping is intact
    x_cov = x_norm.clone()
    shift_vec = torch.tensor(rng.normal(0.55, 0.20, size=(1, x_norm.shape[1])), dtype=torch.float32)
    x_cov[test_mask] = x_cov[test_mask] + shift_vec
    psi_cov = compute_psi(
        np.linalg.norm(x_norm[data.train_mask.numpy()].numpy(), axis=1),
        np.linalg.norm(x_cov[test_mask].numpy(), axis=1),
    )
    with torch.no_grad():
        probs_cov = torch.sigmoid(model(x_cov, mp_edges)).cpu().numpy()[test_mask]
    m_cov = compute_classification_metrics(y_test, probs_cov, threshold=threshold)

    # 3. Concept Drift Scenario: simulate emerging adversarial pattern flipping feature-risk relationship on test split
    x_concept = x_norm.clone()
    x_concept[test_mask] = -x_concept[test_mask]
    with torch.no_grad():
        probs_concept = torch.sigmoid(model(x_concept, mp_edges)).cpu().numpy()[test_mask]
    m_concept = compute_classification_metrics(y_test, probs_concept, threshold=threshold)
    psi_concept = compute_psi(
        np.linalg.norm(x_norm[data.train_mask.numpy()].numpy(), axis=1),
        np.linalg.norm(x_concept[test_mask].numpy(), axis=1),
    )

    return {
        "available": True,
        "scenarios": [
            {
                "scenario": "clean_held_out_test",
                "label": "Held-Out Test (t43–t49 Baseline)",
                "feature_psi_l2": 0.0,
                "pr_auc": m_clean["pr_auc"],
                "roc_auc": m_clean["roc_auc"],
                "f1": m_clean["f1"],
            },
            {
                "scenario": "controlled_covariate_shift",
                "label": "Controlled Covariate Shift (Benign Scale Shift)",
                "feature_psi_l2": round(psi_cov, 4),
                "pr_auc": m_cov["pr_auc"],
                "roc_auc": m_cov["roc_auc"],
                "f1": m_cov["f1"],
            },
            {
                "scenario": "controlled_concept_drift",
                "label": "Controlled Concept Drift (Adversarial Feature Inversion)",
                "feature_psi_l2": round(psi_concept, 4),
                "pr_auc": m_concept["pr_auc"],
                "roc_auc": m_concept["roc_auc"],
                "f1": m_concept["f1"],
            },
        ],
    }


def evaluate_adaptation_strategies(
    data: Data,
    x_norm: torch.Tensor,
    mp_edges: torch.Tensor,
    model_key: str,
    model_init_kwargs: dict[str, Any],
    base_state_dict: dict[str, Any],
    threshold: float,
    timeline: list[dict[str, Any]],
    periodic_interval: int = 4,
    sliding_window_steps: int = 12,
) -> dict[str, Any]:
    """Compare static frozen model vs periodic, drift-triggered, and sliding-window adaptation."""
    timesteps = data.timestep.numpy().astype(np.int64)
    y_tensor = data.y
    y_np = y_tensor.numpy().astype(np.int64)
    labeled_mask = (y_np >= 0)

    # Pre-drift validation baseline (t35-t42) vs post-drift test baseline (t43-t49)
    val_eval_mask = (data.val_mask & data.labeled_mask).numpy().astype(bool)
    test_eval_mask = (data.test_mask & data.labeled_mask).numpy().astype(bool)

    val_ts = sorted(int(t) for t in np.unique(timesteps[data.val_mask.numpy()]).tolist())
    test_ts = sorted(int(t) for t in np.unique(timesteps[data.test_mask.numpy()]).tolist())
    stream_ts = sorted(set(val_ts + test_ts))
    min_test_ts = min(test_ts) if test_ts else 43

    # Pre-drift score from base model
    base_model = _clone_gnn_model(model_key, model_init_kwargs, base_state_dict)
    base_model.eval()
    with torch.no_grad():
        base_probs = torch.sigmoid(base_model(x_norm, mp_edges)).cpu().numpy()

    pre_drift_metrics = (
        compute_classification_metrics(y_np[val_eval_mask], base_probs[val_eval_mask], threshold=threshold)
        if np.any(val_eval_mask)
        else {}
    )

    alert_timesteps = {
        int(row["timestep"])
        for row in timeline
        if row["adwin_feature_alert"]
        or row["ph_feature_alert"]
        or row["adwin_concept_alert"]
        or row["ph_concept_alert"]
    }

    strategy_configs = [
        ("static_frozen", "Static Model (No Adaptation)"),
        ("periodic_retraining", f"Periodic Retraining (Every {periodic_interval} Steps)"),
        ("drift_triggered_adaptation", "Drift-Triggered Adaptation (ADWIN / Page-Hinkley)"),
        ("sliding_window_adaptation", f"Sliding-Window Fine-Tuning (W={sliding_window_steps})"),
    ]

    results: list[dict[str, Any]] = []
    for strat_key, strat_label in strategy_configs:
        m = _clone_gnn_model(model_key, model_init_kwargs, base_state_dict)
        m.eval()
        adaptation_steps: list[int] = []
        overhead_s = 0.0

        if strat_key != "static_frozen":
            for idx_step, t in enumerate(stream_ts):
                # Causal label delay: only labels up to (t - 2) are revealed at decision step t
                revealed_end = t - 2
                should_adapt = False
                if strat_key == "periodic_retraining":
                    should_adapt = idx_step > 0 and (idx_step % periodic_interval == 0)
                elif strat_key == "drift_triggered_adaptation":
                    should_adapt = (t in alert_timesteps) and (t >= min_test_ts or idx_step >= 4)
                elif strat_key == "sliding_window_adaptation":
                    should_adapt = (t in alert_timesteps) or (idx_step > 0 and idx_step % periodic_interval == 0)

                if should_adapt and revealed_end >= 1:
                    if strat_key == "sliding_window_adaptation":
                        win_start = max(1, revealed_end - sliding_window_steps + 1)
                        adapt_mask = labeled_mask & (timesteps >= win_start) & (timesteps <= revealed_end)
                    else:
                        adapt_mask = labeled_mask & (timesteps <= revealed_end)
                    dt = _finetune_on_window(m, x_norm, mp_edges, y_tensor, adapt_mask, epochs=10, lr=0.001)
                    overhead_s += dt
                    adaptation_steps.append(t)

        with torch.no_grad():
            final_probs = torch.sigmoid(m(x_norm, mp_edges)).cpu().numpy()

        test_m = (
            compute_classification_metrics(y_np[test_eval_mask], final_probs[test_eval_mask], threshold=threshold)
            if np.any(test_eval_mask)
            else {"pr_auc": 0.0, "roc_auc": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        )
        test_cal = (
            compute_calibration_metrics(y_np[test_eval_mask], final_probs[test_eval_mask], num_bins=10)
            if np.any(test_eval_mask)
            else {"brier_score": 0.0, "ece": 0.0}
        )

        results.append(
            {
                "strategy_key": strat_key,
                "label": strat_label,
                "adaptation_frequency": len(adaptation_steps),
                "adaptation_timesteps": adaptation_steps,
                "overhead_seconds": round(overhead_s, 3),
                "test_pr_auc": test_m["pr_auc"],
                "test_roc_auc": test_m["roc_auc"],
                "test_f1": test_m["f1"],
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_brier": test_cal["brier_score"],
                "test_ece": test_cal["ece"],
            }
        )

    return {
        "pre_drift_val_metrics": pre_drift_metrics,
        "post_drift_strategies": results,
    }
