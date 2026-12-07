"""Imbalanced fraud classification metrics, validation threshold tuning, and curves."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def select_optimal_threshold_on_validation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Select decision threshold maximizing F1 strictly on the validation set."""
    if len(np.unique(y_true)) < 2:
        return 0.50

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if thresholds.size == 0:
        return 0.50

    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.where(denom > 0, 2.0 * p * r / denom, 0.0)

    valid_mask = (thresholds >= 0.05) & (thresholds <= 0.95)
    if np.any(valid_mask):
        masked_f1 = np.where(valid_mask, f1_scores, -1.0)
        best_idx = int(np.argmax(masked_f1))
        return round(float(thresholds[best_idx]), 4)

    best_idx = int(np.argmax(f1_scores))
    return round(float(thresholds[best_idx]), 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute imbalanced-aware fraud metrics and confusion matrix."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    has_both_classes = len(np.unique(y_true)) >= 2

    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "support": {
            "total_labeled": int(len(y_true)),
            "illicit": int(np.sum(y_true == 1)),
            "licit": int(np.sum(y_true == 0)),
            "predicted_illicit": int(np.sum(y_pred == 1)),
        },
    }


def compute_downsampled_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_points: int = 60,
) -> dict[str, list[dict[str, float]]]:
    """Return compact Precision-Recall and ROC curve points for UI plotting."""
    if len(np.unique(y_true)) < 2:
        return {"pr_curve": [], "roc_curve": []}

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    # Sort ascending by recall so Recharts line chart renders left-to-right smoothly
    order = np.argsort(rec)
    rec_sorted = rec[order]
    prec_sorted = prec[order]
    pr_indices = np.linspace(0, len(rec_sorted) - 1, min(num_points, len(rec_sorted)), dtype=int)
    pr_points = [
        {"recall": round(float(rec_sorted[i]), 4), "precision": round(float(prec_sorted[i]), 4)}
        for i in pr_indices
    ]

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_indices = np.linspace(0, len(fpr) - 1, min(num_points, len(fpr)), dtype=int)
    roc_points = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
        for i in roc_indices
    ]

    return {"pr_curve": pr_points, "roc_curve": roc_points}


def build_accuracy_insufficiency_explanation(y_test: np.ndarray) -> dict[str, Any]:
    """Quantify why accuracy alone fails under real held-out class imbalance."""
    total = int(len(y_test))
    illicit_count = int(np.sum(y_test == 1))
    licit_count = int(np.sum(y_test == 0))
    illicit_rate = round(illicit_count / max(1, total), 6)
    majority_accuracy = round(licit_count / max(1, total), 4)

    return {
        "test_labeled_total": total,
        "test_illicit_count": illicit_count,
        "test_licit_count": licit_count,
        "test_illicit_rate": illicit_rate,
        "trivial_all_licit_accuracy": majority_accuracy,
        "trivial_all_licit_recall": 0.0,
        "summary": (
            f"In the held-out test set, only {illicit_rate * 100:.2f}% ({illicit_count:,} / {total:,}) "
            f"of labeled transactions are illicit. A trivial classifier that predicts every transaction "
            f"as licit achieves {majority_accuracy * 100:.2f}% accuracy while achieving 0.00% fraud recall "
            f"and missing 100% of illicit activity. Therefore, Precision, Recall, F1-score, PR-AUC, and "
            f"ROC-AUC must be used instead of accuracy alone."
        ),
    }
