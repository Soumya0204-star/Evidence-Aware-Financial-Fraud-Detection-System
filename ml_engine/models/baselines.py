"""Conventional ML fraud detection baselines with strict chronological tuning."""

from dataclasses import dataclass
import logging
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml_engine.evaluation.metrics import (
    compute_classification_metrics,
    compute_downsampled_curves,
    select_optimal_threshold_on_validation,
)
from ml_engine.models.exceptions import ModelPipelineError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BaselineSplitData:
    """Chronologically separated feature matrices and binary labels (unknown excluded)."""

    feature_cols: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_all_df: pd.DataFrame
    split_metadata: dict[str, Any]


@dataclass(slots=True)
class TrainedBaselineResult:
    """Trained baseline estimator paired with validation-tuned threshold and metrics."""

    model_key: str
    display_name: str
    estimator: Any
    best_params: dict[str, Any]
    tuning_trials: list[dict[str, Any]]
    selected_threshold: float
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    test_metrics_at_050: dict[str, Any]
    curves: dict[str, list[dict[str, float]]]
    test_all_probs: np.ndarray
    resource_usage: dict[str, Any]


def prepare_baseline_split_data(tx_df: pd.DataFrame) -> BaselineSplitData:
    """Extract chronologically separated train/val/test sets without target leakage.

    Unknown transactions (`is_labeled == False` or `label == 'unknown'`) are
    strictly excluded from supervised training and labeled evaluation metrics.
    """
    feature_cols = [c for c in tx_df.columns if c.startswith("feat_")]
    if not feature_cols:
        raise ModelPipelineError("No feature columns (`feat_*`) found in transactions_clean.csv.")

    train_t = tx_df.loc[tx_df["split"] == "train", "timestep"]
    val_t = tx_df.loc[tx_df["split"] == "val", "timestep"]
    test_t = tx_df.loc[tx_df["split"] == "test", "timestep"]
    if train_t.empty or val_t.empty or test_t.empty:
        raise ModelPipelineError("All three chronological splits (train, val, test) must be non-empty.")

    if int(train_t.max()) >= int(val_t.min()) or int(val_t.max()) >= int(test_t.min()):
        raise ModelPipelineError("Chronological split ordering violated; refusing to train baselines.")

    labeled_df = tx_df.loc[
        tx_df["is_labeled"].astype(bool) & tx_df["label"].isin(["illicit", "licit"])
    ].copy()
    labeled_df["y"] = (labeled_df["label"] == "illicit").astype(np.int64)

    train_lbl = labeled_df[labeled_df["split"] == "train"]
    val_lbl = labeled_df[labeled_df["split"] == "val"]
    test_lbl = labeled_df[labeled_df["split"] == "test"]

    for split_name, part in (("train", train_lbl), ("val", val_lbl), ("test", test_lbl)):
        if part.empty or len(part["y"].unique()) < 2:
            raise ModelPipelineError(
                f"Split '{split_name}' must contain both illicit and licit labeled examples."
            )

    test_all_df = tx_df.loc[
        tx_df["split"] == "test",
        ["tx_id", "timestep", "split", "label", "is_labeled", *feature_cols],
    ].reset_index(drop=True)

    meta = {
        "feature_count": len(feature_cols),
        "train_labeled_rows": int(len(train_lbl)),
        "train_illicit": int(train_lbl["y"].sum()),
        "train_licit": int((train_lbl["y"] == 0).sum()),
        "val_labeled_rows": int(len(val_lbl)),
        "val_illicit": int(val_lbl["y"].sum()),
        "val_licit": int((val_lbl["y"] == 0).sum()),
        "test_labeled_rows": int(len(test_lbl)),
        "test_illicit": int(test_lbl["y"].sum()),
        "test_licit": int((test_lbl["y"] == 0).sum()),
        "test_total_including_unknown": int(len(test_all_df)),
        "train_timestep_range": [int(train_t.min()), int(train_t.max())],
        "val_timestep_range": [int(val_t.min()), int(val_t.max())],
        "test_timestep_range": [int(test_t.min()), int(test_t.max())],
    }

    return BaselineSplitData(
        feature_cols=feature_cols,
        x_train=train_lbl[feature_cols].to_numpy(dtype=np.float32, copy=True),
        y_train=train_lbl["y"].to_numpy(dtype=np.int64, copy=True),
        x_val=val_lbl[feature_cols].to_numpy(dtype=np.float32, copy=True),
        y_val=val_lbl["y"].to_numpy(dtype=np.int64, copy=True),
        x_test=test_lbl[feature_cols].to_numpy(dtype=np.float32, copy=True),
        y_test=test_lbl["y"].to_numpy(dtype=np.int64, copy=True),
        test_all_df=test_all_df,
        split_metadata=meta,
    )


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _evaluate_candidate_and_finalize(
    model_key: str,
    display_name: str,
    candidates: list[tuple[dict[str, Any], Any]],
    data: BaselineSplitData,
) -> TrainedBaselineResult:
    """Tune strictly on validation PR-AUC, lock threshold on validation, then test once."""
    mem_before = _rss_mb()
    total_start = time.perf_counter()

    best_val_pr_auc = -1.0
    best_params: dict[str, Any] = {}
    best_estimator: Any = None
    best_val_probs: np.ndarray | None = None
    trials: list[dict[str, Any]] = []

    for params, estimator in candidates:
        fit_start = time.perf_counter()
        estimator.fit(data.x_train, data.y_train)
        fit_sec = round(time.perf_counter() - fit_start, 3)

        val_probs = estimator.predict_proba(data.x_val)[:, 1]
        val_pr_auc = float(average_precision_score(data.y_val, val_probs))
        trials.append(
            {
                "params": params,
                "val_pr_auc": round(val_pr_auc, 4),
                "fit_seconds": fit_sec,
            }
        )
        logger.info("  [%s] params=%s -> val_pr_auc=%.4f (%.2fs)", model_key, params, val_pr_auc, fit_sec)

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_params = params
            best_estimator = estimator
            best_val_probs = val_probs

    assert best_estimator is not None and best_val_probs is not None

    # Lock threshold exclusively on validation split
    selected_threshold = select_optimal_threshold_on_validation(data.y_val, best_val_probs)
    val_metrics = compute_classification_metrics(
        data.y_val, best_val_probs, threshold=selected_threshold
    )

    # Evaluate once on held-out test set (no further tuning)
    infer_start = time.perf_counter()
    test_probs = best_estimator.predict_proba(data.x_test)[:, 1]
    test_infer_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)

    x_test_all = data.test_all_df[data.feature_cols].to_numpy(dtype=np.float32, copy=False)
    test_all_probs = best_estimator.predict_proba(x_test_all)[:, 1]

    test_metrics = compute_classification_metrics(
        data.y_test, test_probs, threshold=selected_threshold
    )
    test_metrics_050 = compute_classification_metrics(
        data.y_test, test_probs, threshold=0.50
    )
    curves = compute_downsampled_curves(data.y_test, test_probs)

    total_sec = round(time.perf_counter() - total_start, 3)
    mem_after = _rss_mb()

    return TrainedBaselineResult(
        model_key=model_key,
        display_name=display_name,
        estimator=best_estimator,
        best_params=best_params,
        tuning_trials=trials,
        selected_threshold=selected_threshold,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        test_metrics_at_050=test_metrics_050,
        curves=curves,
        test_all_probs=test_all_probs,
        resource_usage={
            "tuning_and_training_seconds": total_sec,
            "test_inference_ms": test_infer_ms,
            "process_rss_before_mb": mem_before,
            "process_rss_after_mb": mem_after,
            "rss_delta_mb": round(max(0.0, mem_after - mem_before), 2),
        },
    )


def train_baseline_suite(
    data: BaselineSplitData,
    seed: int = 42,
    lr_c_grid: list[float] | None = None,
    lr_max_iter: int = 1000,
    rf_grid: list[dict[str, Any]] | None = None,
    xgb_grid: list[dict[str, Any]] | None = None,
) -> dict[str, TrainedBaselineResult]:
    """Train and tune Logistic Regression, Random Forest, and XGBoost chronologically."""
    c_values = lr_c_grid or [0.05, 0.25, 1.0, 5.0]
    rf_configs = rf_grid or [
        {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 3},
        {"n_estimators": 250, "max_depth": 18, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5},
    ]
    xgb_configs = xgb_grid or [
        {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 250, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.80},
        {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.75},
    ]

    results: dict[str, TrainedBaselineResult] = {}

    # 1. Logistic Regression (StandardScaler fit strictly inside train pipeline)
    logger.info("Training and tuning Logistic Regression on chronological train/val...")
    lr_candidates = [
        (
            {"C": float(c), "class_weight": "balanced", "max_iter": lr_max_iter},
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=float(c),
                            class_weight="balanced",
                            max_iter=lr_max_iter,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        )
        for c in c_values
    ]
    results["logistic_regression"] = _evaluate_candidate_and_finalize(
        "logistic_regression",
        "Logistic Regression",
        lr_candidates,
        data,
    )

    # 2. Random Forest
    logger.info("Training and tuning Random Forest on chronological train/val...")
    rf_candidates = [
        (
            {**params, "class_weight": "balanced_subsample"},
            RandomForestClassifier(
                **params,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
        )
        for params in rf_configs
    ]
    results["random_forest"] = _evaluate_candidate_and_finalize(
        "random_forest",
        "Random Forest",
        rf_candidates,
        data,
    )

    # 3. XGBoost (scale_pos_weight computed strictly from training split counts)
    n_illicit = max(1, int(np.sum(data.y_train == 1)))
    n_licit = int(np.sum(data.y_train == 0))
    scale_pos_weight = round(float(n_licit) / float(n_illicit), 4)
    logger.info(
        "Training and tuning XGBoost on chronological train/val (scale_pos_weight=%.4f)...",
        scale_pos_weight,
    )
    xgb_candidates = [
        (
            {**params, "scale_pos_weight": scale_pos_weight},
            XGBClassifier(
                **params,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
            ),
        )
        for params in xgb_configs
    ]
    results["xgboost"] = _evaluate_candidate_and_finalize(
        "xgboost",
        "XGBoost",
        xgb_candidates,
        data,
    )

    return results
