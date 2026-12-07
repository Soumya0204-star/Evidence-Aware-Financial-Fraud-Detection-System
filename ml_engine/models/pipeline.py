"""End-to-end Phase 3 baseline training, evaluation, prediction export, and inference."""

from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from ml_engine.evaluation.metrics import build_accuracy_insufficiency_explanation
from ml_engine.models.baselines import (
    TrainedBaselineResult,
    prepare_baseline_split_data,
    train_baseline_suite,
)
from ml_engine.models.exceptions import (
    BaselineDataNotReadyError,
    BaselineNotTrainedError,
)
from ml_engine.models.visualizer import generate_baseline_figures

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE1_MANIFEST = "_phase1_manifest.json"
PHASE3_MANIFEST = "_phase3_manifest.json"

_CACHE_LOCK = threading.RLock()
_LOADED_MODELS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}
_TX_OFFSET_INDEX_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _get_tx_row_fast(tx_path: Path, tx_id: int) -> pd.DataFrame:
    """Lookup and parse a single transaction row via an mtime-validated byte-offset index."""
    mtime_ns = tx_path.stat().st_mtime_ns
    cache_key = (str(tx_path.resolve()), mtime_ns)
    with _CACHE_LOCK:
        index_entry = _TX_OFFSET_INDEX_CACHE.get(cache_key)
        if index_entry is None:
            offsets: dict[int, int] = {}
            with open(tx_path, "rb") as fh:
                header_bytes = fh.readline()
                headers = header_bytes.decode("utf-8").rstrip("\r\n").split(",")
                tx_col_idx = headers.index("tx_id")
                while True:
                    pos = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    parts = line.split(b",", tx_col_idx + 2)
                    if len(parts) > tx_col_idx:
                        offsets[int(float(parts[tx_col_idx]))] = pos
            index_entry = {"header_bytes": header_bytes, "offsets": offsets}
            _TX_OFFSET_INDEX_CACHE.clear()
            _TX_OFFSET_INDEX_CACHE[cache_key] = index_entry

    offset = index_entry["offsets"].get(int(tx_id))
    if offset is None:
        raise KeyError(f"Transaction ID {tx_id} was not found in transactions_clean.csv.")

    with open(tx_path, "rb") as fh:
        fh.seek(offset)
        row_bytes = fh.readline()
    return pd.read_csv(io.BytesIO(index_entry["header_bytes"] + row_bytes))


@dataclass(slots=True)
class Phase3Config:
    """Configuration and artifact paths for Phase 3 conventional baselines."""

    processed_dir: Path
    baselines_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    lr_c_grid: list[float]
    lr_max_iter: int
    rf_grid: list[dict[str, Any]]
    xgb_grid: list[dict[str, Any]]


def load_phase3_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase3Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    models_cfg = raw_cfg.get("models", {})
    baselines_cfg = models_cfg.get("baselines", {})
    lr_cfg = baselines_cfg.get("logistic_regression", {})
    rf_cfg = baselines_cfg.get("random_forest", {})
    xgb_cfg = baselines_cfg.get("xgboost", {})

    processed_dir = root / paths_cfg.get("processed_data_dir", "data/processed")
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    return Phase3Config(
        processed_dir=processed_dir,
        baselines_dir=models_dir / "baselines",
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed=int(models_cfg.get("random_seed", raw_cfg.get("project", {}).get("seed", 42))),
        lr_c_grid=[float(c) for c in lr_cfg.get("c_grid", [0.05, 0.25, 1.0, 5.0])],
        lr_max_iter=int(lr_cfg.get("max_iter", 1000)),
        rf_grid=list(rf_cfg.get("param_grid", [])) or [
            {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 3},
            {"n_estimators": 250, "max_depth": 18, "min_samples_leaf": 2},
            {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5},
        ],
        xgb_grid=list(xgb_cfg.get("param_grid", [])) or [
            {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.85},
            {"n_estimators": 250, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.80},
            {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.75},
        ],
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


def _save_joblib_atomically(obj: Any, target_path: Path) -> float:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        joblib.dump(obj, tmp_path, compress=3)
        os.replace(tmp_path, target_path)
        return round(target_path.stat().st_size / 1024.0, 2)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_csv_atomically(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        df.to_csv(tmp_path, index=False, lineterminator="\n")
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_phase1_ready(cfg: Phase3Config) -> bool:
    return (
        (cfg.processed_dir / PHASE1_MANIFEST).exists()
        and (cfg.processed_dir / "transactions_clean.csv").exists()
    )


def _is_phase3_ready(cfg: Phase3Config) -> bool:
    manifest = cfg.baselines_dir / PHASE3_MANIFEST
    report = cfg.reports_dir / "baseline_evaluation_report.json"
    preds = cfg.baselines_dir / "test_predictions.csv"
    if not (manifest.exists() and report.exists() and preds.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_baseline_status(config: Phase3Config | None = None) -> dict[str, Any]:
    """Return Phase 3 training readiness and artifact paths."""
    cfg = config or load_phase3_config()
    phase1_ready = _is_phase1_ready(cfg)
    ready = _is_phase3_ready(cfg)
    manifest_data: dict[str, Any] = {}
    if ready:
        manifest_data = json.loads(
            (cfg.baselines_dir / PHASE3_MANIFEST).read_text(encoding="utf-8")
        )

    return {
        "phase1_ready": phase1_ready,
        "baselines_ready": ready,
        "trained_at": manifest_data.get("completed_at"),
        "models": manifest_data.get("models", []),
        "artifacts": {
            "baselines_dir": str(cfg.baselines_dir) if ready else None,
            "evaluation_report": (
                str(cfg.reports_dir / "baseline_evaluation_report.json") if ready else None
            ),
            "test_predictions": (
                str(cfg.baselines_dir / "test_predictions.csv") if ready else None
            ),
        },
    }


def _render_evaluation_markdown(report: dict[str, Any]) -> str:
    split = report["split_metadata"]
    acc_note = report["accuracy_insufficiency"]
    lines = [
        "# Phase 3 Conventional Fraud Detection Baselines — Evaluation Report",
        "",
        f"- **Generated At (UTC):** {report['generated_at']}",
        f"- **Random Seed:** `{report['random_seed']}`",
        f"- **Features Used:** `{split['feature_count']}` (no graph topology; conventional tabular baselines)",
        f"- **Train Split (t{split['train_timestep_range'][0]}–t{split['train_timestep_range'][1]}):** "
        f"{split['train_labeled_rows']:,} labeled ({split['train_illicit']:,} illicit, {split['train_licit']:,} licit)",
        f"- **Validation Split (t{split['val_timestep_range'][0]}–t{split['val_timestep_range'][1]}):** "
        f"{split['val_labeled_rows']:,} labeled ({split['val_illicit']:,} illicit, {split['val_licit']:,} licit)",
        f"- **Held-Out Test Split (t{split['test_timestep_range'][0]}–t{split['test_timestep_range'][1]}):** "
        f"{split['test_labeled_rows']:,} labeled ({split['test_illicit']:,} illicit, {split['test_licit']:,} licit)",
        "",
        "## Why Accuracy Alone Is Insufficient",
        "",
        acc_note["summary"],
        "",
        "## Held-Out Test Model Comparison",
        "",
        "| Model | Val PR-AUC | Tuned Thr | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Test Accuracy | Train Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["models"]:
        tm = m["test_metrics"]
        vm = m["validation_metrics"]
        ru = m["resource_usage"]
        lines.append(
            f"| {m['display_name']} | {vm['pr_auc']:.4f} | {m['selected_threshold']:.4f} | "
            f"{tm['precision']:.4f} | {tm['recall']:.4f} | {tm['f1']:.4f} | "
            f"{tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | {tm['accuracy']:.4f} | "
            f"{ru['tuning_and_training_seconds']:.2f} |"
        )

    lines.extend(["", "## Confusion Matrices (Held-Out Test)", ""])
    for m in report["models"]:
        cm = m["test_metrics"]["confusion_matrix"]
        lines.append(
            f"- **{m['display_name']}**: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}"
        )

    return "\n".join(lines) + "\n"


def run_phase3_baseline_pipeline(config: Phase3Config | None = None) -> dict[str, Any]:
    """Train, tune (train/val only), evaluate (held-out test), and save baseline models."""
    cfg = config or load_phase3_config()
    if not _is_phase1_ready(cfg):
        raise BaselineDataNotReadyError(
            "Phase 1 processed data is missing. Run Phase 1 ingestion first."
        )

    pipeline_start = time.perf_counter()
    logger.info("Starting Phase 3 conventional ML baseline experiment...")

    cfg.baselines_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cfg.baselines_dir / PHASE3_MANIFEST
    manifest_path.unlink(missing_ok=True)

    tx_df = pd.read_csv(cfg.processed_dir / "transactions_clean.csv")
    split_data = prepare_baseline_split_data(tx_df)

    trained: dict[str, TrainedBaselineResult] = train_baseline_suite(
        data=split_data,
        seed=cfg.seed,
        lr_c_grid=cfg.lr_c_grid,
        lr_max_iter=cfg.lr_max_iter,
        rf_grid=cfg.rf_grid,
        xgb_grid=cfg.xgb_grid,
    )

    models_report: list[dict[str, Any]] = []
    pred_cols: dict[str, Any] = {
        "tx_id": split_data.test_all_df["tx_id"].astype("int64"),
        "timestep": split_data.test_all_df["timestep"].astype("int64"),
        "split": split_data.test_all_df["split"].astype(str),
        "label": split_data.test_all_df["label"].astype(str),
        "is_labeled": split_data.test_all_df["is_labeled"].astype(bool),
    }

    for model_key, res in trained.items():
        artifact_path = cfg.baselines_dir / f"{model_key}.joblib"
        artifact_size_kb = _save_joblib_atomically(
            {
                "model_key": model_key,
                "display_name": res.display_name,
                "estimator": res.estimator,
                "threshold": res.selected_threshold,
                "feature_cols": split_data.feature_cols,
                "best_params": res.best_params,
            },
            artifact_path,
        )
        res.resource_usage["artifact_size_kb"] = artifact_size_kb

        pred_cols[f"prob_{model_key}"] = np.round(res.test_all_probs.astype(float), 6)
        pred_cols[f"pred_{model_key}"] = (res.test_all_probs >= res.selected_threshold).astype(int)

        models_report.append(
            {
                "model_key": res.model_key,
                "display_name": res.display_name,
                "best_params": res.best_params,
                "tuning_trials": res.tuning_trials,
                "selected_threshold": res.selected_threshold,
                "validation_metrics": res.validation_metrics,
                "test_metrics": res.test_metrics,
                "test_metrics_at_050": res.test_metrics_at_050,
                "curves": res.curves,
                "resource_usage": res.resource_usage,
                "artifact_filename": artifact_path.name,
            }
        )

    preds_df = pd.DataFrame(pred_cols)
    _write_csv_atomically(preds_df, cfg.baselines_dir / "test_predictions.csv")

    accuracy_note = build_accuracy_insufficiency_explanation(split_data.y_test)
    figure_paths = generate_baseline_figures(
        models_report=models_report,
        test_illicit_rate=accuracy_note["test_illicit_rate"],
        figures_dir=cfg.figures_dir,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": cfg.seed,
        "tuning_protocol": (
            "Chronological train/val/test split. Hyperparameters and classification thresholds "
            "selected strictly by validation PR-AUC and validation F1. Held-out test set evaluated once."
        ),
        "split_metadata": split_data.split_metadata,
        "accuracy_insufficiency": accuracy_note,
        "models": models_report,
        "figures": figure_paths,
        "total_pipeline_seconds": round(time.perf_counter() - pipeline_start, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "baseline_evaluation_report.json",
    )
    _write_text_atomically(
        _render_evaluation_markdown(report),
        cfg.reports_dir / "baseline_evaluation_report.md",
    )

    manifest_payload = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "models": [m["model_key"] for m in models_report],
        "test_labeled_rows": split_data.split_metadata["test_labeled_rows"],
    }
    _write_text_atomically(json.dumps(manifest_payload, indent=2), manifest_path)
    logger.info("Phase 3 baselines completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_baseline_evaluation(config: Phase3Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase3_config()
    report_path = cfg.reports_dir / "baseline_evaluation_report.json"
    if not _is_phase3_ready(cfg) or not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def query_baseline_predictions(
    config: Phase3Config | None = None,
    model_key: str = "xgboost",
    true_label: str | None = None,
    predicted_label: str | None = None,
    is_labeled: bool | None = None,
    tx_id: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    """Query saved held-out test predictions with filtering and pagination."""
    cfg = config or load_phase3_config()
    preds_path = cfg.baselines_dir / "test_predictions.csv"
    if not _is_phase3_ready(cfg) or not preds_path.exists():
        return {"available": False, "model_key": model_key, "total_matching": 0, "limit": limit, "offset": offset, "items": []}

    prob_col = f"prob_{model_key}"
    pred_col = f"pred_{model_key}"
    df = pd.read_csv(preds_path)
    if prob_col not in df.columns or pred_col not in df.columns:
        raise ValueError(f"Unknown baseline model_key '{model_key}'.")

    if tx_id is not None:
        df = df[df["tx_id"] == tx_id]
    if true_label:
        df = df[df["label"] == true_label]
    if is_labeled is not None:
        df = df[df["is_labeled"].astype(bool) == is_labeled]
    if predicted_label == "illicit":
        df = df[df[pred_col] == 1]
    elif predicted_label == "licit":
        df = df[df[pred_col] == 0]

    df = df.sort_values(prob_col, ascending=False)
    total = int(len(df))
    page = df.iloc[offset : offset + limit]

    items = [
        {
            "tx_id": int(row["tx_id"]),
            "timestep": int(row["timestep"]),
            "split": str(row["split"]),
            "true_label": str(row["label"]),
            "is_labeled": bool(row["is_labeled"]),
            "fraud_probability": round(float(row[prob_col]), 6),
            "predicted_label": "illicit" if int(row[pred_col]) == 1 else "licit",
        }
        for _, row in page.iterrows()
    ]
    return {
        "available": True,
        "model_key": model_key,
        "total_matching": total,
        "limit": limit,
        "offset": offset,
        "items": items,
    }


def predict_transaction_with_baselines(
    config: Phase3Config | None = None,
    tx_id: int = 0,
) -> dict[str, Any]:
    """Score a specific transaction across all three saved baseline models."""
    cfg = config or load_phase3_config()
    if not _is_phase3_ready(cfg):
        raise BaselineNotTrainedError(
            "Baseline models are not trained yet. Run Phase 3 training first."
        )

    tx_path = cfg.processed_dir / "transactions_clean.csv"
    row_df = _get_tx_row_fast(tx_path=tx_path, tx_id=tx_id)
    row_meta = row_df.iloc[0]

    manifest_path = cfg.baselines_dir / PHASE3_MANIFEST
    mtime_ns = manifest_path.stat().st_mtime_ns
    cache_key = (str(cfg.baselines_dir.resolve()), mtime_ns)
    with _CACHE_LOCK:
        if cache_key not in _LOADED_MODELS_CACHE:
            loaded_bundle: dict[str, Any] = {}
            for m_key in ("logistic_regression", "random_forest", "xgboost"):
                loaded_bundle[m_key] = joblib.load(cfg.baselines_dir / f"{m_key}.joblib")
            _LOADED_MODELS_CACHE.clear()
            _LOADED_MODELS_CACHE[cache_key] = loaded_bundle
        bundle = _LOADED_MODELS_CACHE[cache_key]
    predictions = []
    for m_key, payload in bundle.items():
        feat_cols = payload["feature_cols"]
        x_vec = row_df[feat_cols].to_numpy(dtype=np.float32)
        prob = float(payload["estimator"].predict_proba(x_vec)[0, 1])
        thr = float(payload["threshold"])
        predictions.append(
            {
                "model_key": m_key,
                "display_name": payload["display_name"],
                "fraud_probability": round(prob, 6),
                "threshold": thr,
                "predicted_label": "illicit" if prob >= thr else "licit",
            }
        )

    return {
        "tx_id": int(row_meta["tx_id"]),
        "timestep": int(row_meta["timestep"]),
        "split": str(row_meta["split"]),
        "true_label": str(row_meta["label"]),
        "is_labeled": bool(row_meta["is_labeled"]),
        "predictions": predictions,
    }
