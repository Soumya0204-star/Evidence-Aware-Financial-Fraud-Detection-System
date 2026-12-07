"""End-to-end Phase 4 GNN training, comparison, prediction, and neighborhood explanation."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import yaml

from ml_engine.evaluation.metrics import build_accuracy_insufficiency_explanation
from ml_engine.models.exceptions import ModelPipelineError
from ml_engine.models.gnn import (
    GATFraudNet,
    GraphSAGEFraudNet,
    TrainedGNNResult,
    prepare_gnn_graphs,
    train_gnn_suite,
)
from ml_engine.models.gnn_visualizer import generate_gnn_figures
from ml_engine.models.pipeline import (
    Phase3Config,
    load_baseline_evaluation,
    load_phase3_config,
    predict_transaction_with_baselines,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE2_MANIFEST = "_phase2_manifest.json"
PHASE4_MANIFEST = "_phase4_manifest.json"

_GNN_RUNTIME_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


class GNNDataNotReadyError(ModelPipelineError):
    """Raised when Phase 2 PyG split graphs are unavailable."""


class GNNNotTrainedError(ModelPipelineError):
    """Raised when GNN inference or explanations are requested before training."""


@dataclass(slots=True)
class Phase4Config:
    """Filesystem paths and hyperparameters for Phase 4 GNN fraud detection."""

    processed_dir: Path
    graphs_splits_dir: Path
    gnn_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    bidirectional_message_passing: bool
    max_epochs: int
    patience: int
    sage_grid: list[dict[str, Any]]
    gat_grid: list[dict[str, Any]]


def load_phase4_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase4Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    models_cfg = raw_cfg.get("models", {})
    gnn_cfg = models_cfg.get("gnn", {})

    processed_dir = root / paths_cfg.get("processed_data_dir", "data/processed")
    graphs_dir = root / paths_cfg.get("graphs_dir", "data/processed/graphs")
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    return Phase4Config(
        processed_dir=processed_dir,
        graphs_splits_dir=graphs_dir / "splits",
        gnn_dir=models_dir / "gnn",
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed=int(models_cfg.get("random_seed", raw_cfg.get("project", {}).get("seed", 42))),
        bidirectional_message_passing=bool(gnn_cfg.get("bidirectional_message_passing", True)),
        max_epochs=int(gnn_cfg.get("max_epochs", 60)),
        patience=int(gnn_cfg.get("patience", 15)),
        sage_grid=list(gnn_cfg.get("graphsage", {}).get("param_grid", [])) or [
            {"hidden_channels": 64, "dropout": 0.30, "lr": 0.005, "weight_decay": 0.0005},
            {"hidden_channels": 128, "dropout": 0.40, "lr": 0.003, "weight_decay": 0.0005},
        ],
        gat_grid=list(gnn_cfg.get("gat", {}).get("param_grid", [])) or [
            {"hidden_per_head": 16, "heads": 4, "dropout": 0.30, "attn_dropout": 0.20, "lr": 0.005, "weight_decay": 0.0005},
            {"hidden_per_head": 24, "heads": 4, "dropout": 0.40, "attn_dropout": 0.20, "lr": 0.003, "weight_decay": 0.0005},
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


def _save_torch_atomically(obj: Any, target_path: Path) -> float:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target_path)
        return round(target_path.stat().st_size / 1024.0, 2)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_csv_chunked_atomically(
    df: pd.DataFrame, target_path: Path, chunksize: int = 20_000
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    total_rows = int(len(df))
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            if total_rows == 0:
                df.to_csv(handle, index=False, header=True, lineterminator="\n")
            else:
                for start in range(0, total_rows, chunksize):
                    end = min(start + chunksize, total_rows)
                    df.iloc[start:end].to_csv(
                        handle,
                        index=False,
                        header=(start == 0),
                        lineterminator="\n",
                    )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_phase2_splits_ready(cfg: Phase4Config) -> bool:
    graphs_dir = cfg.graphs_splits_dir.parent
    return (
        (graphs_dir / PHASE2_MANIFEST).exists()
        and (cfg.graphs_splits_dir / "train_graph.pt").exists()
        and (cfg.graphs_splits_dir / "val_cumulative_graph.pt").exists()
        and (cfg.graphs_splits_dir / "full_graph.pt").exists()
    )


def _is_phase4_ready(cfg: Phase4Config) -> bool:
    manifest = cfg.gnn_dir / PHASE4_MANIFEST
    report = cfg.reports_dir / "gnn_evaluation_report.json"
    preds = cfg.gnn_dir / "gnn_predictions.csv"
    sage_pt = cfg.gnn_dir / "graphsage.pt"
    gat_pt = cfg.gnn_dir / "gat.pt"
    if not (manifest.exists() and report.exists() and preds.exists() and sage_pt.exists() and gat_pt.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_gnn_status(config: Phase4Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase4_config()
    phase2_ready = _is_phase2_splits_ready(cfg)
    gnn_ready = _is_phase4_ready(cfg)
    manifest_data: dict[str, Any] = {}
    if gnn_ready:
        manifest_data = json.loads((cfg.gnn_dir / PHASE4_MANIFEST).read_text(encoding="utf-8"))

    return {
        "phase2_ready": phase2_ready,
        "gnn_ready": gnn_ready,
        "trained_at": manifest_data.get("completed_at"),
        "models": manifest_data.get("models", []),
        "artifacts": {
            "gnn_dir": str(cfg.gnn_dir) if gnn_ready else None,
            "evaluation_report": (
                str(cfg.reports_dir / "gnn_evaluation_report.json") if gnn_ready else None
            ),
            "predictions_csv": (
                str(cfg.gnn_dir / "gnn_predictions.csv") if gnn_ready else None
            ),
        },
    }


def _build_unified_comparison(
    gnn_models: list[dict[str, Any]],
    baseline_report: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    baseline_models = (baseline_report or {}).get("models", [])
    for m in baseline_models:
        tm = m["test_metrics"]
        vm = m["validation_metrics"]
        rows.append(
            {
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "family": "Conventional Tabular ML",
                "val_pr_auc": vm["pr_auc"],
                "selected_threshold": m["selected_threshold"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1": tm["f1"],
                "test_pr_auc": tm["pr_auc"],
                "test_roc_auc": tm["roc_auc"],
                "test_accuracy": tm["accuracy"],
                "train_seconds": m["resource_usage"]["tuning_and_training_seconds"],
                "artifact_size_kb": m["resource_usage"].get("artifact_size_kb"),
            }
        )

    for m in gnn_models:
        tm = m["test_metrics"]
        vm = m["validation_metrics"]
        rows.append(
            {
                "model_key": m["model_key"],
                "display_name": m["display_name"],
                "family": "Graph Neural Network",
                "val_pr_auc": vm["pr_auc"],
                "selected_threshold": m["selected_threshold"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1": tm["f1"],
                "test_pr_auc": tm["pr_auc"],
                "test_roc_auc": tm["roc_auc"],
                "test_accuracy": tm["accuracy"],
                "train_seconds": m["resource_usage"]["tuning_and_training_seconds"],
                "artifact_size_kb": m["resource_usage"].get("artifact_size_kb"),
            }
        )

    best_gnn = max(gnn_models, key=lambda x: x["test_metrics"]["pr_auc"])
    if baseline_models:
        best_base = max(baseline_models, key=lambda x: x["test_metrics"]["pr_auc"])
        gnn_pr = best_gnn["test_metrics"]["pr_auc"]
        base_pr = best_base["test_metrics"]["pr_auc"]
        delta = round(gnn_pr - base_pr, 4)
        if delta > 0:
            summary = (
                f"On the chronological held-out test set, {best_gnn['display_name']} achieved "
                f"PR-AUC={gnn_pr:.4f} (F1={best_gnn['test_metrics']['f1']:.4f}, "
                f"ROC-AUC={best_gnn['test_metrics']['roc_auc']:.4f}), outperforming the strongest "
                f"tabular baseline ({best_base['display_name']}, PR-AUC={base_pr:.4f}) by +{delta:.4f} PR-AUC."
            )
        elif delta < 0:
            summary = (
                f"On the chronological held-out test set, {best_gnn['display_name']} achieved "
                f"PR-AUC={gnn_pr:.4f}, which was {delta:.4f} below {best_base['display_name']} "
                f"(PR-AUC={base_pr:.4f})."
            )
        else:
            summary = (
                f"On the chronological held-out test set, {best_gnn['display_name']} matched "
                f"{best_base['display_name']} at PR-AUC={gnn_pr:.4f}."
            )
    else:
        summary = (
            f"Best GNN on held-out test: {best_gnn['display_name']} "
            f"(PR-AUC={best_gnn['test_metrics']['pr_auc']:.4f}, "
            f"ROC-AUC={best_gnn['test_metrics']['roc_auc']:.4f})."
        )

    return rows, summary


def _render_gnn_markdown(report: dict[str, Any]) -> str:
    split = report["split_metadata"]
    lines = [
        "# Phase 4 Graph Neural Network Fraud Detection — Evaluation Report",
        "",
        f"- **Generated At (UTC):** {report['generated_at']}",
        f"- **Random Seed:** `{report['random_seed']}`",
        f"- **Message Passing Direction:** `{'Bidirectional (to_undirected)' if split['bidirectional_message_passing'] else 'Directed'}`",
        f"- **Class Imbalance Weight (`pos_weight` from train):** `{split['pos_weight']}`",
        f"- **Train Labeled Nodes:** {split['train_labeled_nodes']:,} ({split['train_illicit']:,} illicit, {split['train_licit']:,} licit)",
        f"- **Validation Labeled Nodes:** {split['val_labeled_nodes']:,} ({split['val_illicit']:,} illicit, {split['val_licit']:,} licit)",
        f"- **Held-Out Test Labeled Nodes:** {split['test_labeled_nodes']:,} ({split['test_illicit']:,} illicit, {split['test_licit']:,} licit)",
        "",
        "## Comparison Summary (Measured Held-Out Test Results)",
        "",
        report["comparison_summary"],
        "",
        "## Model Comparison Table (GNNs vs. Conventional Baselines)",
        "",
        "| Model | Family | Val PR-AUC | Thr (Val) | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Test Accuracy | Train (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["comparison_table"]:
        lines.append(
            f"| {row['display_name']} | {row['family']} | {row['val_pr_auc']:.4f} | "
            f"{row['selected_threshold']:.4f} | {row['test_precision']:.4f} | "
            f"{row['test_recall']:.4f} | {row['test_f1']:.4f} | "
            f"{row['test_pr_auc']:.4f} | {row['test_roc_auc']:.4f} | "
            f"{row['test_accuracy']:.4f} | {row['train_seconds']:.2f} |"
        )

    lines.extend(["", "## GNN Confusion Matrices (Held-Out Test)", ""])
    for m in report["models"]:
        cm = m["test_metrics"]["confusion_matrix"]
        lines.append(
            f"- **{m['display_name']}**: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}"
        )

    lines.extend(
        [
            "",
            "## Message Passing & Reliability Separation",
            "",
            report["message_passing_explanation"],
        ]
    )
    return "\n".join(lines) + "\n"


def run_phase4_gnn_pipeline(
    config: Phase4Config | None = None,
    baseline_config: Phase3Config | None = None,
) -> dict[str, Any]:
    """Train, tune (train/val only), evaluate (held-out test), and save GNN models."""
    cfg = config or load_phase4_config()
    if not _is_phase2_splits_ready(cfg):
        raise GNNDataNotReadyError(
            "Phase 2 PyG split graphs are missing. Run Phase 2 graph builder first."
        )

    pipeline_start = time.perf_counter()
    logger.info("Starting Phase 4 GNN training & evaluation pipeline...")

    cfg.gnn_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cfg.gnn_dir / PHASE4_MANIFEST
    manifest_path.unlink(missing_ok=True)

    train_graph: Data = torch.load(cfg.graphs_splits_dir / "train_graph.pt", weights_only=False)
    val_graph: Data = torch.load(cfg.graphs_splits_dir / "val_cumulative_graph.pt", weights_only=False)
    full_graph: Data = torch.load(cfg.graphs_splits_dir / "full_graph.pt", weights_only=False)

    prepared = prepare_gnn_graphs(
        train_data=train_graph,
        val_data=val_graph,
        full_data=full_graph,
        bidirectional=cfg.bidirectional_message_passing,
    )

    trained: dict[str, TrainedGNNResult] = train_gnn_suite(
        graphs=prepared,
        seed=cfg.seed,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        sage_grid=cfg.sage_grid,
        gat_grid=cfg.gat_grid,
    )

    # Build full prediction export aligned with full_graph node ordering
    y_int = prepared.full_data.y.numpy()
    int_to_label = {0: "licit", 1: "illicit", -1: "unknown"}
    split_names = np.where(
        prepared.full_data.train_mask.numpy(),
        "train",
        np.where(prepared.full_data.val_mask.numpy(), "val", "test"),
    )
    pred_cols: dict[str, Any] = {
        "tx_id": prepared.full_data.tx_id.numpy(),
        "timestep": prepared.full_data.timestep.numpy(),
        "split": split_names,
        "label": [int_to_label.get(int(v), "unknown") for v in y_int],
        "is_labeled": prepared.full_data.labeled_mask.numpy(),
    }

    gnn_models_report: list[dict[str, Any]] = []
    for model_key, res in trained.items():
        ckpt_path = cfg.gnn_dir / f"{model_key}.pt"
        ckpt_kb = _save_torch_atomically(
            {
                "model_key": model_key,
                "display_name": res.display_name,
                "state_dict": res.state_dict,
                "model_init_kwargs": res.model_init_kwargs,
                "best_params": res.best_params,
                "threshold": res.selected_threshold,
                "feature_mean": prepared.feature_mean,
                "feature_std": prepared.feature_std,
                "bidirectional": cfg.bidirectional_message_passing,
            },
            ckpt_path,
        )
        res.resource_usage["artifact_size_kb"] = ckpt_kb

        pred_cols[f"prob_{model_key}"] = np.round(res.full_probs.astype(float), 6)
        pred_cols[f"pred_{model_key}"] = (res.full_probs >= res.selected_threshold).astype(int)

        gnn_models_report.append(
            {
                "model_key": res.model_key,
                "display_name": res.display_name,
                "best_params": res.best_params,
                "best_epoch": res.best_epoch,
                "tuning_trials": res.tuning_trials,
                "training_history": res.training_history,
                "selected_threshold": res.selected_threshold,
                "validation_metrics": res.validation_metrics,
                "test_metrics": res.test_metrics,
                "test_metrics_at_050": res.test_metrics_at_050,
                "curves": res.curves,
                "resource_usage": res.resource_usage,
                "checkpoint_filename": ckpt_path.name,
            }
        )

    preds_df = pd.DataFrame(pred_cols)
    _write_csv_chunked_atomically(preds_df, cfg.gnn_dir / "gnn_predictions.csv")

    base_cfg = baseline_config or load_phase3_config(
        base_dir=cfg.processed_dir.parent.parent if cfg.processed_dir.name == "processed" else None
    )
    baseline_report = load_baseline_evaluation(base_cfg)
    comparison_rows, comparison_summary = _build_unified_comparison(
        gnn_models_report, baseline_report
    )

    test_eval_mask = (prepared.full_data.test_mask & prepared.full_data.labeled_mask).numpy()
    y_test_np = prepared.full_data.y.numpy()[test_eval_mask]
    accuracy_note = build_accuracy_insufficiency_explanation(y_test_np)

    figure_paths = generate_gnn_figures(
        gnn_models=gnn_models_report,
        comparison_rows=comparison_rows,
        baseline_models=(baseline_report or {}).get("models", []),
        test_illicit_rate=accuracy_note["test_illicit_rate"],
        figures_dir=cfg.figures_dir,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": cfg.seed,
        "tuning_protocol": (
            "Train on train_graph.pt (t1-t34); tune hyperparameters, early stopping, and "
            "decision thresholds strictly on val_cumulative_graph.pt (t35-t42); evaluate once "
            "on held-out test nodes in full_graph.pt (t43-t49). Unknown (-1) labels excluded from loss."
        ),
        "message_passing_explanation": (
            "Each GNN layer updates a transaction's embedding by aggregating transformed features "
            "from its connected neighbor transactions in the payment graph. GraphSAGE uses uniform "
            "mean neighborhood aggregation paired with a skip projection, whereas GAT computes learned "
            "edge attention coefficients (alpha_ij) to weight which neighboring transactions matter most. "
            "Note: predicted fraud probability measures model risk score only; evidence reliability under "
            "partial observability is assessed separately in Phase 5."
        ),
        "split_metadata": prepared.split_metadata,
        "accuracy_insufficiency": accuracy_note,
        "models": gnn_models_report,
        "comparison_table": comparison_rows,
        "comparison_summary": comparison_summary,
        "figures": figure_paths,
        "total_pipeline_seconds": round(time.perf_counter() - pipeline_start, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "gnn_evaluation_report.json",
    )
    _write_text_atomically(
        _render_gnn_markdown(report),
        cfg.reports_dir / "gnn_evaluation_report.md",
    )

    manifest_payload = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "models": [m["model_key"] for m in gnn_models_report],
        "test_labeled_nodes": prepared.split_metadata["test_labeled_nodes"],
    }
    _write_text_atomically(json.dumps(manifest_payload, indent=2), manifest_path)
    logger.info("Phase 4 GNN pipeline completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_gnn_evaluation(config: Phase4Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase4_config()
    path = cfg.reports_dir / "gnn_evaluation_report.json"
    if not _is_phase4_ready(cfg) or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def query_gnn_predictions(
    config: Phase4Config | None = None,
    model_key: str = "gat",
    split: str | None = "test",
    true_label: str | None = None,
    predicted_label: str | None = None,
    tx_id: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    cfg = config or load_phase4_config()
    preds_path = cfg.gnn_dir / "gnn_predictions.csv"
    if not _is_phase4_ready(cfg) or not preds_path.exists():
        return {
            "available": False,
            "model_key": model_key,
            "total_matching": 0,
            "limit": limit,
            "offset": offset,
            "items": [],
        }

    prob_col = f"prob_{model_key}"
    pred_col = f"pred_{model_key}"
    df = pd.read_csv(preds_path)
    if prob_col not in df.columns or pred_col not in df.columns:
        raise ValueError(f"Unknown GNN model_key '{model_key}'.")

    if split:
        df = df[df["split"] == split]
    if tx_id is not None:
        df = df[df["tx_id"] == tx_id]
    if true_label:
        df = df[df["label"] == true_label]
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
            "evidence_reliability": {
                "status": "not_assessed",
                "score": None,
                "note": "Pending Phase 5 (Evidence Reliability Engine)",
            },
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


def _load_gnn_runtime(cfg: Phase4Config) -> dict[str, Any]:
    if not _is_phase4_ready(cfg):
        raise GNNNotTrainedError("GNN models are not trained yet. Run Phase 4 training first.")

    manifest_path = cfg.gnn_dir / PHASE4_MANIFEST
    mtime_ns = manifest_path.stat().st_mtime_ns
    cache_key = (str(cfg.gnn_dir.resolve()), mtime_ns)
    if cache_key in _GNN_RUNTIME_CACHE:
        return _GNN_RUNTIME_CACHE[cache_key]

    full_graph: Data = torch.load(cfg.graphs_splits_dir / "full_graph.pt", weights_only=False)
    tx_ids = full_graph.tx_id.numpy().tolist()
    tx_to_idx = {int(tx): idx for idx, tx in enumerate(tx_ids)}

    # Build undirected adjacency list for fast k-hop local extraction
    edge_np = full_graph.edge_index.numpy()
    directed_edges = list(zip(edge_np[0].tolist(), edge_np[1].tolist()))
    adj: dict[int, list[int]] = {}
    for u, v in directed_edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    models_bundle: dict[str, Any] = {}
    for m_key, cls_ref in (("graphsage", GraphSAGEFraudNet), ("gat", GATFraudNet)):
        ckpt = torch.load(cfg.gnn_dir / f"{m_key}.pt", weights_only=False)
        model = cls_ref(**ckpt["model_init_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models_bundle[m_key] = {
            "model": model,
            "threshold": float(ckpt["threshold"]),
            "display_name": ckpt["display_name"],
            "feature_mean": ckpt["feature_mean"].float(),
            "feature_std": ckpt["feature_std"].float(),
            "bidirectional": bool(ckpt.get("bidirectional", True)),
        }

    preds_df = pd.read_csv(cfg.gnn_dir / "gnn_predictions.csv").set_index("tx_id")

    runtime = {
        "full_graph": full_graph,
        "tx_to_idx": tx_to_idx,
        "adj": adj,
        "models": models_bundle,
        "preds_df": preds_df,
    }
    _GNN_RUNTIME_CACHE.clear()
    _GNN_RUNTIME_CACHE[cache_key] = runtime
    return runtime


def predict_transaction_gnn_and_baselines(
    config: Phase4Config | None = None,
    tx_id: int = 0,
    baseline_config: Phase3Config | None = None,
) -> dict[str, Any]:
    """Return GNN + optional baseline fraud probabilities separately from reliability."""
    cfg = config or load_phase4_config()
    runtime = _load_gnn_runtime(cfg)
    preds_df: pd.DataFrame = runtime["preds_df"]
    if tx_id not in preds_df.index:
        raise KeyError(f"Transaction ID {tx_id} was not found in the transaction graph.")

    row = preds_df.loc[tx_id]
    gnn_scores = []
    for m_key in ("graphsage", "gat"):
        bundle = runtime["models"][m_key]
        prob = float(row[f"prob_{m_key}"])
        thr = float(bundle["threshold"])
        gnn_scores.append(
            {
                "model_key": m_key,
                "display_name": bundle["display_name"],
                "family": "Graph Neural Network",
                "fraud_probability": round(prob, 6),
                "threshold": thr,
                "predicted_label": "illicit" if prob >= thr else "licit",
            }
        )

    baseline_scores: list[dict[str, Any]] = []
    try:
        base_cfg = baseline_config or load_phase3_config()
        base_res = predict_transaction_with_baselines(config=base_cfg, tx_id=tx_id)
        for p in base_res["predictions"]:
            baseline_scores.append({**p, "family": "Conventional Tabular ML"})
    except Exception:
        baseline_scores = []

    return {
        "tx_id": int(tx_id),
        "timestep": int(row["timestep"]),
        "split": str(row["split"]),
        "true_label": str(row["label"]),
        "is_labeled": bool(row["is_labeled"]),
        "gnn_predictions": gnn_scores,
        "baseline_predictions": baseline_scores,
        "evidence_reliability": {
            "status": "not_assessed",
            "reliability_score": None,
            "is_reliability_computed": False,
            "note": (
                "Fraud probability is a raw model risk score, not an evidence reliability "
                "measure. Reliability under partial observability will be assessed in Phase 5."
            ),
        },
    }


def explain_transaction_neighborhood(
    config: Phase4Config | None = None,
    tx_id: int = 0,
    model_key: str = "gat",
    hops: int = 2,
    max_nodes: int = 60,
) -> dict[str, Any]:
    """Compute local k-hop subgraph explanation with GAT attention or SAGE gradient sensitivity."""
    cfg = config or load_phase4_config()
    runtime = _load_gnn_runtime(cfg)
    if model_key not in runtime["models"]:
        raise ValueError(f"Unknown GNN model_key '{model_key}'.")

    tx_to_idx: dict[int, int] = runtime["tx_to_idx"]
    if tx_id not in tx_to_idx:
        raise KeyError(f"Transaction ID {tx_id} was not found in the transaction graph.")

    full_graph: Data = runtime["full_graph"]
    adj: dict[int, list[int]] = runtime["adj"]
    center_idx = tx_to_idx[tx_id]
    center_t = int(full_graph.timestep[center_idx].item())

    # Extract causal k-hop neighborhood (strictly timestep <= center_t)
    visited = {center_idx}
    ordered_global = [center_idx]
    queue: deque[tuple[int, int]] = deque([(center_idx, 0)])
    while queue and len(ordered_global) < max_nodes:
        cur, depth = queue.popleft()
        if depth >= hops:
            continue
        for nbr in adj.get(cur, []):
            if nbr in visited:
                continue
            if int(full_graph.timestep[nbr].item()) > center_t:
                continue
            visited.add(nbr)
            ordered_global.append(nbr)
            queue.append((nbr, depth + 1))
            if len(ordered_global) >= max_nodes:
                break

    global_to_local = {g_idx: l_idx for l_idx, g_idx in enumerate(ordered_global)}
    edge_np = full_graph.edge_index.numpy()
    local_src: list[int] = []
    local_dst: list[int] = []
    for u_g, v_g in zip(edge_np[0].tolist(), edge_np[1].tolist()):
        if u_g in global_to_local and v_g in global_to_local:
            local_src.append(global_to_local[u_g])
            local_dst.append(global_to_local[v_g])

    if local_src:
        directed_local_edge_index = torch.tensor([local_src, local_dst], dtype=torch.long)
    else:
        directed_local_edge_index = torch.empty((2, 0), dtype=torch.long)

    bundle = runtime["models"][model_key]
    model = bundle["model"]
    x_sub = (
        full_graph.x[ordered_global].float() - bundle["feature_mean"]
    ) / bundle["feature_std"]

    mp_edge_index = (
        to_undirected(directed_local_edge_index, num_nodes=len(ordered_global))
        if bundle["bidirectional"] and directed_local_edge_index.numel() > 0
        else directed_local_edge_index
    )

    # 1. Gradient-based neighbor feature influence on center node logit
    x_grad = x_sub.clone().detach().requires_grad_(True)
    logits = model(x_grad, mp_edge_index)
    center_logit = logits[0]
    model.zero_grad()
    center_logit.backward()
    grad_norms = x_grad.grad.detach().norm(p=2, dim=1).numpy()
    max_grad = float(np.max(grad_norms)) if grad_norms.size > 0 else 1.0
    norm_importance = (grad_norms / max(max_grad, 1e-8)).tolist()

    # 2. GAT learned edge attention weights when model_key == 'gat'
    edge_attention_map: dict[tuple[int, int], float] = {}
    if model_key == "gat" and isinstance(model, GATFraudNet):
        with torch.no_grad():
            _, attn_info = model.forward_with_attention(
                x_sub, mp_edge_index, return_attention=True
            )
        if attn_info is not None:
            att_edges, att_weights = attn_info
            att_arr = att_edges.numpy()
            w_arr = att_weights.mean(dim=-1).numpy()
            for u_l, v_l, w in zip(att_arr[0].tolist(), att_arr[1].tolist(), w_arr.tolist()):
                if u_l != v_l:
                    key = (min(u_l, v_l), max(u_l, v_l))
                    edge_attention_map[key] = max(edge_attention_map.get(key, 0.0), float(w))

    preds_df: pd.DataFrame = runtime["preds_df"]
    int_to_label = {0: "licit", 1: "illicit", -1: "unknown"}

    nodes_out = []
    for l_idx, g_idx in enumerate(ordered_global):
        n_tx = int(full_graph.tx_id[g_idx].item())
        n_ts = int(full_graph.timestep[g_idx].item())
        n_y = int(full_graph.y[g_idx].item())
        n_prob = float(preds_df.loc[n_tx, f"prob_{model_key}"]) if n_tx in preds_df.index else 0.0
        nodes_out.append(
            {
                "tx_id": n_tx,
                "timestep": n_ts,
                "label": int_to_label.get(n_y, "unknown"),
                "fraud_probability": round(n_prob, 6),
                "importance_score": round(float(norm_importance[l_idx]), 4),
                "is_center": (l_idx == 0),
            }
        )

    edges_out = []
    for s_l, d_l in zip(local_src, local_dst):
        s_tx = int(full_graph.tx_id[ordered_global[s_l]].item())
        d_tx = int(full_graph.tx_id[ordered_global[d_l]].item())
        attn_val = edge_attention_map.get((min(s_l, d_l), max(s_l, d_l)))
        # Fall back to endpoint gradient importance when GAT attention isn't present (GraphSAGE)
        weight_val = (
            round(attn_val, 4)
            if attn_val is not None
            else round(float(max(norm_importance[s_l], norm_importance[d_l])), 4)
        )
        edges_out.append(
            {
                "id": f"{s_tx}->{d_tx}",
                "source": s_tx,
                "target": d_tx,
                "importance_weight": weight_val,
                "weight_type": "gat_attention" if attn_val is not None else "sage_gradient_influence",
            }
        )

    neighbors_sorted = sorted(
        [n for n in nodes_out if not n["is_center"]],
        key=lambda n: n["importance_score"],
        reverse=True,
    )

    center_row = preds_df.loc[tx_id]
    center_prob = float(center_row[f"prob_{model_key}"])
    thr = float(bundle["threshold"])

    return {
        "tx_id": int(tx_id),
        "model_key": model_key,
        "display_name": bundle["display_name"],
        "explanation_method": (
            "GAT Layer-2 Attention Weights + Input Gradient Sensitivity"
            if model_key == "gat"
            else "GraphSAGE Neighbor Feature-Gradient Sensitivity"
        ),
        "fraud_probability": round(center_prob, 6),
        "threshold": thr,
        "predicted_label": "illicit" if center_prob >= thr else "licit",
        "true_label": str(center_row["label"]),
        "evidence_reliability": {
            "status": "not_assessed",
            "reliability_score": None,
            "note": "Pending Phase 5 (Evidence Reliability Engine)",
        },
        "nodes": nodes_out,
        "edges": edges_out,
        "top_contributing_neighbors": neighbors_sorted[:8],
    }
