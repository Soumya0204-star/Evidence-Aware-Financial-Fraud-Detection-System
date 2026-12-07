"""Unit tests for Phase 3 conventional ML baselines, leakage guards, and metrics."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.evaluation.metrics import (  # noqa: E402
    build_accuracy_insufficiency_explanation,
    compute_classification_metrics,
)
from ml_engine.models import (  # noqa: E402
    BaselineDataNotReadyError,
    Phase3Config,
    get_baseline_status,
    predict_transaction_with_baselines,
    prepare_baseline_split_data,
    query_baseline_predictions,
    run_phase3_baseline_pipeline,
)
from ml_engine.models.exceptions import ModelPipelineError  # noqa: E402


def _write_synthetic_processed_txs(processed_dir: Path, n_per_split: int = 40) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    tx_counter = 100
    for split, timesteps in (("train", [1, 2]), ("val", [3]), ("test", [4])):
        for i in range(n_per_split):
            tx_counter += 1
            t = timesteps[i % len(timesteps)]
            # Keep ~20% unknown, ~20% illicit, ~60% licit so all splits have both classes
            if i % 5 == 0:
                lbl = "unknown"
                is_lbl = False
                signal = rng.normal(0.0, 1.0, size=6)
            elif i % 5 == 1:
                lbl = "illicit"
                is_lbl = True
                signal = rng.normal(2.2, 0.8, size=6)
            else:
                lbl = "licit"
                is_lbl = True
                signal = rng.normal(-1.2, 0.8, size=6)
            rows.append(
                {
                    "tx_id": tx_counter,
                    "timestep": t,
                    "split": split,
                    "label": lbl,
                    "is_labeled": is_lbl,
                    **{f"feat_{j + 1}": float(signal[j]) for j in range(6)},
                }
            )
    pd.DataFrame(rows).to_csv(processed_dir / "transactions_clean.csv", index=False)
    (processed_dir / "_phase1_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )


def _make_phase3_config(tmp_path: Path) -> Phase3Config:
    return Phase3Config(
        processed_dir=tmp_path / "processed",
        baselines_dir=tmp_path / "processed" / "models" / "baselines",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
        lr_c_grid=[0.1, 1.0],
        lr_max_iter=300,
        rf_grid=[{"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 1}],
        xgb_grid=[
            {
                "n_estimators": 20,
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
            }
        ],
    )


def test_prepare_split_excludes_unknown_and_rejects_leakage(tmp_path: Path) -> None:
    _write_synthetic_processed_txs(tmp_path / "processed")
    df = pd.read_csv(tmp_path / "processed" / "transactions_clean.csv")
    split_data = prepare_baseline_split_data(df)

    # 20% of 40 rows are unknown -> 32 labeled per split
    assert len(split_data.y_train) == 32
    assert len(split_data.y_val) == 32
    assert len(split_data.y_test) == 32
    assert len(split_data.test_all_df) == 40
    assert set(np.unique(split_data.y_train)).issubset({0, 1})

    # Corrupt split ordering -> must raise ModelPipelineError
    df_bad = df.copy()
    df_bad.loc[df_bad["split"] == "val", "timestep"] = 1
    with pytest.raises(ModelPipelineError):
        prepare_baseline_split_data(df_bad)


def test_accuracy_insufficiency_explains_imbalanced_baseline() -> None:
    y_test = np.array([0] * 95 + [1] * 5)
    note = build_accuracy_insufficiency_explanation(y_test)
    assert note["test_illicit_rate"] == pytest.approx(0.05)
    assert note["trivial_all_licit_accuracy"] == pytest.approx(0.95)
    assert note["trivial_all_licit_recall"] == 0.0

    metrics = compute_classification_metrics(y_test, np.zeros_like(y_test, dtype=float), threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(0.95)
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_full_phase3_baseline_pipeline_and_inference(tmp_path: Path) -> None:
    cfg = _make_phase3_config(tmp_path)
    with pytest.raises(BaselineDataNotReadyError):
        run_phase3_baseline_pipeline(cfg)

    _write_synthetic_processed_txs(cfg.processed_dir, n_per_split=50)
    report = run_phase3_baseline_pipeline(cfg)

    status = get_baseline_status(cfg)
    assert status["baselines_ready"] is True
    assert set(status["models"]) == {"logistic_regression", "random_forest", "xgboost"}

    assert len(report["models"]) == 3
    for model_entry in report["models"]:
        assert (cfg.baselines_dir / model_entry["artifact_filename"]).exists()
        assert 0.0 <= model_entry["test_metrics"]["pr_auc"] <= 1.0
        assert 0.0 <= model_entry["test_metrics"]["roc_auc"] <= 1.0
        assert model_entry["resource_usage"]["tuning_and_training_seconds"] >= 0.0

    for fig_name in (
        "baseline_pr_curves.png",
        "baseline_confusion_matrices.png",
        "baseline_model_comparison.png",
    ):
        assert (cfg.figures_dir / fig_name).exists()

    preds = query_baseline_predictions(cfg, model_key="xgboost", limit=10)
    assert preds["available"] is True
    assert preds["total_matching"] == 50

    sample_tx_id = preds["items"][0]["tx_id"]
    scored = predict_transaction_with_baselines(cfg, tx_id=sample_tx_id)
    assert scored["tx_id"] == sample_tx_id
    assert len(scored["predictions"]) == 3
