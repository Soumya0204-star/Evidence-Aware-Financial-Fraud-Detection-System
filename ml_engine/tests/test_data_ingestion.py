"""Synthetic unit tests for Phase 1 ingestion, validation, leakage checks, and audit."""

import csv
import json
from pathlib import Path
import sys
import warnings

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.data_ingestion import (  # noqa: E402
    DatasetNotFoundError,
    DatasetValidationError,
    Phase1Config,
    TemporalLeakageError,
    get_dataset_status,
    query_processed_transactions,
    run_phase1_pipeline,
)
from ml_engine.data_ingestion.leakage import verify_no_temporal_leakage  # noqa: E402


def _make_config(tmp_path: Path) -> Phase1Config:
    return Phase1Config(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
        elliptic_filenames={
            "features": "elliptic_txs_features.csv",
            "classes": "elliptic_txs_classes.csv",
            "edgelist": "elliptic_txs_edgelist.csv",
        },
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        unknown_codes={"unknown", "3", "-1", "unlabeled"},
        illicit_codes={"1", "illicit", "fraud"},
        licit_codes={"2", "licit", "legitimate"},
    )


def _write_valid_synthetic_elliptic(raw_dir: Path, headerless_features: bool = True) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    # 10 transactions across 5 timesteps (1..5), 4 anonymized numeric features
    rows = [
        [101, 1, 1.0, 2.0, 3.0, 4.0],
        [102, 1, 1.5, 2.5, 3.5, 4.5],
        [103, 2, 2.0, 3.0, 4.0, 5.0],
        [104, 2, 2.5, 3.5, 4.5, 5.5],
        [105, 3, 3.0, 4.0, 5.0, 6.0],
        [106, 3, 3.5, 4.5, 5.5, 6.5],
        [107, 4, 100.0, 200.0, 300.0, 400.0],
        [108, 4, 110.0, 210.0, 310.0, 410.0],
        [109, 5, 120.0, 220.0, 320.0, 420.0],
        [110, 5, 130.0, 230.0, 330.0, 430.0],
    ]
    with (raw_dir / "elliptic_txs_features.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not headerless_features:
            writer.writerow(["txId", "Time step", "f1", "f2", "f3", "f4"])
        writer.writerows(rows)

    with (raw_dir / "elliptic_txs_classes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId", "class"])
        writer.writerows(
            [
                [101, "1"],
                [102, "2"],
                [103, "unknown"],
                [104, "2"],
                [105, "1"],
                [106, "unknown"],
                [107, "2"],
                [108, "unknown"],
                [109, "1"],
                [110, "2"],
            ]
        )

    with (raw_dir / "elliptic_txs_edgelist.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId1", "txId2"])
        writer.writerows(
            [
                [101, 102],
                [103, 104],
                [105, 106],
                [107, 108],
                [109, 110],
                [106, 107],  # cross-timestep & cross-split edge
            ]
        )


@pytest.mark.parametrize("headerless", [True, False])
def test_valid_pipeline_execution_and_artifacts(tmp_path: Path, headerless: bool) -> None:
    cfg = _make_config(tmp_path)
    _write_valid_synthetic_elliptic(cfg.raw_dir, headerless_features=headerless)

    status = get_dataset_status(cfg)
    assert status["raw_files"]["all_present"] is True

    audit = run_phase1_pipeline(cfg)
    assert audit["summary_metrics"]["clean_transactions"] == 10
    assert audit["summary_metrics"]["illicit_count"] == 3
    assert audit["summary_metrics"]["licit_count"] == 4
    assert audit["summary_metrics"]["unknown_count"] == 3
    assert audit["summary_metrics"]["feature_count"] == 4
    assert audit["leakage_checks"]["chronological_ordering_verified"] is True
    assert audit["leakage_checks"]["disjoint_timesteps_verified"] is True

    # Unknown labels must never be marked as labeled or coerced to licit
    clean_tx = pd.read_csv(cfg.processed_dir / "transactions_clean.csv")
    unknown_rows = clean_tx[clean_tx["label"] == "unknown"]
    assert len(unknown_rows) == 3
    assert bool(unknown_rows["is_labeled"].any()) is False

    # Verify files & charts exist
    assert (cfg.processed_dir / "edges_clean.csv").exists()
    assert (cfg.processed_dir / "data_dictionary.json").exists()
    assert (cfg.reports_dir / "dataset_audit_report.json").exists()
    assert (cfg.reports_dir / "dataset_audit_report.md").exists()
    for fig_name in (
        "class_distribution.png",
        "missing_values_summary.png",
        "timestep_distribution.png",
    ):
        assert (cfg.figures_dir / fig_name).exists()

    data_dict = json.loads((cfg.processed_dir / "data_dictionary.json").read_text(encoding="utf-8"))
    assert data_dict["source_headers"]["features_header_detected"] is (not headerless)
    assert any(u["status"] == "NOT_PRESENT_IN_DATASET" for u in data_dict["unavailable_fields"])


def test_missing_raw_files_raises_not_found(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    status = get_dataset_status(cfg)
    assert status["raw_files"]["all_present"] is False

    with pytest.raises(DatasetNotFoundError):
        run_phase1_pipeline(cfg)


def test_malformed_csv_and_non_numeric_features_rejected(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _write_valid_synthetic_elliptic(cfg.raw_dir)
    # Overwrite features with corrupted non-numeric feature value
    (cfg.raw_dir / "elliptic_txs_features.csv").write_text(
        "txId,timestep,f1,f2\n101,1,bad_string,2.0\n102,2,1.0,3.0\n103,3,2.0,4.0\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError):
        run_phase1_pipeline(cfg)

    # Empty file test
    (cfg.raw_dir / "elliptic_txs_features.csv").write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        run_phase1_pipeline(cfg)


def test_duplicates_and_orphan_edges_cleaned_and_audited(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _write_valid_synthetic_elliptic(cfg.raw_dir, headerless_features=True)

    # Append exact duplicate transaction and duplicate + orphan + self-loop edges
    with (cfg.raw_dir / "elliptic_txs_features.csv").open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([101, 1, 1.0, 2.0, 3.0, 4.0])
    with (cfg.raw_dir / "elliptic_txs_edgelist.csv").open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([101, 102])       # duplicate edge
        writer.writerow([101, 999999])    # orphan edge
        writer.writerow([102, 102])       # self-loop

    audit = run_phase1_pipeline(cfg)
    quality = audit["validation"]["quality_checks"]
    prep = audit["preprocessing"]

    assert quality["duplicate_tx_ids_in_features"] == 1
    assert quality["duplicate_edges"] == 1
    assert quality["orphan_edges_count"] == 1
    assert quality["self_loop_edges_count"] == 1
    assert prep["dropped_duplicate_transactions"] == 1
    assert prep["duplicate_edges_dropped"] == 1
    assert prep["orphan_edges_dropped"] == 1


def test_unexpected_label_code_rejected(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _write_valid_synthetic_elliptic(cfg.raw_dir)
    with (cfg.raw_dir / "elliptic_txs_classes.csv").open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([110, "corrupted_label_99"])

    with pytest.raises(DatasetValidationError):
        run_phase1_pipeline(cfg)


def test_train_only_imputation_prevents_test_leakage(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _write_valid_synthetic_elliptic(cfg.raw_dir, headerless_features=False)

    # Inject a missing value in train (tx 102) and huge extreme values in test (tx 109, 110)
    feat_path = cfg.raw_dir / "elliptic_txs_features.csv"
    df = pd.read_csv(feat_path)
    df.loc[df["txId"] == 102, "f1"] = float("nan")
    df.loc[df["txId"] == 109, "f1"] = 999999.0
    df.loc[df["txId"] == 110, "f1"] = 999999.0
    df.to_csv(feat_path, index=False)

    audit = run_phase1_pipeline(cfg)
    assert audit["preprocessing"]["imputed_feature_cells_using_train_median"] == 1

    clean_tx = pd.read_csv(cfg.processed_dir / "transactions_clean.csv")
    imputed_val = float(clean_tx.loc[clean_tx["tx_id"] == 102, "feat_1"].iloc[0])
    # Train non-null f1 values are [1.0, 2.0, 2.5, 3.0, 3.5] -> median is 2.5 (never influenced by 999999.0 in test)
    assert imputed_val == pytest.approx(2.5)


def test_temporal_leakage_guard_catches_overlap() -> None:
    bad_tx = pd.DataFrame(
        {
            "tx_id": [1, 2, 3],
            "timestep": [5, 3, 6],  # train has t=5 while val has t=3 -> leakage!
            "split": ["train", "val", "test"],
        }
    )
    bad_edges = pd.DataFrame({"src_tx_id": [1], "dst_tx_id": [2]})
    with pytest.raises(TemporalLeakageError):
        verify_no_temporal_leakage(bad_tx, bad_edges)


def test_wide_feature_table_emits_no_performance_warning_and_writes_chunked(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cfg.csv_chunksize = 3
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)

    # 12 rows x 170 features (exceeds Pandas' ~100-block fragmentation threshold)
    n_features = 170
    rows = []
    classes = []
    for idx in range(1, 13):
        ts = ((idx - 1) // 2) + 1  # timesteps 1..6
        tx_id = 5000 - idx  # reverse tx_id order to also exercise sorting
        feats = [float(idx) + (j * 0.01) for j in range(n_features)]
        rows.append([tx_id, ts, *feats])
        classes.append([tx_id, "1" if idx % 3 == 0 else ("2" if idx % 3 == 1 else "unknown")])

    with (cfg.raw_dir / "elliptic_txs_features.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    with (cfg.raw_dir / "elliptic_txs_classes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId", "class"])
        writer.writerows(classes)
    with (cfg.raw_dir / "elliptic_txs_edgelist.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["txId1", "txId2"])
        writer.writerows([[4999, 4998], [4997, 4996]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pd.errors.PerformanceWarning)
        audit = run_phase1_pipeline(cfg)

    perf_warnings = [
        w for w in caught if issubclass(w.category, pd.errors.PerformanceWarning)
    ]
    assert perf_warnings == []
    assert audit["summary_metrics"]["clean_transactions"] == 12
    assert audit["summary_metrics"]["feature_count"] == n_features

    clean_tx = pd.read_csv(cfg.processed_dir / "transactions_clean.csv")
    assert len(clean_tx) == 12
    assert list(clean_tx.columns[:5]) == ["tx_id", "timestep", "split", "label", "is_labeled"]
    assert clean_tx["feat_170"].iloc[0] == pytest.approx(2.0 + 169 * 0.01)
    assert list(cfg.processed_dir.glob("*.tmp")) == []


def test_interrupted_partial_outputs_are_not_treated_as_ready(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    # Simulate an interrupted write leaving only a partial transactions_clean.csv (no manifest)
    (cfg.processed_dir / "transactions_clean.csv").write_text(
        "tx_id,timestep,split,label,is_labeled,feat_1\n101,1,train,illicit,True,1.0\n",
        encoding="utf-8",
    )

    status = get_dataset_status(cfg)
    assert status["processed_available"] is False
    assert status["audit_report_available"] is False

    tx_query = query_processed_transactions(cfg)
    assert tx_query["available"] is False
    assert tx_query["items"] == []
