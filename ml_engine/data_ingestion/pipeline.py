"""End-to-end Phase 1 dataset ingestion, validation, audit, and query utilities."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

import pandas as pd
import yaml

from ml_engine.data_ingestion.auditor import (
    build_audit_report,
    build_data_dictionary,
    render_audit_markdown,
)
from ml_engine.data_ingestion.loader import (
    DEFAULT_ELLIPTIC_FILES,
    DatasetFileDiscovery,
    load_raw_elliptic_tables,
    locate_elliptic_files,
)
from ml_engine.data_ingestion.preprocessor import preprocess_elliptic_tables
from ml_engine.data_ingestion.validator import (
    DEFAULT_ILLICIT_CODES,
    DEFAULT_LICIT_CODES,
    DEFAULT_UNKNOWN_CODES,
    validate_elliptic_tables,
)
from ml_engine.data_ingestion.visualizer import generate_audit_figures

logger = logging.getLogger(__name__)

_TX_QUERY_LOCK = threading.RLock()
_TX_QUERY_CACHE: dict[tuple[str, int], dict[str, Any]] = {}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
MANIFEST_FILENAME = "_phase1_manifest.json"
DEFAULT_CSV_CHUNKSIZE = 20_000


@dataclass(slots=True)
class Phase1Config:
    """Resolved filesystem paths and preprocessing settings for Phase 1."""

    raw_dir: Path
    processed_dir: Path
    reports_dir: Path
    figures_dir: Path
    elliptic_filenames: dict[str, str]
    train_ratio: float
    val_ratio: float
    test_ratio: float
    unknown_codes: set[str]
    illicit_codes: set[str]
    licit_codes: set[str]
    csv_chunksize: int = DEFAULT_CSV_CHUNKSIZE


def load_phase1_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase1Config:
    """Load Phase 1 paths and label/split configuration from YAML."""
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    datasets_cfg = raw_cfg.get("datasets", {})
    prep_cfg = raw_cfg.get("preprocessing", {})
    split_cfg = prep_cfg.get("split_ratios", {})

    raw_dir = root / paths_cfg.get("raw_data_dir", "data/raw")
    processed_dir = root / paths_cfg.get("processed_data_dir", "data/processed")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    return Phase1Config(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        elliptic_filenames=datasets_cfg.get("elliptic_filenames", DEFAULT_ELLIPTIC_FILES),
        train_ratio=float(split_cfg.get("train", 0.70)),
        val_ratio=float(split_cfg.get("val", 0.15)),
        test_ratio=float(split_cfg.get("test", 0.15)),
        unknown_codes={str(v).lower() for v in prep_cfg.get("unknown_label_values", DEFAULT_UNKNOWN_CODES)},
        illicit_codes={str(v).lower() for v in prep_cfg.get("illicit_label_values", DEFAULT_ILLICIT_CODES)},
        licit_codes={str(v).lower() for v in prep_cfg.get("licit_label_values", DEFAULT_LICIT_CODES)},
        csv_chunksize=int(prep_cfg.get("csv_chunksize", DEFAULT_CSV_CHUNKSIZE)),
    )


def _render_dictionary_markdown(data_dict: dict[str, Any]) -> str:
    lines = [
        "# Elliptic Dataset Data Dictionary",
        "",
        f"- Generated At (UTC): {data_dict['generated_at']}",
        f"- Node Type: `{data_dict['graph_construction_fields']['node_type']}`",
        f"- Edge Type: `{data_dict['graph_construction_fields']['edge_type']}`",
        f"- Temporal Attribute: `{data_dict['graph_construction_fields']['temporal_attribute']}`",
        f"- Feature Count: `{data_dict['graph_construction_fields']['node_feature_count']}`",
        "",
        "## Authoritative Schema Columns",
        "",
        "| Table | Canonical Column | Source Table | Raw Column | Type | Role | Graph Usable |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for col in data_dict["columns"]:
        lines.append(
            f"| `{col['table']}` | `{col['canonical_column']}` | `{col['source_table']}` | "
            f"`{col['raw_column']}` | `{col['dtype']}` | {col['role']} | {col['graph_usable']} |"
        )
    lines.extend(["", "## Unavailable Domain Fields", ""])
    for item in data_dict["unavailable_fields"]:
        lines.append(f"- **`{item['field_name']}`**: {item['explanation']}")
    return "\n".join(lines) + "\n"


def _write_text_atomically(content: str, target_path: Path) -> None:
    """Write text content via a temporary file and atomically replace target_path."""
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


def _write_csv_atomically(
    df: pd.DataFrame,
    target_path: Path,
    chunksize: int = DEFAULT_CSV_CHUNKSIZE,
) -> None:
    """Write a DataFrame to CSV in chunks via a temp file and atomic rename."""
    if chunksize <= 0:
        raise ValueError(f"csv chunksize must be positive; got {chunksize}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    total_rows = int(len(df))
    start_time = time.perf_counter()

    logger.info(
        "Writing %s (%d rows x %d cols, chunksize=%d)...",
        target_path.name,
        total_rows,
        int(df.shape[1]),
        chunksize,
    )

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
                    if total_rows > chunksize:
                        pct = (end / total_rows) * 100.0
                        logger.info(
                            "  %s progress: %d / %d rows (%.1f%%)",
                            target_path.name,
                            end,
                            total_rows,
                            pct,
                        )
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(tmp_path, target_path)
        elapsed = round(time.perf_counter() - start_time, 2)
        size_mb = target_path.stat().st_size / (1024 * 1024)
        logger.info("Saved %s (%.2f MB) in %.2fs.", target_path.name, size_mb, elapsed)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _cleanup_stale_temp_files(directory: Path) -> None:
    if directory.exists() and directory.is_dir():
        for tmp in directory.glob("*.tmp"):
            tmp.unlink(missing_ok=True)


def _is_manifest_valid(config: Phase1Config) -> bool:
    manifest_path = config.processed_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data.get("status") == "completed"
    except Exception:
        return False


def get_dataset_status(config: Phase1Config | None = None) -> dict[str, Any]:
    """Inspect current raw, processed, and audit report availability without side effects."""
    cfg = config or load_phase1_config()
    discovery: DatasetFileDiscovery = locate_elliptic_files(
        cfg.raw_dir, filenames=cfg.elliptic_filenames
    )

    tx_clean_path = cfg.processed_dir / "transactions_clean.csv"
    edges_clean_path = cfg.processed_dir / "edges_clean.csv"
    splits_path = cfg.processed_dir / "splits_metadata.json"
    dict_path = cfg.processed_dir / "data_dictionary.json"
    audit_path = cfg.reports_dir / "dataset_audit_report.json"

    manifest_ok = _is_manifest_valid(cfg)
    processed_ready = (
        manifest_ok
        and tx_clean_path.exists()
        and edges_clean_path.exists()
        and splits_path.exists()
    )
    dict_ready = manifest_ok and dict_path.exists()
    audit_ready = manifest_ok and audit_path.exists()

    return {
        "dataset_name": "Elliptic Bitcoin Transaction Dataset",
        "raw_files": discovery.to_dict(),
        "processed_available": processed_ready,
        "data_dictionary_available": dict_ready,
        "audit_report_available": audit_ready,
        "artifacts": {
            "transactions_clean": str(tx_clean_path) if processed_ready else None,
            "edges_clean": str(edges_clean_path) if processed_ready else None,
            "data_dictionary": str(dict_path) if dict_ready else None,
            "audit_report": str(audit_path) if audit_ready else None,
        },
    }


def run_phase1_pipeline(config: Phase1Config | None = None) -> dict[str, Any]:
    """Execute full Phase 1 ingestion, validation, preprocessing, plotting, and audit."""
    cfg = config or load_phase1_config()
    pipeline_start = time.perf_counter()
    logger.info("Starting Phase 1 ingestion pipeline (raw_dir=%s)...", cfg.raw_dir)

    discovery = locate_elliptic_files(cfg.raw_dir, filenames=cfg.elliptic_filenames)
    tables = load_raw_elliptic_tables(discovery)

    validation = validate_elliptic_tables(
        tables,
        unknown_codes=cfg.unknown_codes,
        illicit_codes=cfg.illicit_codes,
        licit_codes=cfg.licit_codes,
    )

    tx_clean, edges_clean, split_plan, leakage_report, prep_stats = preprocess_elliptic_tables(
        tables=tables,
        validation=validation,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        unknown_codes=cfg.unknown_codes,
        illicit_codes=cfg.illicit_codes,
        licit_codes=cfg.licit_codes,
    )

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    # Invalidate prior completion marker before writing new artifacts so an
    # interrupted run can never be mistaken for a complete processed dataset.
    manifest_path = cfg.processed_dir / MANIFEST_FILENAME
    manifest_path.unlink(missing_ok=True)
    _cleanup_stale_temp_files(cfg.processed_dir)
    _cleanup_stale_temp_files(cfg.reports_dir)
    _cleanup_stale_temp_files(cfg.figures_dir)

    tx_clean_path = cfg.processed_dir / "transactions_clean.csv"
    edges_clean_path = cfg.processed_dir / "edges_clean.csv"
    _write_csv_atomically(tx_clean, tx_clean_path, chunksize=cfg.csv_chunksize)
    _write_csv_atomically(edges_clean, edges_clean_path, chunksize=cfg.csv_chunksize)

    splits_meta_path = cfg.processed_dir / "splits_metadata.json"
    _write_text_atomically(json.dumps(split_plan.to_dict(), indent=2), splits_meta_path)

    # Build and save data dictionary
    data_dictionary = build_data_dictionary(tx_clean, edges_clean, validation)
    dict_json_path = cfg.processed_dir / "data_dictionary.json"
    dict_md_path = cfg.processed_dir / "data_dictionary.md"
    _write_text_atomically(json.dumps(data_dictionary, indent=2), dict_json_path)
    _write_text_atomically(_render_dictionary_markdown(data_dictionary), dict_md_path)

    # Build initial audit report, generate PNG figures, attach figure filenames, and save
    audit_report = build_audit_report(
        discovery=discovery,
        validation=validation,
        tx_df=tx_clean,
        edges_df=edges_clean,
        split_plan=split_plan,
        leakage_report=leakage_report,
        preprocessing_stats=prep_stats,
        figure_paths={},
    )
    figure_paths = generate_audit_figures(
        tx_df=tx_clean,
        audit_report=audit_report,
        figures_dir=cfg.figures_dir,
    )
    audit_report["figures"] = figure_paths

    audit_json_path = cfg.reports_dir / "dataset_audit_report.json"
    audit_md_path = cfg.reports_dir / "dataset_audit_report.md"
    _write_text_atomically(json.dumps(audit_report, indent=2), audit_json_path)
    _write_text_atomically(render_audit_markdown(audit_report), audit_md_path)

    manifest_payload = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "clean_transactions": int(len(tx_clean)),
        "clean_edges": int(len(edges_clean)),
        "feature_count": len(validation.column_mapping.feature_cols),
    }
    _write_text_atomically(json.dumps(manifest_payload, indent=2), manifest_path)

    total_elapsed = round(time.perf_counter() - pipeline_start, 2)
    logger.info("Phase 1 pipeline completed successfully in %.2fs.", total_elapsed)
    return audit_report


def load_saved_audit_report(config: Phase1Config | None = None) -> dict[str, Any] | None:
    """Read the persisted JSON audit report if the pipeline completed cleanly."""
    cfg = config or load_phase1_config()
    path = cfg.reports_dir / "dataset_audit_report.json"
    if not _is_manifest_valid(cfg) or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_saved_data_dictionary(config: Phase1Config | None = None) -> dict[str, Any] | None:
    """Read the persisted JSON data dictionary if the pipeline completed cleanly."""
    cfg = config or load_phase1_config()
    path = cfg.processed_dir / "data_dictionary.json"
    if not _is_manifest_valid(cfg) or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def query_processed_transactions(
    config: Phase1Config | None = None,
    tx_id: int | None = None,
    split: str | None = None,
    label: str | None = None,
    timestep: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Query processed transactions cleanly with filtering and pagination."""
    cfg = config or load_phase1_config()
    tx_path = cfg.processed_dir / "transactions_clean.csv"
    if not _is_manifest_valid(cfg) or not tx_path.exists():
        return {
            "available": False,
            "total_matching": 0,
            "limit": limit,
            "offset": offset,
            "items": [],
        }

    mtime_ns = tx_path.stat().st_mtime_ns
    cache_key = (str(tx_path.resolve()), mtime_ns)
    with _TX_QUERY_LOCK:
        entry = _TX_QUERY_CACHE.get(cache_key)
        if entry is None:
            # Read metadata + first 6 feature columns once per file revision
            header_cols = pd.read_csv(tx_path, nrows=0).columns.tolist()
            meta_cols = [c for c in ("tx_id", "timestep", "split", "label", "is_labeled") if c in header_cols]
            sample_feat_cols = [c for c in header_cols if c.startswith("feat_")][:6]
            loaded_df = pd.read_csv(tx_path, usecols=meta_cols + sample_feat_cols)
            entry = {"df": loaded_df, "sample_feat_cols": sample_feat_cols}
            _TX_QUERY_CACHE.clear()
            _TX_QUERY_CACHE[cache_key] = entry

    df: pd.DataFrame = entry["df"]
    sample_feat_cols: list[str] = entry["sample_feat_cols"]

    if tx_id is not None:
        df = df[df["tx_id"] == tx_id]
    if split:
        df = df[df["split"] == split]
    if label:
        df = df[df["label"] == label]
    if timestep is not None:
        df = df[df["timestep"] == timestep]

    total = int(len(df))
    page = df.iloc[offset : offset + limit]

    items: list[dict[str, Any]] = []
    for _, row in page.iterrows():
        items.append(
            {
                "tx_id": int(row["tx_id"]),
                "timestep": int(row["timestep"]),
                "split": str(row["split"]),
                "label": str(row["label"]),
                "is_labeled": bool(row["is_labeled"]),
                "sample_features": {
                    col: round(float(row[col]), 6) for col in sample_feat_cols
                },
            }
        )

    return {
        "available": True,
        "total_matching": total,
        "limit": limit,
        "offset": offset,
        "items": items,
    }
