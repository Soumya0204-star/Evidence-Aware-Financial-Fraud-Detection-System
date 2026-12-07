"""Reproducible, leakage-free dataset cleaning and transformation pipeline."""

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.data_ingestion.exceptions import DatasetValidationError
from ml_engine.data_ingestion.leakage import (
    ChronologicalSplitPlan,
    compute_chronological_split_plan,
    verify_no_temporal_leakage,
)
from ml_engine.data_ingestion.loader import TableLoadResult
from ml_engine.data_ingestion.validator import (
    ValidationReport,
    canonicalize_label,
)

logger = logging.getLogger(__name__)


def _build_feature_block(
    feat_raw: pd.DataFrame,
    raw_feature_cols: list[str],
    canonical_feature_cols: list[str],
) -> pd.DataFrame:
    """Build a contiguous, non-fragmented float64 feature DataFrame in one step."""
    all_numeric = all(
        pd.api.types.is_numeric_dtype(feat_raw[col]) for col in raw_feature_cols
    )
    if all_numeric:
        feature_values = feat_raw[raw_feature_cols].to_numpy(dtype="float64", copy=False)
        return pd.DataFrame(feature_values, columns=canonical_feature_cols)

    converted_series = {
        canonical_name: pd.to_numeric(feat_raw[raw_col], errors="coerce").astype("float64")
        for raw_col, canonical_name in zip(raw_feature_cols, canonical_feature_cols)
    }
    return pd.concat(converted_series, axis=1).reset_index(drop=True)


def preprocess_elliptic_tables(
    tables: dict[str, TableLoadResult],
    validation: ValidationReport,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    unknown_codes: set[str] | None = None,
    illicit_codes: set[str] | None = None,
    licit_codes: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, ChronologicalSplitPlan, dict[str, Any], dict[str, Any]]:
    """Clean raw Elliptic tables, enforce leakage guards, and assign chronological splits."""
    start_time = time.perf_counter()
    if validation.conflicting_duplicate_tx_ids > 0:
        raise DatasetValidationError(
            f"Found {validation.conflicting_duplicate_tx_ids} conflicting duplicate transaction IDs."
        )
    if validation.unexpected_label_values:
        raise DatasetValidationError(
            f"Unexpected class label values encountered: {validation.unexpected_label_values}"
        )

    mapping = validation.column_mapping
    feat_raw = tables["features"].dataframe
    cls_raw = tables["classes"].dataframe
    edge_raw = tables["edgelist"].dataframe

    # 1. Extract and deduplicate transaction IDs & timesteps before touching wide feature blocks
    logger.info("Extracting transaction metadata and deduplicating transaction IDs...")
    raw_tx_ids = pd.to_numeric(feat_raw[mapping.features_tx_id_col]).astype("int64")
    raw_timesteps = pd.to_numeric(feat_raw[mapping.features_timestep_col]).astype("int64")

    keep_mask = ~raw_tx_ids.duplicated(keep="first")
    dropped_duplicate_txs = int((~keep_mask).sum())
    if dropped_duplicate_txs > 0:
        feat_source = feat_raw.loc[keep_mask]
        tx_ids_unique = raw_tx_ids.loc[keep_mask].reset_index(drop=True)
        timesteps_unique = raw_timesteps.loc[keep_mask].reset_index(drop=True)
    else:
        feat_source = feat_raw
        tx_ids_unique = raw_tx_ids.reset_index(drop=True)
        timesteps_unique = raw_timesteps.reset_index(drop=True)

    feature_col_names = [f"feat_{idx + 1}" for idx in range(len(mapping.feature_cols))]
    logger.info(
        "Building consolidated feature block (%d rows x %d features)...",
        len(tx_ids_unique),
        len(feature_col_names),
    )
    feat_block = _build_feature_block(
        feat_raw=feat_source,
        raw_feature_cols=mapping.feature_cols,
        canonical_feature_cols=feature_col_names,
    )

    # 2. Canonicalize class labels on a compact 2-column DataFrame (unknown kept separate)
    logger.info("Canonicalizing class labels and checking for conflicting duplicates...")
    cls_df = pd.DataFrame(
        {
            "tx_id": pd.to_numeric(cls_raw[mapping.classes_tx_id_col]).astype("int64"),
            "label": [
                canonicalize_label(
                    val,
                    unknown_codes=unknown_codes,
                    illicit_codes=illicit_codes,
                    licit_codes=licit_codes,
                )[0]
                for val in cls_raw[mapping.classes_label_col].tolist()
            ],
        }
    )
    if cls_df["tx_id"].duplicated().any():
        grouped_nunique = cls_df.groupby("tx_id")["label"].nunique()
        conflicting_lbls = int((grouped_nunique > 1).sum())
        if conflicting_lbls > 0:
            raise DatasetValidationError(
                f"Found {conflicting_lbls} transaction IDs with conflicting class labels."
            )
        cls_df = cls_df.drop_duplicates(subset=["tx_id"], keep="first")

    # Merge labels onto lightweight metadata frame (5 columns) before combining with features
    meta_df = pd.DataFrame({"tx_id": tx_ids_unique, "timestep": timesteps_unique})
    meta_df = meta_df.merge(cls_df, on="tx_id", how="left")
    labels_filled = meta_df["label"].fillna("unknown")
    is_labeled_series = labels_filled.isin(["illicit", "licit"])

    # 3. Assign chronological split BEFORE any feature imputation (prevents temporal leakage)
    split_plan = compute_chronological_split_plan(
        meta_df["timestep"],
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    split_series = meta_df["timestep"].map(split_plan.timestep_to_split)

    meta_complete = pd.DataFrame(
        {
            "tx_id": meta_df["tx_id"],
            "timestep": meta_df["timestep"],
            "split": split_series,
            "label": labels_filled,
            "is_labeled": is_labeled_series,
        }
    )

    # Sort both metadata and feature block by (timestep, tx_id) via single permutation
    logger.info("Sorting transactions chronologically by (timestep, tx_id)...")
    sort_order = np.lexsort(
        (
            meta_complete["tx_id"].to_numpy(),
            meta_complete["timestep"].to_numpy(),
        )
    )
    meta_sorted = meta_complete.iloc[sort_order].reset_index(drop=True)
    feat_sorted = feat_block.iloc[sort_order].reset_index(drop=True)

    # 4. Fit missing-value medians strictly on train rows, then transform train/val/test
    total_missing_before = int(feat_sorted.isna().to_numpy().sum())
    imputed_cells = 0
    if total_missing_before > 0:
        logger.info(
            "Imputing %d missing feature cells using training-split medians...",
            total_missing_before,
        )
        train_mask = (meta_sorted["split"] == "train").to_numpy()
        train_medians = feat_sorted.iloc[train_mask].median(numeric_only=True).fillna(0.0)
        feat_sorted = feat_sorted.fillna(train_medians)
        missing_after = int(feat_sorted.isna().to_numpy().sum())
        imputed_cells = total_missing_before - missing_after
    else:
        missing_after = 0

    # Combine metadata and consolidated float64 feature block in one pd.concat call
    merged_df = pd.concat([meta_sorted, feat_sorted], axis=1)

    # 5. Clean directed edges & remove duplicates / orphan references
    logger.info("Cleaning directed edges and removing duplicate/orphan relationships...")
    edges_df = pd.DataFrame(
        {
            "src_tx_id": pd.to_numeric(edge_raw[mapping.edgelist_src_col]).astype("int64"),
            "dst_tx_id": pd.to_numeric(edge_raw[mapping.edgelist_dst_col]).astype("int64"),
        }
    )
    raw_edge_count = len(edges_df)
    edges_df = edges_df.drop_duplicates(subset=["src_tx_id", "dst_tx_id"], keep="first")
    dedup_edge_count = len(edges_df)

    valid_tx_ids = meta_sorted["tx_id"].to_numpy()
    valid_edge_mask = edges_df["src_tx_id"].isin(valid_tx_ids) & edges_df["dst_tx_id"].isin(
        valid_tx_ids
    )
    orphan_edges_dropped = int((~valid_edge_mask).sum())
    edges_clean = edges_df.loc[valid_edge_mask].reset_index(drop=True)

    # 6. Verify temporal leakage invariants
    logger.info("Verifying chronological ordering and zero temporal leakage...")
    leakage_report = verify_no_temporal_leakage(merged_df, edges_clean)

    preprocessing_stats = {
        "dropped_duplicate_transactions": dropped_duplicate_txs,
        "missing_feature_values_before_imputation": total_missing_before,
        "imputed_feature_cells_using_train_median": imputed_cells,
        "missing_feature_values_after_imputation": missing_after,
        "raw_edges": raw_edge_count,
        "duplicate_edges_dropped": raw_edge_count - dedup_edge_count,
        "orphan_edges_dropped": orphan_edges_dropped,
        "clean_edges": int(len(edges_clean)),
    }

    elapsed = round(time.perf_counter() - start_time, 2)
    logger.info(
        "Preprocessing completed in %.2fs (%d clean transactions, %d clean edges).",
        elapsed,
        len(merged_df),
        len(edges_clean),
    )

    return merged_df, edges_clean, split_plan, leakage_report, preprocessing_stats
