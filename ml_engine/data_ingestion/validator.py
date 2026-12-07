"""Authoritative schema discovery, validation, and data quality checks."""

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.data_ingestion.exceptions import DatasetValidationError
from ml_engine.data_ingestion.loader import TableLoadResult

logger = logging.getLogger(__name__)

DEFAULT_UNKNOWN_CODES = {"unknown", "3", "-1", "unlabeled", "nan", "none", ""}
DEFAULT_ILLICIT_CODES = {"1", "illicit", "fraud"}
DEFAULT_LICIT_CODES = {"2", "licit", "legitimate"}


@dataclass(slots=True)
class ColumnMapping:
    """Resolved column mapping discovered from the actual raw CSV files."""

    features_tx_id_col: str
    features_timestep_col: str
    feature_cols: list[str]
    classes_tx_id_col: str
    classes_label_col: str
    edgelist_src_col: str
    edgelist_dst_col: str


@dataclass(slots=True)
class TableSchemaSummary:
    """Actual inspected schema metadata for one raw table."""

    role: str
    filename: str
    header_detected: bool
    row_count: int
    column_count: int
    column_names: list[str]
    dtypes: dict[str, str]
    missing_values_total: int
    missing_values_by_column: dict[str, int]
    exact_duplicate_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "filename": self.filename,
            "header_detected": self.header_detected,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "column_names": self.column_names,
            "dtypes": self.dtypes,
            "missing_values_total": self.missing_values_total,
            "missing_values_by_column": self.missing_values_by_column,
            "exact_duplicate_rows": self.exact_duplicate_rows,
        }


@dataclass(slots=True)
class ValidationReport:
    """Complete data quality and relationship integrity report."""

    is_valid: bool
    column_mapping: ColumnMapping
    table_schemas: dict[str, TableSchemaSummary]
    duplicate_tx_ids_in_features: int
    duplicate_tx_ids_in_classes: int
    conflicting_duplicate_tx_ids: int
    duplicate_edges: int
    missing_class_mappings: int
    unmatched_class_rows: int
    unexpected_label_values: dict[str, int] = field(default_factory=dict)
    orphan_edges_count: int = 0
    orphan_src_count: int = 0
    orphan_dst_count: int = 0
    self_loop_edges_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "column_mapping": {
                "features_tx_id_col": self.column_mapping.features_tx_id_col,
                "features_timestep_col": self.column_mapping.features_timestep_col,
                "feature_cols_count": len(self.column_mapping.feature_cols),
                "feature_cols_sample": self.column_mapping.feature_cols[:10],
                "classes_tx_id_col": self.column_mapping.classes_tx_id_col,
                "classes_label_col": self.column_mapping.classes_label_col,
                "edgelist_src_col": self.column_mapping.edgelist_src_col,
                "edgelist_dst_col": self.column_mapping.edgelist_dst_col,
            },
            "table_schemas": {
                role: schema.to_dict() for role, schema in self.table_schemas.items()
            },
            "quality_checks": {
                "duplicate_tx_ids_in_features": self.duplicate_tx_ids_in_features,
                "duplicate_tx_ids_in_classes": self.duplicate_tx_ids_in_classes,
                "conflicting_duplicate_tx_ids": self.conflicting_duplicate_tx_ids,
                "duplicate_edges": self.duplicate_edges,
                "missing_class_mappings": self.missing_class_mappings,
                "unmatched_class_rows": self.unmatched_class_rows,
                "unexpected_label_values": self.unexpected_label_values,
                "orphan_edges_count": self.orphan_edges_count,
                "orphan_src_count": self.orphan_src_count,
                "orphan_dst_count": self.orphan_dst_count,
                "self_loop_edges_count": self.self_loop_edges_count,
            },
            "warnings": self.warnings,
        }


def _find_matching_column(
    columns: list[str],
    candidates: tuple[str, ...],
    fallback_index: int | None = None,
) -> str | None:
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    if fallback_index is not None and 0 <= fallback_index < len(columns):
        return columns[fallback_index]
    return None


def resolve_column_mapping(tables: dict[str, TableLoadResult]) -> ColumnMapping:
    """Resolve column roles dynamically from inspected CSV headers or positions."""
    feat = tables["features"]
    cls = tables["classes"]
    edges = tables["edgelist"]

    if feat.column_count < 3:
        raise DatasetValidationError(
            f"Features table must have at least 3 columns (txId, timestep, >=1 feature); found {feat.column_count}."
        )
    if cls.column_count != 2:
        raise DatasetValidationError(
            f"Classes table must have exactly 2 columns (txId, class); found {cls.column_count}."
        )
    if edges.column_count != 2:
        raise DatasetValidationError(
            f"Edgelist table must have exactly 2 columns (txId1, txId2); found {edges.column_count}."
        )

    if feat.header_detected:
        f_tx = _find_matching_column(
            feat.raw_column_names, ("txid", "tx_id", "transaction_id"), fallback_index=0
        )
        f_ts = _find_matching_column(
            feat.raw_column_names,
            ("time_step", "timestep", "time", "step"),
            fallback_index=1,
        )
    else:
        f_tx = feat.raw_column_names[0]
        f_ts = feat.raw_column_names[1]

    assert f_tx is not None and f_ts is not None
    if f_tx == f_ts:
        raise DatasetValidationError(
            "Features transaction ID column and timestep column resolved to the same column."
        )

    feature_cols = [c for c in feat.raw_column_names if c not in (f_tx, f_ts)]

    if cls.header_detected:
        c_tx = _find_matching_column(
            cls.raw_column_names, ("txid", "tx_id", "transaction_id"), fallback_index=0
        )
        c_lbl = _find_matching_column(
            cls.raw_column_names, ("class", "label", "target"), fallback_index=1
        )
    else:
        c_tx, c_lbl = cls.raw_column_names[0], cls.raw_column_names[1]

    assert c_tx is not None and c_lbl is not None
    if c_tx == c_lbl:
        raise DatasetValidationError(
            "Classes transaction ID column and class label column resolved to the same column."
        )

    if edges.header_detected:
        e_src = _find_matching_column(
            edges.raw_column_names, ("txid1", "src", "source", "from_id"), fallback_index=0
        )
        e_dst = _find_matching_column(
            edges.raw_column_names, ("txid2", "dst", "target", "to_id"), fallback_index=1
        )
    else:
        e_src, e_dst = edges.raw_column_names[0], edges.raw_column_names[1]

    assert e_src is not None and e_dst is not None
    if e_src == e_dst:
        raise DatasetValidationError(
            "Edgelist source and destination columns resolved to the same column."
        )

    return ColumnMapping(
        features_tx_id_col=f_tx,
        features_timestep_col=f_ts,
        feature_cols=feature_cols,
        classes_tx_id_col=c_tx,
        classes_label_col=c_lbl,
        edgelist_src_col=e_src,
        edgelist_dst_col=e_dst,
    )


def canonicalize_label(
    raw_value: Any,
    unknown_codes: set[str] | None = None,
    illicit_codes: set[str] | None = None,
    licit_codes: set[str] | None = None,
) -> tuple[str, bool]:
    """Map a raw class value to ('illicit' | 'licit' | 'unknown' | '<unexpected>', is_recognized).

    Strictly preserves unknown/missing labels as 'unknown' — never maps them to 'licit'.
    """
    unk = unknown_codes or DEFAULT_UNKNOWN_CODES
    ill = illicit_codes or DEFAULT_ILLICIT_CODES
    lic = licit_codes or DEFAULT_LICIT_CODES

    if pd.isna(raw_value):
        return "unknown", True

    text = str(raw_value).strip().lower()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        text = text[:-2]

    if text in ill:
        return "illicit", True
    if text in lic:
        return "licit", True
    if text in unk:
        return "unknown", True
    return str(raw_value).strip(), False


def _summarize_table_schema(table: TableLoadResult) -> TableSchemaSummary:
    df = table.dataframe
    missing_series = df.isna().sum()
    missing_by_col = {str(col): int(cnt) for col, cnt in missing_series.items()}
    non_zero_missing = {k: v for k, v in missing_by_col.items() if v > 0}
    return TableSchemaSummary(
        role=table.role,
        filename=table.path.name,
        header_detected=table.header_detected,
        row_count=table.row_count,
        column_count=table.column_count,
        column_names=table.raw_column_names,
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        missing_values_total=int(missing_series.sum()),
        missing_values_by_column=non_zero_missing,
        exact_duplicate_rows=int(df.duplicated().sum()),
    )


def validate_elliptic_tables(
    tables: dict[str, TableLoadResult],
    unknown_codes: set[str] | None = None,
    illicit_codes: set[str] | None = None,
    licit_codes: set[str] | None = None,
) -> ValidationReport:
    """Validate structure, types, duplicates, labels, and edge references across tables."""
    logger.info("Validating schema, data types, duplicates, labels, and edge references...")
    mapping = resolve_column_mapping(tables)
    schemas = {role: _summarize_table_schema(tbl) for role, tbl in tables.items()}

    feat_df = tables["features"].dataframe
    cls_df = tables["classes"].dataframe
    edge_df = tables["edgelist"].dataframe

    # Validate transaction IDs and timesteps are numeric and non-null
    for label, series in (
        ("features.tx_id", feat_df[mapping.features_tx_id_col]),
        ("classes.tx_id", cls_df[mapping.classes_tx_id_col]),
        ("edgelist.src", edge_df[mapping.edgelist_src_col]),
        ("edgelist.dst", edge_df[mapping.edgelist_dst_col]),
    ):
        if series.isna().any():
            raise DatasetValidationError(
                f"Column '{label}' contains {int(series.isna().sum())} missing ID values."
            )
        coerced = pd.to_numeric(series, errors="coerce")
        if coerced.isna().any():
            raise DatasetValidationError(
                f"Column '{label}' contains non-numeric identifier values."
            )

    ts_numeric = pd.to_numeric(feat_df[mapping.features_timestep_col], errors="coerce")
    if ts_numeric.isna().any():
        raise DatasetValidationError(
            "Timestep column contains non-numeric or missing values."
        )
    if not np.all(np.isfinite(ts_numeric.to_numpy(dtype=float))):
        raise DatasetValidationError("Timestep column contains non-finite values.")

    # Verify feature columns do not contain non-numeric garbage strings
    non_numeric_feature_cols: list[str] = []
    for col in mapping.feature_cols:
        col_series = feat_df[col]
        if not pd.api.types.is_numeric_dtype(col_series):
            non_na = col_series.dropna()
            coerced = pd.to_numeric(non_na, errors="coerce")
            if coerced.isna().any():
                non_numeric_feature_cols.append(col)
    if non_numeric_feature_cols:
        raise DatasetValidationError(
            f"Feature columns contain non-numeric strings: {non_numeric_feature_cols[:5]}"
        )

    # Duplicate checks
    feat_tx_ids = pd.to_numeric(feat_df[mapping.features_tx_id_col]).astype("int64")
    cls_tx_ids = pd.to_numeric(cls_df[mapping.classes_tx_id_col]).astype("int64")

    dup_feat_ids = int(feat_tx_ids.duplicated().sum())
    dup_cls_ids = int(cls_tx_ids.duplicated().sum())

    # Check if duplicate feature tx_ids have conflicting values
    conflicting_dups = 0
    if dup_feat_ids > 0:
        dup_mask = feat_tx_ids.duplicated(keep=False)
        dup_rows = feat_df.loc[dup_mask].copy()
        dup_rows["_tx_id"] = feat_tx_ids.loc[dup_mask]
        exact_dups_count = int(dup_rows.duplicated().sum())
        conflicting_dups = max(0, dup_feat_ids - exact_dups_count)

    edge_pairs = pd.DataFrame(
        {
            "src": pd.to_numeric(edge_df[mapping.edgelist_src_col]).astype("int64"),
            "dst": pd.to_numeric(edge_df[mapping.edgelist_dst_col]).astype("int64"),
        }
    )
    dup_edges = int(edge_pairs.duplicated().sum())

    # Class mapping coverage & unexpected labels
    feat_id_set = set(feat_tx_ids.tolist())
    cls_id_set = set(cls_tx_ids.tolist())
    missing_class_mappings = len(feat_id_set - cls_id_set)
    unmatched_class_rows = len(cls_id_set - feat_id_set)

    unexpected_labels: dict[str, int] = {}
    for raw_lbl in cls_df[mapping.classes_label_col].tolist():
        canonical, recognized = canonicalize_label(
            raw_lbl,
            unknown_codes=unknown_codes,
            illicit_codes=illicit_codes,
            licit_codes=licit_codes,
        )
        if not recognized:
            unexpected_labels[canonical] = unexpected_labels.get(canonical, 0) + 1

    # Edge relationship integrity
    orphan_src = ~edge_pairs["src"].isin(feat_id_set)
    orphan_dst = ~edge_pairs["dst"].isin(feat_id_set)
    orphan_edges = orphan_src | orphan_dst
    self_loops = edge_pairs["src"] == edge_pairs["dst"]

    warnings: list[str] = []
    if dup_feat_ids > 0:
        warnings.append(f"Detected {dup_feat_ids} duplicate transaction IDs in features.")
    if dup_cls_ids > 0:
        warnings.append(f"Detected {dup_cls_ids} duplicate transaction IDs in classes.")
    if dup_edges > 0:
        warnings.append(f"Detected {dup_edges} duplicate directed edges.")
    if missing_class_mappings > 0:
        warnings.append(
            f"{missing_class_mappings} feature transactions have no entry in classes table (treated as unknown)."
        )
    if unmatched_class_rows > 0:
        warnings.append(
            f"{unmatched_class_rows} class entries reference transaction IDs absent from features."
        )
    if unexpected_labels:
        warnings.append(f"Unexpected class label values found: {unexpected_labels}")
    if int(orphan_edges.sum()) > 0:
        warnings.append(
            f"Detected {int(orphan_edges.sum())} orphan edges referencing unknown transaction IDs."
        )
    if int(self_loops.sum()) > 0:
        warnings.append(f"Detected {int(self_loops.sum())} self-loop edges.")

    is_valid = (
        conflicting_dups == 0
        and len(unexpected_labels) == 0
        and int(orphan_edges.sum()) == 0
    )

    return ValidationReport(
        is_valid=is_valid,
        column_mapping=mapping,
        table_schemas=schemas,
        duplicate_tx_ids_in_features=dup_feat_ids,
        duplicate_tx_ids_in_classes=dup_cls_ids,
        conflicting_duplicate_tx_ids=conflicting_dups,
        duplicate_edges=dup_edges,
        missing_class_mappings=missing_class_mappings,
        unmatched_class_rows=unmatched_class_rows,
        unexpected_label_values=unexpected_labels,
        orphan_edges_count=int(orphan_edges.sum()),
        orphan_src_count=int(orphan_src.sum()),
        orphan_dst_count=int(orphan_dst.sum()),
        self_loop_edges_count=int(self_loops.sum()),
        warnings=warnings,
    )
