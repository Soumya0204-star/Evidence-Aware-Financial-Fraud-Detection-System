"""Dataset audit report and authoritative data dictionary builder."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ml_engine.data_ingestion.leakage import ChronologicalSplitPlan
from ml_engine.data_ingestion.loader import DatasetFileDiscovery
from ml_engine.data_ingestion.validator import ValidationReport

UNAVAILABLE_DOMAIN_FIELDS: list[dict[str, str]] = [
    {
        "field_name": "account_id / sender_account / receiver_account",
        "status": "NOT_PRESENT_IN_DATASET",
        "explanation": (
            "Elliptic models Bitcoin transaction-to-transaction flows (UTXO graph), "
            "not bank account entities. Do not invent synthetic account nodes unless explicitly modeled later."
        ),
    },
    {
        "field_name": "merchant_id / device_id / ip_address",
        "status": "NOT_PRESENT_IN_DATASET",
        "explanation": (
            "Elliptic contains no merchant, POS, or device telemetry attributes."
        ),
    },
    {
        "field_name": "evidence_provenance / observability_state",
        "status": "NOT_PRESENT_IN_DATASET",
        "explanation": (
            "Real-world provenance (Observed, Missing, Delayed, Unverified) is absent and "
            "will be introduced transparently via controlled simulation in later phases."
        ),
    },
    {
        "field_name": "arrival_delay / verification_history / investigation_feedback",
        "status": "NOT_PRESENT_IN_DATASET",
        "explanation": (
            "No delayed arrival timestamps, verification logs, or analyst investigation outcomes "
            "exist in the raw Elliptic CSVs."
        ),
    },
]


def build_data_dictionary(
    tx_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    validation: ValidationReport,
) -> dict[str, Any]:
    """Build an authoritative data dictionary strictly from inspected columns."""
    mapping = validation.column_mapping
    feat_schema = validation.table_schemas["features"]
    cls_schema = validation.table_schemas["classes"]
    edge_schema = validation.table_schemas["edgelist"]

    entries: list[dict[str, Any]] = [
        {
            "table": "transactions_clean",
            "canonical_column": "tx_id",
            "source_table": "features",
            "raw_column": mapping.features_tx_id_col,
            "dtype": str(tx_df["tx_id"].dtype),
            "role": "Primary Node Identifier",
            "graph_usable": True,
            "description": "Unique Bitcoin transaction identifier.",
        },
        {
            "table": "transactions_clean",
            "canonical_column": "timestep",
            "source_table": "features",
            "raw_column": mapping.features_timestep_col,
            "dtype": str(tx_df["timestep"].dtype),
            "role": "Temporal Index",
            "graph_usable": True,
            "description": "Discrete time step of the transaction snapshot.",
        },
        {
            "table": "transactions_clean",
            "canonical_column": "label",
            "source_table": "classes",
            "raw_column": mapping.classes_label_col,
            "dtype": str(tx_df["label"].dtype),
            "role": "Target Class (Canonical)",
            "graph_usable": True,
            "description": "Canonical label: 'illicit', 'licit', or 'unknown' (unknown kept strictly separate).",
        },
        {
            "table": "transactions_clean",
            "canonical_column": "is_labeled",
            "source_table": "derived_from_classes",
            "raw_column": mapping.classes_label_col,
            "dtype": str(tx_df["is_labeled"].dtype),
            "role": "Supervision Mask",
            "graph_usable": True,
            "description": "True only for 'illicit' or 'licit'; False for 'unknown'.",
        },
        {
            "table": "transactions_clean",
            "canonical_column": "split",
            "source_table": "derived_chronological",
            "raw_column": mapping.features_timestep_col,
            "dtype": str(tx_df["split"].dtype),
            "role": "Chronological Split",
            "graph_usable": True,
            "description": "Chronological partition ('train', 'val', or 'test') with disjoint timesteps.",
        },
    ]

    for idx, raw_feat_col in enumerate(mapping.feature_cols):
        canonical_feat = f"feat_{idx + 1}"
        entries.append(
            {
                "table": "transactions_clean",
                "canonical_column": canonical_feat,
                "source_table": "features",
                "raw_column": raw_feat_col,
                "dtype": str(tx_df[canonical_feat].dtype),
                "role": "Node Feature",
                "graph_usable": True,
                "description": (
                    f"Anonymized numeric feature #{idx + 1} from raw column '{raw_feat_col}'."
                ),
            }
        )

    entries.extend(
        [
            {
                "table": "edges_clean",
                "canonical_column": "src_tx_id",
                "source_table": "edgelist",
                "raw_column": mapping.edgelist_src_col,
                "dtype": str(edges_df["src_tx_id"].dtype) if len(edges_df) else "int64",
                "role": "Directed Edge Source",
                "graph_usable": True,
                "description": "Source transaction node ID in transaction-to-transaction payment flow.",
            },
            {
                "table": "edges_clean",
                "canonical_column": "dst_tx_id",
                "source_table": "edgelist",
                "raw_column": mapping.edgelist_dst_col,
                "dtype": str(edges_df["dst_tx_id"].dtype) if len(edges_df) else "int64",
                "role": "Directed Edge Target",
                "graph_usable": True,
                "description": "Target transaction node ID in transaction-to-transaction payment flow.",
            },
        ]
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_headers": {
            "features_header_detected": feat_schema.header_detected,
            "classes_header_detected": cls_schema.header_detected,
            "edgelist_header_detected": edge_schema.header_detected,
        },
        "graph_construction_fields": {
            "node_type": "Transaction (tx_id)",
            "edge_type": "Transaction -> Transaction (src_tx_id -> dst_tx_id)",
            "temporal_attribute": "timestep",
            "node_feature_count": len(mapping.feature_cols),
            "label_attribute": "label (with is_labeled mask excluding 'unknown')",
        },
        "unavailable_fields": UNAVAILABLE_DOMAIN_FIELDS,
        "columns": entries,
    }


def build_audit_report(
    discovery: DatasetFileDiscovery,
    validation: ValidationReport,
    tx_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    split_plan: ChronologicalSplitPlan,
    leakage_report: dict[str, Any],
    preprocessing_stats: dict[str, Any],
    figure_paths: dict[str, str],
) -> dict[str, Any]:
    """Compile the machine-readable JSON audit report from real processed data."""
    label_counts = {
        str(k): int(v) for k, v in tx_df["label"].value_counts(dropna=False).to_dict().items()
    }
    total_tx = int(len(tx_df))
    labeled_tx = int(tx_df["is_labeled"].sum())
    unknown_tx = total_tx - labeled_tx

    split_summary: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        sub = tx_df[tx_df["split"] == split_name]
        counts = {str(k): int(v) for k, v in sub["label"].value_counts().to_dict().items()}
        split_summary[split_name] = {
            "total": int(len(sub)),
            "illicit": counts.get("illicit", 0),
            "licit": counts.get("licit", 0),
            "unknown": counts.get("unknown", 0),
            "timestep_min": int(sub["timestep"].min()) if len(sub) else None,
            "timestep_max": int(sub["timestep"].max()) if len(sub) else None,
            "unique_timesteps": int(sub["timestep"].nunique()) if len(sub) else 0,
        }

    # Timestep distribution for frontend Recharts and PNG plots
    ts_group = (
        tx_df.groupby(["timestep", "split", "label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    timestep_series: list[dict[str, Any]] = []
    for _, row in ts_group.sort_values("timestep").iterrows():
        illicit_cnt = int(row.get("illicit", 0))
        licit_cnt = int(row.get("licit", 0))
        unknown_cnt = int(row.get("unknown", 0))
        timestep_series.append(
            {
                "timestep": int(row["timestep"]),
                "split": str(row["split"]),
                "illicit": illicit_cnt,
                "licit": licit_cnt,
                "unknown": unknown_cnt,
                "total": illicit_cnt + licit_cnt + unknown_cnt,
            }
        )

    # Edge degree stats
    if len(edges_df) > 0:
        out_deg = edges_df["src_tx_id"].value_counts()
        in_deg = edges_df["dst_tx_id"].value_counts()
        avg_out = round(float(len(edges_df) / max(1, total_tx)), 4)
        max_out = int(out_deg.max())
        max_in = int(in_deg.max())
    else:
        avg_out, max_out, max_in = 0.0, 0, 0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "Elliptic Bitcoin Transaction Dataset",
        "file_discovery": discovery.to_dict(),
        "validation": validation.to_dict(),
        "summary_metrics": {
            "clean_transactions": total_tx,
            "labeled_transactions": labeled_tx,
            "unknown_transactions": unknown_tx,
            "illicit_count": label_counts.get("illicit", 0),
            "licit_count": label_counts.get("licit", 0),
            "unknown_count": label_counts.get("unknown", 0),
            "illicit_rate_among_labeled": (
                round(label_counts.get("illicit", 0) / labeled_tx, 6)
                if labeled_tx > 0
                else 0.0
            ),
            "clean_edges": int(len(edges_df)),
            "feature_count": len(validation.column_mapping.feature_cols),
            "timestep_min": int(tx_df["timestep"].min()),
            "timestep_max": int(tx_df["timestep"].max()),
            "unique_timesteps": int(tx_df["timestep"].nunique()),
            "avg_out_degree": avg_out,
            "max_out_degree": max_out,
            "max_in_degree": max_in,
        },
        "class_distribution": [
            {"label": k, "count": v} for k, v in sorted(label_counts.items())
        ],
        "split_plan": split_plan.to_dict(),
        "split_summary": split_summary,
        "timestep_distribution": timestep_series,
        "leakage_checks": leakage_report,
        "preprocessing": preprocessing_stats,
        "unavailable_fields": UNAVAILABLE_DOMAIN_FIELDS,
        "figures": figure_paths,
    }


def render_audit_markdown(audit: dict[str, Any]) -> str:
    """Render a human-readable Markdown dataset audit summary."""
    summary = audit["summary_metrics"]
    val = audit["validation"]
    q = val["quality_checks"]
    leak = audit["leakage_checks"]

    lines = [
        "# Phase 1 Dataset Audit Report — Elliptic Bitcoin Transaction Dataset",
        "",
        f"- **Generated At (UTC):** {audit['generated_at']}",
        f"- **Clean Transactions:** {summary['clean_transactions']:,}",
        f"- **Labeled Transactions:** {summary['labeled_transactions']:,} "
        f"(Illicit: {summary['illicit_count']:,}, Licit: {summary['licit_count']:,})",
        f"- **Unknown / Unlabeled Transactions:** {summary['unknown_transactions']:,} *(kept strictly separate from licit)*",
        f"- **Clean Directed Edges:** {summary['clean_edges']:,}",
        f"- **Observed Feature Columns:** {summary['feature_count']}",
        f"- **Timestep Range:** {summary['timestep_min']} to {summary['timestep_max']} ({summary['unique_timesteps']} unique timesteps)",
        "",
        "## Raw File Schemas",
        "",
    ]

    for role, schema in val["table_schemas"].items():
        lines.extend(
            [
                f"### `{schema['filename']}` ({role})",
                f"- Header Detected: `{schema['header_detected']}`",
                f"- Rows: `{schema['row_count']:,}` | Columns: `{schema['column_count']}`",
                f"- Missing Values: `{schema['missing_values_total']:,}` | Exact Duplicate Rows: `{schema['exact_duplicate_rows']:,}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Data Quality & Relationship Integrity",
            "",
            f"- Duplicate `tx_id` in features: `{q['duplicate_tx_ids_in_features']}` (conflicting: `{q['conflicting_duplicate_tx_ids']}`)",
            f"- Duplicate `tx_id` in classes: `{q['duplicate_tx_ids_in_classes']}`",
            f"- Duplicate directed edges: `{q['duplicate_edges']}`",
            f"- Orphan edges removed/flagged: `{q['orphan_edges_count']}`",
            f"- Self-loop edges: `{q['self_loop_edges_count']}`",
            f"- Unexpected label values: `{q['unexpected_label_values']}`",
            "",
            "## Chronological Splits & Temporal Leakage Verification",
            "",
            "| Split | Total | Illicit | Licit | Unknown | Timestep Range |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for split_name in ("train", "val", "test"):
        s = audit["split_summary"][split_name]
        lines.append(
            f"| `{split_name}` | {s['total']:,} | {s['illicit']:,} | {s['licit']:,} | {s['unknown']:,} | {s['timestep_min']}–{s['timestep_max']} |"
        )

    lines.extend(
        [
            "",
            f"- Chronological Ordering Verified: `{leak['chronological_ordering_verified']}`",
            f"- Disjoint Timesteps Verified: `{leak['disjoint_timesteps_verified']}`",
            f"- Train-Only Imputation Verified: `{leak['train_only_imputation_verified']}`",
            f"- Cross-Timestep Edges: `{leak['cross_timestep_edges']:,}` | Cross-Split Edges: `{leak['cross_split_edges']:,}`",
            "",
            "## Unavailable Fields (Not Present in Elliptic)",
            "",
        ]
    )
    for item in audit["unavailable_fields"]:
        lines.append(f"- **`{item['field_name']}`** (`{item['status']}`): {item['explanation']}")

    return "\n".join(lines) + "\n"
