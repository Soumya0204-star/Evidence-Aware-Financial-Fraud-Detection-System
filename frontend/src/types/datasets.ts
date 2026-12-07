export interface RawFileInfo {
  role: string;
  expected_filename: string;
  exists: boolean;
  path: string | null;
  size_bytes: number | null;
  modified_at: string | null;
}

export interface DatasetStatusResponse {
  dataset_name: string;
  raw_files: {
    raw_dir: string;
    all_present: boolean;
    missing_roles: string[];
    files: Record<string, RawFileInfo>;
  };
  processed_available: boolean;
  data_dictionary_available: boolean;
  audit_report_available: boolean;
  artifacts: Record<string, string | null>;
}

export interface TableSchemaInfo {
  role: string;
  filename: string;
  header_detected: boolean;
  row_count: number;
  column_count: number;
  column_names: string[];
  dtypes: Record<string, string>;
  missing_values_total: number;
  missing_values_by_column: Record<string, number>;
  exact_duplicate_rows: number;
}

export interface UnavailableFieldItem {
  field_name: string;
  status: string;
  explanation: string;
}

export interface TimestepPoint {
  timestep: number;
  split: string;
  illicit: number;
  licit: number;
  unknown: number;
  total: number;
}

export interface SplitStats {
  total: number;
  illicit: number;
  licit: number;
  unknown: number;
  timestep_min: number | null;
  timestep_max: number | null;
  unique_timesteps: number;
}

export interface DatasetAuditReport {
  generated_at: string;
  dataset_name: string;
  summary_metrics: {
    clean_transactions: number;
    labeled_transactions: number;
    unknown_transactions: number;
    illicit_count: number;
    licit_count: number;
    unknown_count: number;
    illicit_rate_among_labeled: number;
    clean_edges: number;
    feature_count: number;
    timestep_min: number;
    timestep_max: number;
    unique_timesteps: number;
    avg_out_degree: number;
    max_out_degree: number;
    max_in_degree: number;
  };
  class_distribution: Array<{ label: string; count: number }>;
  split_summary: Record<"train" | "val" | "test", SplitStats>;
  timestep_distribution: TimestepPoint[];
  validation: {
    is_valid: boolean;
    table_schemas: Record<string, TableSchemaInfo>;
    quality_checks: {
      duplicate_tx_ids_in_features: number;
      duplicate_tx_ids_in_classes: number;
      conflicting_duplicate_tx_ids: number;
      duplicate_edges: number;
      missing_class_mappings: number;
      unmatched_class_rows: number;
      unexpected_label_values: Record<string, number>;
      orphan_edges_count: number;
      self_loop_edges_count: number;
    };
    warnings: string[];
  };
  leakage_checks: {
    chronological_ordering_verified: boolean;
    disjoint_timesteps_verified: boolean;
    train_only_imputation_verified: boolean;
    test_labels_isolated_from_preprocessing: boolean;
    max_train_timestep: number;
    min_val_timestep: number;
    max_val_timestep: number;
    min_test_timestep: number;
    cross_timestep_edges: number;
    cross_split_edges: number;
    train_internal_edges: number;
  };
  preprocessing: Record<string, number>;
  unavailable_fields: UnavailableFieldItem[];
  figures: Record<string, string>;
}

export interface DatasetAuditResponse {
  available: boolean;
  audit: DatasetAuditReport | null;
}

export interface DataDictionaryEntry {
  table: string;
  canonical_column: string;
  source_table: string;
  raw_column: string;
  dtype: string;
  role: string;
  graph_usable: boolean;
  description: string;
}

export interface DataDictionaryResponse {
  available: boolean;
  dictionary: {
    generated_at: string;
    graph_construction_fields: Record<string, unknown>;
    unavailable_fields: UnavailableFieldItem[];
    columns: DataDictionaryEntry[];
  } | null;
}

export interface TransactionItem {
  tx_id: number;
  timestep: number;
  split: string;
  label: string;
  is_labeled: boolean;
  sample_features: Record<string, number>;
}

export interface TransactionSearchResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: TransactionItem[];
}
