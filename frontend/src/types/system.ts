export interface DatabaseHealth {
  connected: boolean;
  dialect: string;
  latency_ms: number | null;
  server_version: string | null;
  error: string | null;
}

export interface MLEngineBoundary {
  available: boolean;
  package: string;
  version: string | null;
  phase: string | null;
  models_initialized: boolean;
  submodules: string[];
}

export interface HealthCheckResponse {
  status: "healthy" | "degraded";
  service: string;
  environment: string;
  version: string;
  timestamp: string;
  database: DatabaseHealth;
  ml_engine: MLEngineBoundary;
}

export interface ModuleStatusItem {
  key: string;
  name: string;
  route: string;
  target_phase: string;
  status: "active" | "scaffolded" | "planned";
  description: string;
}

export interface SystemOverviewResponse {
  health: HealthCheckResponse;
  database_target: string;
  cors_origins: string[];
  modules: ModuleStatusItem[];
}

export interface DataProvenanceBoundary {
  actual_dataset_components: string[];
  simulated_components: string[];
  auth_mode_note: string;
}

export interface WorkbenchSettingsPayload {
  default_capacity: number;
  default_acquisition_budget: number;
  polling_interval_ms: number;
  reliability_warning_threshold: number;
  auto_refresh_jobs: boolean;
  updated_by: string;
  note: string;
}

export interface SystemSettingsHistoryEntry extends WorkbenchSettingsPayload {
  id: number;
  setting_key: string;
  updated_at: string;
}

export interface SystemSettingsResponse {
  app_name: string;
  app_env: string;
  app_version: string;
  api_v1_prefix: string;
  database_target: string;
  cors_origins: string[];
  workbench: WorkbenchSettingsPayload;
  last_updated_at: string | null;
  data_boundaries: DataProvenanceBoundary;
  recent_changes: SystemSettingsHistoryEntry[];
}

export interface PersistenceCounts {
  dataset_ingestion_runs: number;
  acquisition_runs: number;
  acquisition_events: number;
  graph_update_runs: number;
  graph_update_outcomes: number;
  investigation_feedback: number;
  background_jobs: number;
  settings_audit_entries: number;
}

export interface DashboardSummaryResponse {
  generated_at: string;
  pipeline_readiness: Record<string, boolean>;
  dataset_summary: {
    clean_transactions: number | null;
    clean_edges: number | null;
    illicit_count: number | null;
    licit_count: number | null;
    unknown_count: number | null;
    timestep_min: number | null;
    timestep_max: number | null;
  };
  graph_summary: {
    num_nodes: number | null;
    num_edges: number | null;
    mean_degree: number | null;
    weakly_connected_components: number | null;
  };
  model_summary: {
    best_baseline_name: string | null;
    best_baseline_pr_auc: number | null;
    best_gnn_name: string | null;
    best_gnn_pr_auc: number | null;
    best_gnn_roc_auc: number | null;
  };
  group_summary: {
    suspicious_groups: number | null;
    control_groups: number | null;
    mean_suspicious_size: number | null;
    labeled_illicit_purity: number | null;
  };
  provenance_summary: {
    mechanism: string | null;
    missing_rate: number | null;
    state_counts: Record<string, number> | null;
  };
  reliability_summary: {
    mean_reliability: number | null;
    mean_coverage: number | null;
    ece: number | null;
    high_risk_low_reliability_count: number | null;
  };
  acquisition_summary: {
    budget_tested: number | null;
    selective_gain: number | null;
    selective_hr_lr_reduction: number | null;
  };
  graph_update_summary: {
    latest_speedup_ratio: number | null;
    max_abs_diff_vs_full: number | null;
  };
  drift_summary: {
    adwin_drift_timesteps: number | null;
    cold_start_nodes: number | null;
    zero_history_nodes: number | null;
  };
  investigation_summary: {
    total_cases: number | null;
    exposure_supported: boolean | null;
    action_counts: Record<string, number> | null;
  };
  persistence_counts: PersistenceCounts;
  data_boundaries: DataProvenanceBoundary;
}

export interface TransactionDossierResponse {
  tx_id: number;
  found: boolean;
  record: {
    tx_id: number;
    timestep: number;
    split: string;
    label: string;
    sample_features: Record<string, number>;
  } | null;
  gnn_predictions: Array<{
    model_key: string;
    display_name: string;
    family: string;
    fraud_probability: number;
    threshold: number;
    predicted_label: string;
  }>;
  baseline_predictions: Array<{
    model_key: string;
    display_name: string;
    family: string;
    fraud_probability: number;
    threshold: number;
    predicted_label: string;
  }>;
  reliability: Record<string, unknown> | null;
  cold_start_drift: Record<string, unknown> | null;
  investigation_case: Record<string, unknown> | null;
  data_origins: Record<string, string>;
  warnings: string[];
}

export interface JobCatalogEntry {
  job_type: string;
  title: string;
  phase: string;
  description: string;
  estimated_duration: string;
}

export interface BackgroundJobItem {
  job_id: string;
  job_type: string;
  title: string;
  status: string;
  progress_pct: number;
  current_stage: string;
  params: Record<string, unknown>;
  result_summary: Record<string, unknown> | null;
  error_message: string | null;
  triggered_by: string;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  updated_at: string;
}

export interface JobListResponse {
  total: number;
  active_count: number;
  items: BackgroundJobItem[];
}
