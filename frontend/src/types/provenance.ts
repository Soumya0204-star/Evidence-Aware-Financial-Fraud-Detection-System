export type ProvenanceState = "observed" | "missing" | "delayed" | "unverified";

export type MissingnessMechanism =
  | "random"
  | "temporal_delay"
  | "selective_regional";

export interface ProvenanceDisclosure {
  is_simulated: boolean;
  dataset_source: string;
  note: string;
}

export interface ProvenanceStatusResponse {
  phase2_ready: boolean;
  phase4_ready: boolean;
  provenance_ready: boolean;
  generated_at: string | null;
  active_mechanism: MissingnessMechanism | null;
  active_missing_rate: number | null;
  supported_mechanisms: string[];
  supported_missing_rates: number[];
  supported_states: ProvenanceState[];
  disclosure: ProvenanceDisclosure;
  artifacts: {
    reference_graph: string | null;
    observed_graph: string | null;
    provenance_ledger_csv: string | null;
    report_json: string | null;
  };
}

export interface StructuralMetrics {
  num_nodes: number;
  edge_count: number;
  edge_retention_rate: number;
  wcc_count: number;
  largest_wcc_size: number;
  largest_wcc_share: number;
  isolated_nodes: number;
  mean_total_degree: number;
  density: number;
}

export interface ConditionModelMetrics {
  display_name: string;
  threshold: number;
  pr_auc: number;
  roc_auc: number;
  f1: number;
  precision: number;
  recall: number;
  mean_abs_prob_shift: number;
  p95_abs_prob_shift: number;
  max_abs_prob_shift: number;
  prediction_flip_rate: number;
  prediction_flip_count: number;
  test_illicit_flip_count: number;
}

export interface BenchmarkCondition {
  condition_id: string;
  mechanism: MissingnessMechanism;
  missing_rate: number;
  missing_pct: number;
  is_reference: boolean;
  ledger_summary: {
    total_reference_edges: number;
    observed_edges_in_view: number;
    hidden_edges_count: number;
    effective_missing_rate: number;
    state_counts: Record<ProvenanceState, number>;
    mechanism: string;
    is_simulated: boolean;
  };
  structure: StructuralMetrics;
  models: Record<string, ConditionModelMetrics>;
}

export interface ProvenanceReport {
  generated_at: string;
  random_seed: number;
  disclosure: ProvenanceDisclosure;
  active_scenario: {
    mechanism: MissingnessMechanism;
    missing_rate: number;
    observed_edge_count: number;
    reference_edge_count: number;
    ledger_summary: BenchmarkCondition["ledger_summary"];
  };
  benchmark: {
    models_evaluated?: string[];
    test_labeled_nodes?: number;
    reference_baseline?: {
      structure: StructuralMetrics;
      models: Record<string, ConditionModelMetrics>;
    };
    conditions?: BenchmarkCondition[];
  };
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface ProvenanceReportResponse {
  available: boolean;
  report: ProvenanceReport | null;
}

export interface ProvenanceEdgeItem {
  edge_id: string;
  src_tx_id: number;
  dst_tx_id: number;
  src_timestep: number;
  dst_timestep: number;
  effective_timestep: number;
  split: string;
  provenance_state: ProvenanceState;
  in_observed_graph: boolean;
  source: string;
  observation_time: number | null;
  expected_arrival_time: number | null;
  verification_state: string;
  reason: string;
  mechanism: string;
  missing_rate: number;
  is_simulated: boolean;
}

export interface ProvenanceEdgeListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: ProvenanceEdgeItem[];
}

export interface ProvenanceEdgeDetailResponse extends ProvenanceEdgeItem {
  disclosure: ProvenanceDisclosure;
}
