export type AcquisitionStrategy =
  | "selective_reliability_aware"
  | "highest_risk_region"
  | "fixed_priority"
  | "random";

export type AcquisitionFormulation =
  | "submodular_ratio"
  | "cost_normalized_ratio"
  | "lagrangian_penalized"
  | "reliability_only_ratio";

export interface AcquisitionStatusResponse {
  inputs_ready: boolean;
  acquisition_ready: boolean;
  generated_at: string | null;
  default_budget: number;
  cost_weights: Record<string, number>;
  active_requests_executed: number;
  artifacts: {
    candidates_csv: string | null;
    report_json: string | null;
  };
}

export interface StrategyComparisonRow {
  strategy: AcquisitionStrategy;
  formulation: string;
  budget: number;
  requests_executed: number;
  verified_count: number;
  rejected_count: number;
  total_cost: number;
  touched_nodes_count: number;
  touched_reliability_gain: number;
  cumulative_reliability_gain: number;
  mean_reliability_gain: number;
  coverage_gain: number;
  hr_lr_reduction: number;
  brier_reduction: number;
  quality_gain_per_request: number;
  quality_gain_per_cost: number;
}

export interface AblationResultRow {
  variant_name: string;
  label: string;
  requests_executed: number;
  verified_count: number;
  total_cost: number;
  cumulative_reliability_gain: number;
  touched_reliability_gain: number;
  hr_lr_reduction: number;
  brier_reduction: number;
  quality_gain_per_request: number;
  quality_gain_per_cost: number;
}

export interface AcquisitionReport {
  generated_at: string;
  model_key: string;
  display_name: string;
  model_threshold: number;
  default_budget: number;
  cost_weights: Record<string, number>;
  utility_weights: Record<string, number>;
  total_candidates_evaluated: number;
  baseline_metrics: {
    mean_reliability: number;
    mean_coverage: number;
    mean_stability: number;
    high_risk_low_reliability_count: number;
    incomplete_dependent_count: number;
    test_pr_auc: number;
    test_f1: number;
    test_brier: number;
    test_ece: number;
  };
  strategy_comparison: StrategyComparisonRow[];
  ablation_results: AblationResultRow[];
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface AcquisitionReportResponse {
  available: boolean;
  report: AcquisitionReport | null;
}

export interface AcquisitionCandidateItem {
  edge_id: string;
  src_tx_id: number;
  dst_tx_id: number;
  timestep: number;
  split: string;
  provenance_state: string;
  affected_groups: string[];
  max_endpoint_risk: number;
  min_endpoint_reliability: number;
  expected_delta_q: number;
  retrieval_cost: number;
  utility_per_cost: number;
  selection_reason: string;
}

export interface AcquisitionCandidateListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: AcquisitionCandidateItem[];
}

export interface AcquisitionEventItem {
  edge_id: string;
  src_tx_id: number;
  dst_tx_id: number;
  prior_state: string;
  cost: number;
  expected_delta_q: number;
  utility_per_cost: number;
  verified: boolean;
  verification_message: string;
  selection_reason: string;
  affected_groups: string;
}

export interface AcquisitionExecuteResponse {
  run_id: string;
  strategy: string;
  formulation: string;
  budget: number;
  requests_executed: number;
  verified_count: number;
  rejected_count: number;
  total_cost: number;
  touched_nodes_count: number;
  touched_reliability_gain: number;
  cumulative_reliability_gain: number;
  mean_reliability_gain: number;
  coverage_gain: number;
  hr_lr_reduction: number;
  brier_reduction: number;
  quality_gain_per_request: number;
  quality_gain_per_cost: number;
  before_metrics: Record<string, number>;
  after_metrics: Record<string, number>;
  events: AcquisitionEventItem[];
}

export interface AcquisitionRunSummary {
  run_id: string;
  created_at: string;
  strategy: string;
  formulation: string;
  budget: number;
  requests_executed: number;
  verified_count: number;
  rejected_count: number;
  total_cost: number;
  cumulative_reliability_gain: number;
  touched_reliability_gain: number;
  hr_lr_reduction: number;
  before_mean_reliability: number;
  after_mean_reliability: number;
}

export interface AcquisitionHistoryResponse {
  runs: AcquisitionRunSummary[];
  recent_events: AcquisitionEventItem[];
}
