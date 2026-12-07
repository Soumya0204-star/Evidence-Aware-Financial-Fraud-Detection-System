export type ReliabilityTier = "high" | "medium" | "low";

export type RiskReliabilityQuadrant =
  | "high_risk_high_reliability"
  | "high_risk_low_reliability"
  | "low_risk_high_reliability"
  | "low_risk_low_reliability";

export interface ReliabilityStatusResponse {
  inputs_ready: boolean;
  reliability_ready: boolean;
  generated_at: string | null;
  model_key: string | null;
  num_perturbations: number | null;
  artifacts: {
    node_reliability_csv: string | null;
    report_json: string | null;
  };
}

export interface CalibrationBin {
  bin_index: number;
  bin_label: string;
  bin_midpoint: number;
  count: number;
  mean_predicted_prob: number;
  empirical_illicit_rate: number | null;
  calibration_gap: number;
}

export interface CalibrationBlock {
  sample_count: number;
  brier_score: number;
  ece: number;
  mce: number;
  positive_rate: number;
  mean_predicted_prob: number;
  bins: CalibrationBin[];
}

export interface TierValidationRow {
  count: number;
  illicit_count: number;
  pr_auc: number | null;
  f1: number | null;
  error_rate: number | null;
  brier_score: number | null;
  ece: number | null;
  mean_reliability: number | null;
}

export interface MissingnessSweepRow {
  missing_rate: number;
  missing_pct: number;
  observed_edges: number;
  mean_reliability: number;
  mean_coverage: number;
  mean_stability: number;
  low_reliability_share_pct: number;
  incomplete_dependent_share_pct: number;
  brier_score: number;
  ece: number;
}

export interface ScatterSamplePoint {
  tx_id: number;
  fraud_probability: number;
  evidence_reliability_score: number;
  coverage_score: number;
  stability_score: number;
  quadrant: RiskReliabilityQuadrant;
  true_label: string;
}

export interface ReliabilityReport {
  generated_at: string;
  model_key: string;
  display_name: string;
  model_threshold: number;
  num_perturbations: number;
  perturbation_drop_rate: number;
  weights: {
    coverage: number;
    stability: number;
    structural_support: number;
  };
  assumptions: string[];
  mathematical_definitions: Record<string, string>;
  summary: {
    total_transactions: number;
    mean_fraud_probability: number;
    mean_reliability: number;
    mean_coverage: number;
    mean_stability: number;
    tier_counts: Record<string, number>;
    quadrant_counts: Record<string, number>;
    dependent_on_incomplete_edges_count: number;
  };
  calibration: {
    overall: CalibrationBlock;
    high_reliability?: CalibrationBlock;
    medium_reliability?: CalibrationBlock;
    low_reliability?: CalibrationBlock;
  };
  tier_label_validation: Record<string, TierValidationRow>;
  explanation_stability: {
    sampled_nodes: number;
    mean_top3_jaccard: number;
    by_tier: Record<
      string,
      { count: number; mean_top3_jaccard: number | null }
    >;
    note: string;
  };
  missingness_comparison: MissingnessSweepRow[];
  scatter_sample: ScatterSamplePoint[];
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface ReliabilityReportResponse {
  available: boolean;
  report: ReliabilityReport | null;
}

export interface NodeReliabilityItem {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  fraud_probability: number;
  predicted_illicit: boolean;
  evidence_reliability_score: number;
  reliability_tier: ReliabilityTier;
  risk_reliability_quadrant: RiskReliabilityQuadrant;
  coverage_score: number;
  coverage_1hop: number;
  coverage_2hop: number;
  stability_score: number;
  structural_support: number;
  prob_std: number;
  prob_range: number;
  perturbation_flip_rate: number;
  observed_incident_edges: number;
  missing_incident_edges: number;
  delayed_incident_edges: number;
  unverified_incident_edges: number;
  dependent_on_incomplete_edges: boolean;
  reliability_reason: string;
}

export interface NodeReliabilityListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: NodeReliabilityItem[];
}

export interface SupportingRegionNode {
  tx_id: number;
  timestep: number;
  true_label: string;
  fraud_probability: number;
  evidence_reliability_score: number;
  reliability_tier: ReliabilityTier;
  is_center: boolean;
}

export interface SupportingRegionEdge {
  edge_id: string;
  src_tx_id: number;
  dst_tx_id: number;
  provenance_state: string;
  verification_state: string;
  reason: string;
  is_simulated: boolean;
}

export interface TransactionReliabilityDetailResponse
  extends NodeReliabilityItem {
  supporting_region: {
    center_tx_id: number;
    nodes: SupportingRegionNode[];
    edges: SupportingRegionEdge[];
  };
}
