export interface DriftStatusResponse {
  inputs_ready: boolean;
  drift_ready: boolean;
  generated_at: string | null;
  cold_start_total: number | null;
  adwin_alerts_count: number | null;
  limitations: string[];
  cold_start_note: string;
  artifacts: Record<string, string | null>;
}

export interface DriftTimelinePoint {
  timestep: number;
  split: string;
  node_count: number;
  mean_degree: number;
  cold_start_share: number;
  feature_psi_l2: number;
  feature_mean_ks: number;
  labeled_count: number;
  empirical_illicit_rate: number | null;
  mean_predicted_prob: number | null;
  predicted_illicit_rate: number | null;
  gat_pr_auc?: number | null;
  gat_f1?: number | null;
  xgb_pr_auc?: number | null;
  adwin_feature_alert: boolean;
  ph_feature_alert: boolean;
  adwin_structure_alert: boolean;
  ph_structure_alert: boolean;
  adwin_concept_alert: boolean;
  ph_concept_alert: boolean;
}

export interface ControlledDriftScenario {
  scenario: string;
  label: string;
  feature_psi_l2: number;
  pr_auc: number;
  roc_auc: number;
  f1: number;
}

export interface AdaptationStrategyRow {
  strategy_key: string;
  label: string;
  adaptation_frequency: number;
  adaptation_timesteps: number[];
  overhead_seconds: number;
  test_pr_auc: number;
  test_roc_auc: number;
  test_f1: number;
  test_precision: number;
  test_recall: number;
  test_brier: number;
  test_ece: number;
}

export interface ColdStartTierModelMetrics {
  display_name: string;
  pr_auc: number;
  roc_auc: number;
  f1: number;
  precision: number;
  recall: number;
  brier_score: number;
}

export interface ColdStartTierEval {
  test_labeled_count: number;
  test_illicit_count: number;
  mean_evidence_availability: number;
  models: Record<string, ColdStartTierModelMetrics>;
}

export interface DriftReport {
  generated_at: string;
  graph_source: string;
  drift_analysis: {
    timeline: DriftTimelinePoint[];
    alerts_summary: {
      adwin_feature_timesteps: number[];
      ph_feature_timesteps: number[];
      adwin_structure_timesteps: number[];
      ph_structure_timesteps: number[];
      adwin_concept_timesteps: number[];
      ph_concept_timesteps: number[];
    };
    limitations: string[];
  };
  controlled_drift_experiment: {
    available: boolean;
    scenarios: ControlledDriftScenario[];
  };
  adaptation_evaluation: {
    pre_drift_val_metrics: Record<string, number>;
    post_drift_strategies: AdaptationStrategyRow[];
  };
  cold_start_analysis: {
    summary: {
      total_nodes: number;
      tier_counts: Record<string, number>;
      cold_start_total: number;
      cold_start_share_pct: number;
      assessment_status_counts: Record<string, number>;
      limitation_note: string;
    };
    tier_evaluation: Record<string, ColdStartTierEval>;
  };
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface DriftReportResponse {
  available: boolean;
  report: DriftReport | null;
}

export interface ColdStartNodeItem {
  tx_id: number;
  timestep: number;
  split: string;
  observed_degree: number;
  history_tier: string;
  is_cold_start: boolean;
  evidence_availability_score: number;
  evidence_reliability_score: number;
  prob_gat: number;
  prob_xgboost: number;
  prob_cold_start_hybrid: number;
  assessment_status: string;
  uncertain_due_to_history?: boolean;
  uncertainty_reason?: string;
}

export interface ColdStartListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: ColdStartNodeItem[];
}
