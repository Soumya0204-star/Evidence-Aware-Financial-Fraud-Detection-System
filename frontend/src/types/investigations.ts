export interface InvestigationStatusResponse {
  inputs_ready: boolean;
  investigations_ready: boolean;
  generated_at: string | null;
  default_capacity: number;
  exposure_supported: boolean;
  decision_support_disclaimer: string;
  exposure_note: string;
  artifacts: Record<string, string | null>;
}

export interface RankingEvaluationRow {
  ranker: string;
  k: number;
  precision_at_k: number;
  recall_at_k: number;
  ndcg_at_k: number;
  map_at_k: number;
  illicit_hits_at_k: number;
  mean_reliability_at_k: number;
  well_evidenced_share_at_k: number;
  evidence_improvable_share_at_k: number;
}

export interface FeedbackConditionRow {
  condition_key: string;
  label: string;
  feedback_records_used: number;
  test_pr_auc: number;
  test_f1: number;
  test_brier: number;
  precision_at_100: number;
  ndcg_at_100: number;
}

export interface InvestigationReport {
  generated_at: string;
  decision_support_disclaimer: string;
  exposure_supported: boolean;
  exposure_note: string;
  weights: Record<string, number>;
  total_cases: number;
  action_counts: Record<string, number>;
  ranking_evaluation: {
    test_labeled_count: number;
    test_illicit_count?: number;
    rows: RankingEvaluationRow[];
  };
  feedback_experiment: {
    feedback_pool_total: number;
    validated_feedback_accepted: number;
    unvalidated_or_deferred_excluded: number;
    results: FeedbackConditionRow[];
  };
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface InvestigationReportResponse {
  available: boolean;
  report: InvestigationReport | null;
}

export interface InvestigationCaseItem {
  case_id: string;
  tx_id: number;
  timestep: number;
  split: string;
  priority_rank: number;
  priority_score: number;
  fraud_probability: number;
  evidence_reliability_score: number;
  evidence_completeness: number;
  evidence_improvement_potential: number;
  non_observed_incident_edges: number;
  suspicious_groups: string[];
  exposure_supported: boolean;
  financial_exposure: number | null;
  recommended_action: string;
  priority_reason: string;
}

export interface InvestigationCaseListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: InvestigationCaseItem[];
}

export interface InvestigatorFeedbackItem {
  feedback_id: string;
  created_at: string;
  case_id: string;
  tx_id: number;
  disposition: string;
  confidence: number;
  analyst_id: string;
  notes: string;
  is_validated: boolean;
  provenance: string;
  is_simulated: boolean;
}

export interface InvestigationCaseDetailResponse extends InvestigationCaseItem {
  decision_support_disclaimer: string;
  exposure_note: string;
  feedback_history: InvestigatorFeedbackItem[];
}

export interface InvestigationHistoryResponse {
  total_feedback: number;
  validated_count: number;
  items: InvestigatorFeedbackItem[];
}
