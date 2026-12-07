import type { ClassificationMetricsBlock } from "@/types/models";

export interface GNNStatusResponse {
  phase2_ready: boolean;
  gnn_ready: boolean;
  trained_at: string | null;
  models: string[];
  artifacts: Record<string, string | null>;
}

export interface GNNModelEvaluationEntry {
  model_key: "graphsage" | "gat" | string;
  display_name: string;
  best_params: Record<string, unknown>;
  best_epoch: number;
  tuning_trials: Array<{
    params: Record<string, unknown>;
    val_pr_auc: number;
    best_epoch: number;
    fit_seconds: number;
    param_count: number;
  }>;
  training_history: Array<{
    epoch: number;
    train_loss: number;
    val_pr_auc: number;
  }>;
  selected_threshold: number;
  validation_metrics: ClassificationMetricsBlock;
  test_metrics: ClassificationMetricsBlock;
  test_metrics_at_050: ClassificationMetricsBlock;
  curves: {
    pr_curve: Array<{ recall: number; precision: number }>;
    roc_curve: Array<{ fpr: number; tpr: number }>;
  };
  resource_usage: {
    tuning_and_training_seconds: number;
    full_graph_inference_ms: number;
    param_count: number;
    process_rss_before_mb: number;
    process_rss_after_mb: number;
    rss_delta_mb: number;
    artifact_size_kb?: number;
  };
  checkpoint_filename: string;
}

export interface UnifiedComparisonRow {
  model_key: string;
  display_name: string;
  family: string;
  val_pr_auc: number;
  selected_threshold: number;
  test_precision: number;
  test_recall: number;
  test_f1: number;
  test_pr_auc: number;
  test_roc_auc: number;
  test_accuracy: number;
  train_seconds: number;
  artifact_size_kb?: number | null;
}

export interface GNNEvaluationReport {
  generated_at: string;
  random_seed: number;
  tuning_protocol: string;
  message_passing_explanation: string;
  split_metadata: Record<string, number | boolean>;
  accuracy_insufficiency: {
    test_labeled_total: number;
    test_illicit_count: number;
    test_illicit_rate: number;
    trivial_all_licit_accuracy: number;
    summary: string;
  };
  models: GNNModelEvaluationEntry[];
  comparison_table: UnifiedComparisonRow[];
  comparison_summary: string;
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface GNNEvaluationResponse {
  available: boolean;
  report: GNNEvaluationReport | null;
}

export interface GNNPredictionItem {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  is_labeled: boolean;
  fraud_probability: number;
  predicted_label: "illicit" | "licit";
  evidence_reliability: {
    status: string;
    score: number | null;
    note: string;
  };
}

export interface GNNPredictionsResponse {
  available: boolean;
  model_key: string;
  total_matching: number;
  limit: number;
  offset: number;
  items: GNNPredictionItem[];
}

export interface UnifiedModelScore {
  model_key: string;
  display_name: string;
  family: string;
  fraud_probability: number;
  threshold: number;
  predicted_label: "illicit" | "licit";
}

export interface TransactionPredictionResponse {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  is_labeled: boolean;
  gnn_predictions: UnifiedModelScore[];
  baseline_predictions: UnifiedModelScore[];
  evidence_reliability: {
    status: "not_assessed";
    reliability_score: number | null;
    is_reliability_computed: boolean;
    note: string;
  };
}

export interface ExplanationNode {
  tx_id: number;
  timestep: number;
  label: string;
  fraud_probability: number;
  importance_score: number;
  is_center: boolean;
}

export interface ExplanationEdge {
  id: string;
  source: number;
  target: number;
  importance_weight: number;
  weight_type: string;
}

export interface NeighborhoodExplanationResponse {
  tx_id: number;
  model_key: string;
  display_name: string;
  explanation_method: string;
  fraud_probability: number;
  threshold: number;
  predicted_label: "illicit" | "licit";
  true_label: string;
  evidence_reliability: {
    status: string;
    reliability_score: number | null;
    note: string;
  };
  nodes: ExplanationNode[];
  edges: ExplanationEdge[];
  top_contributing_neighbors: ExplanationNode[];
}
