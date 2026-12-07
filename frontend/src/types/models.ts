export interface BaselineStatusResponse {
  phase1_ready: boolean;
  baselines_ready: boolean;
  trained_at: string | null;
  models: string[];
  artifacts: Record<string, string | null>;
}

export interface ConfusionMatrixCounts {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ClassificationMetricsBlock {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  pr_auc: number;
  roc_auc: number;
  accuracy: number;
  balanced_accuracy: number;
  confusion_matrix: ConfusionMatrixCounts;
  support: {
    total_labeled: number;
    illicit: number;
    licit: number;
    predicted_illicit: number;
  };
}

export interface ModelEvaluationEntry {
  model_key: "logistic_regression" | "random_forest" | "xgboost" | string;
  display_name: string;
  best_params: Record<string, unknown>;
  tuning_trials: Array<{
    params: Record<string, unknown>;
    val_pr_auc: number;
    fit_seconds: number;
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
    test_inference_ms: number;
    process_rss_before_mb: number;
    process_rss_after_mb: number;
    rss_delta_mb: number;
    artifact_size_kb?: number;
  };
  artifact_filename: string;
}

export interface BaselineEvaluationReport {
  generated_at: string;
  random_seed: number;
  tuning_protocol: string;
  split_metadata: {
    feature_count: number;
    train_labeled_rows: number;
    train_illicit: number;
    train_licit: number;
    val_labeled_rows: number;
    val_illicit: number;
    val_licit: number;
    test_labeled_rows: number;
    test_illicit: number;
    test_licit: number;
    test_total_including_unknown: number;
    train_timestep_range: [number, number];
    val_timestep_range: [number, number];
    test_timestep_range: [number, number];
  };
  accuracy_insufficiency: {
    test_labeled_total: number;
    test_illicit_count: number;
    test_licit_count: number;
    test_illicit_rate: number;
    trivial_all_licit_accuracy: number;
    trivial_all_licit_recall: number;
    summary: string;
  };
  models: ModelEvaluationEntry[];
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface BaselineEvaluationResponse {
  available: boolean;
  report: BaselineEvaluationReport | null;
}

export interface BaselinePredictionItem {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  is_labeled: boolean;
  fraud_probability: number;
  predicted_label: "illicit" | "licit";
}

export interface BaselinePredictionsResponse {
  available: boolean;
  model_key: string;
  total_matching: number;
  limit: number;
  offset: number;
  items: BaselinePredictionItem[];
}

export interface SingleTransactionPredictionResponse {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  is_labeled: boolean;
  predictions: Array<{
    model_key: string;
    display_name: string;
    fraud_probability: number;
    threshold: number;
    predicted_label: "illicit" | "licit";
  }>;
}
