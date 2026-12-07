export interface GraphUpdateStatusResponse {
  inputs_ready: boolean;
  updates_ready: boolean;
  generated_at: string | null;
  model_key: string | null;
  active_observed_edges: number;
  architectural_note: string;
  artifacts: Record<string, string | null>;
}

export interface GraphUpdateJobStatusResponse {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed";
  progress_pct: number;
  message: string;
  started_at: string;
  completed_at: string | null;
  error: string | null;
}

export interface UpdateBenchmarkRow {
  graph_nodes: number;
  update_edges_count: number;
  affected_nodes_count: number;
  recomputed_nodes_count: number;
  recompute_fraction: number;
  incremental_latency_ms: number;
  full_latency_ms: number;
  speedup_ratio: number;
  incremental_peak_tracemalloc_mb: number;
  full_peak_tracemalloc_mb: number;
  max_abs_diff_vs_full: number;
  decision_flips_count: number;
}

export interface GraphUpdateReport {
  generated_at: string;
  model_key: string;
  display_name: string;
  model_threshold: number;
  architectural_limitation: string;
  benchmark_rows: UpdateBenchmarkRow[];
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface GraphUpdateReportResponse {
  available: boolean;
  report: GraphUpdateReport | null;
}

export interface VerificationOutcomeItem {
  edge_id: string;
  src_tx_id: number;
  dst_tx_id: number;
  timestep: number;
  source: string;
  verification_state?: string | null;
  accepted: boolean;
  status: string;
  reason: string;
}

export interface AffectedTxChangeItem {
  tx_id: number;
  prob_before: number;
  prob_after: number;
  abs_change: number;
  flipped_decision: boolean;
}

export interface RecomputationStats {
  affected_nodes_count: number;
  recomputed_nodes_count: number;
  full_graph_nodes: number;
  recompute_fraction: number;
  incremental_latency_ms: number;
  full_latency_ms: number;
  speedup_ratio: number;
  incremental_peak_tracemalloc_mb: number;
  full_peak_tracemalloc_mb: number;
  process_rss_mb: number;
  max_abs_prob_change: number;
  mean_abs_prob_change_affected: number;
  decision_flips_count: number;
  max_abs_diff_vs_full: number;
  affected_sample: AffectedTxChangeItem[];
}

export interface GraphUpdateSubmitResponse {
  update_id: string;
  total_submitted: number;
  accepted_count: number;
  rejected_count: number;
  edges_before: number;
  edges_after: number;
  outcomes: VerificationOutcomeItem[];
  recomputation: RecomputationStats;
}

export interface GraphUpdateRunSummary {
  update_id: string;
  created_at: string;
  total_submitted: number;
  accepted_count: number;
  rejected_count: number;
  edges_before: number;
  edges_after: number;
  affected_nodes_count: number;
  recomputed_nodes_count: number;
  incremental_latency_ms: number;
  full_latency_ms: number;
  speedup_ratio: number;
  max_abs_diff_vs_full: number;
  decision_flips_count: number;
}

export interface GraphUpdateHistoryResponse {
  runs: GraphUpdateRunSummary[];
  recent_outcomes: VerificationOutcomeItem[];
}
