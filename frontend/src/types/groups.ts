export interface GroupStatusResponse {
  inputs_ready: boolean;
  groups_ready: boolean;
  analyzed_at: string | null;
  suspicious_group_count: number;
  control_group_count: number;
  explicit_group_labels_available: boolean;
  artifacts: Record<string, string | null>;
}

export interface GroupFeatures {
  mean_gnn_prob: number;
  max_gnn_prob: number;
  p90_gnn_prob: number;
  high_risk_node_count: number;
  high_risk_node_ratio: number;
  high_risk_pair_edges: number;
  high_risk_pair_ratio: number;
  longest_directed_path: number;
  multi_hop_high_risk_paths: number;
  diamond_parallel_pairs: number;
  subgraph_density: number;
  avg_clustering: number;
  triangle_count: number;
  max_in_degree: number;
  max_out_degree: number;
  is_dag: boolean;
  cycle_count: number;
  structural_coordination_score: number;
}

export interface GroupPosthocEval {
  known_illicit: number;
  known_licit: number;
  unknown_count: number;
  labeled_coverage: number;
  illicit_purity_among_labeled: number | null;
}

export interface GroupSummaryItem {
  group_id: string;
  group_type: "suspicious" | "control";
  split: string;
  timestep_min: number;
  timestep_max: number;
  node_count: number;
  edge_count: number;
  group_risk_score: number;
  risk_tier: "high" | "medium" | "low";
  features: GroupFeatures;
  posthoc_evaluation: GroupPosthocEval;
  evidence_reliability: {
    status: string;
    score: number | null;
    note: string;
  };
}

export interface GroupMember {
  tx_id: number;
  timestep: number;
  split: string;
  true_label: string;
  is_labeled: boolean;
  prob_gat: number;
  prob_graphsage: number;
  prob_combined: number;
  is_high_risk_node: boolean;
  in_degree: number;
  out_degree: number;
}

export interface GroupEdge {
  id: string;
  source: number;
  target: number;
  is_high_risk_pair: boolean;
}

export interface GroupDetailResponse extends GroupSummaryItem {
  members: GroupMember[];
  edges: GroupEdge[];
}

export interface GroupCollectionSummary {
  group_count: number;
  total_member_nodes: number;
  total_edges: number;
  mean_group_risk_score: number;
  max_group_risk_score: number;
  known_illicit: number;
  known_licit: number;
  unknown_nodes: number;
  overall_labeled_illicit_purity: number | null;
  tier_counts: Record<string, number>;
}

export interface GroupReportPayload {
  generated_at: string;
  parameters: Record<string, unknown>;
  evaluation: {
    explicit_group_labels_available: boolean;
    dataset_limitation_note: string;
    evaluation_criteria: string[];
    suspicious_summary: GroupCollectionSummary;
    control_summary: GroupCollectionSummary;
    test_split_suspicious_summary: GroupCollectionSummary;
    group_vs_transaction_comparison: {
      background_labeled_illicit_rate: number;
      tx_level_flagged_labeled_count: number;
      tx_level_flagged_illicit_count: number;
      tx_level_flagged_precision: number;
      group_level_labeled_illicit_purity: number | null;
      group_enrichment_lift_vs_background: number | null;
      unknown_nodes_surfaced_in_groups: number;
      sub_threshold_bridge_nodes_in_groups: number;
    };
  };
  figures: Record<string, string>;
  total_pipeline_seconds: number;
}

export interface GroupReportResponse {
  available: boolean;
  report: GroupReportPayload | null;
}

export interface GroupListResponse {
  available: boolean;
  total_matching: number;
  limit: number;
  offset: number;
  items: GroupSummaryItem[];
}
