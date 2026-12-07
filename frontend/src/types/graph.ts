export interface GraphSchemaInfo {
  dataset_name: string;
  graph_type: string;
  node_types: string[];
  edge_types: string[];
  node_attributes: string[];
  edge_attributes: string[];
  label_encoding: Record<string, number>;
  unsupported_entities: Array<{
    entity: string;
    status: string;
    reason: string;
  }>;
}

export interface GraphStatusResponse {
  phase1_ready: boolean;
  graph_ready: boolean;
  snapshot_count: number;
  built_at: string | null;
  schema: GraphSchemaInfo;
  artifacts: Record<string, string | null>;
}

export interface DegreeSummary {
  min: number;
  mean: number;
  median: number;
  std: number;
  p95: number;
  max: number;
  zero_degree_nodes: number;
}

export interface GraphBlockStats {
  node_count: number;
  edge_count: number;
  density: number;
  isolated_nodes: number;
  label_counts: {
    illicit: number;
    licit: number;
    unknown: number;
  };
  degree_distribution: {
    in_degree: DegreeSummary;
    out_degree: DegreeSummary;
    total_degree: DegreeSummary;
    total_degree_buckets: Array<{ bucket: string; count: number }>;
  };
  connected_components: {
    weakly_connected_count: number;
    largest_wcc_size: number;
    largest_wcc_share: number;
    top_10_wcc_sizes: number[];
    strongly_connected_count: number;
    nontrivial_scc_count: number;
  };
}

export interface TemporalGrowthPoint {
  timestep: number;
  split: string;
  snapshot_nodes: number;
  snapshot_edges: number;
  snapshot_density: number;
  snapshot_wcc_count: number;
  snapshot_largest_wcc: number;
  snapshot_avg_total_degree: number;
  snapshot_max_total_degree: number;
  illicit_nodes: number;
  licit_nodes: number;
  unknown_nodes: number;
  cumulative_nodes: number;
  cumulative_edges: number;
  cumulative_density: number;
  cumulative_wcc_count: number;
  cumulative_largest_wcc: number;
}

export interface GraphStatisticsPayload {
  generated_at: string;
  schema: GraphSchemaInfo;
  global_statistics: GraphBlockStats;
  split_statistics: Record<string, GraphBlockStats>;
  temporal_growth: TemporalGrowthPoint[];
  snapshot_files: Record<string, string>;
  figures: Record<string, string>;
  temporal_consistency_verified: boolean;
}

export interface GraphStatisticsResponse {
  available: boolean;
  statistics: GraphStatisticsPayload | null;
}

export interface GraphNodeData {
  tx_id: number;
  timestep: number;
  split: string;
  label: "illicit" | "licit" | "unknown" | string;
  is_labeled: boolean;
  in_degree: number;
  out_degree: number;
  is_center: boolean;
}

export interface GraphEdgeData {
  id: string;
  source: number;
  target: number;
  src_timestep: number;
  dst_timestep: number;
  effective_timestep: number;
  is_cross_timestep: boolean;
}

export interface GraphSubgraphResponse {
  mode: "neighborhood" | "snapshot";
  node_count: number;
  edge_count: number;
  truncated: boolean;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  center_tx_id?: number | null;
  hops?: number | null;
  max_timestep?: number | null;
  timestep?: number | null;
  seed_tx_id?: number | null;
  total_snapshot_nodes?: number | null;
  snapshot_summary?: TemporalGrowthPoint | null;
}

export interface SampleSeedNode {
  tx_id: number;
  timestep: number;
  split: string;
  label: string;
  total_degree: number;
}

export interface SampleSeedNodesResponse {
  available: boolean;
  seeds: SampleSeedNode[];
}
