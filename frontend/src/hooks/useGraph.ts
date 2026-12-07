import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchGraphStatistics,
  fetchGraphStatus,
  fetchNeighborhood,
  fetchSampleSeedNodes,
  fetchTimestepSnapshot,
  triggerGraphBuild,
  type NeighborhoodParams,
} from "@/lib/api/graph";

export const GRAPH_QUERY_KEYS = {
  status: ["graph", "status"] as const,
  statistics: ["graph", "statistics"] as const,
  seeds: ["graph", "seeds"] as const,
  neighborhood: (params: NeighborhoodParams) =>
    ["graph", "neighborhood", params] as const,
  snapshot: (timestep: number, maxNodes: number) =>
    ["graph", "snapshot", timestep, maxNodes] as const,
};

export function useGraphStatus() {
  return useQuery({
    queryKey: GRAPH_QUERY_KEYS.status,
    queryFn: fetchGraphStatus,
    retry: 1,
  });
}

export function useGraphStatistics(enabled = true) {
  return useQuery({
    queryKey: GRAPH_QUERY_KEYS.statistics,
    queryFn: fetchGraphStatistics,
    enabled,
    retry: 1,
  });
}

export function useSampleSeedNodes(enabled = true) {
  return useQuery({
    queryKey: GRAPH_QUERY_KEYS.seeds,
    queryFn: fetchSampleSeedNodes,
    enabled,
    retry: 1,
  });
}

export function useNeighborhood(params: NeighborhoodParams | null) {
  return useQuery({
    queryKey: params
      ? GRAPH_QUERY_KEYS.neighborhood(params)
      : ["graph", "neighborhood", "idle"],
    queryFn: () => fetchNeighborhood(params!),
    enabled: Boolean(params && params.txId > 0),
    retry: 0,
  });
}

export function useTimestepSnapshot(
  timestep: number,
  maxNodes: number,
  enabled: boolean
) {
  return useQuery({
    queryKey: GRAPH_QUERY_KEYS.snapshot(timestep, maxNodes),
    queryFn: () => fetchTimestepSnapshot(timestep, maxNodes),
    enabled: enabled && timestep >= 1,
    retry: 0,
  });
}

export function useBuildGraph() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerGraphBuild,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["graph"] });
    },
  });
}
