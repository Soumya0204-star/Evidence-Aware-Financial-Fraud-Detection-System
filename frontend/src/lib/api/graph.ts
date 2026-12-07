import { apiClient } from "@/lib/api/client";
import type {
  GraphStatisticsResponse,
  GraphStatusResponse,
  GraphSubgraphResponse,
  SampleSeedNodesResponse,
} from "@/types/graph";

export async function fetchGraphStatus(): Promise<GraphStatusResponse> {
  const response = await apiClient.get<GraphStatusResponse>("/graph/status");
  return response.data;
}

export async function triggerGraphBuild(): Promise<{
  status: string;
  message: string;
  snapshot_count: number;
}> {
  const response = await apiClient.post<{
    status: string;
    message: string;
    snapshot_count: number;
  }>("/graph/build", {}, { timeout: 180000 });
  return response.data;
}

export async function fetchGraphStatistics(): Promise<GraphStatisticsResponse> {
  const response = await apiClient.get<GraphStatisticsResponse>(
    "/graph/statistics"
  );
  return response.data;
}

export async function fetchSampleSeedNodes(): Promise<SampleSeedNodesResponse> {
  const response = await apiClient.get<SampleSeedNodesResponse>(
    "/graph/sample-nodes"
  );
  return response.data;
}

export interface NeighborhoodParams {
  txId: number;
  hops: number;
  maxNodes: number;
  maxTimestep?: number;
}

export async function fetchNeighborhood({
  txId,
  hops,
  maxNodes,
  maxTimestep,
}: NeighborhoodParams): Promise<GraphSubgraphResponse> {
  const response = await apiClient.get<GraphSubgraphResponse>(
    `/graph/neighborhood/${txId}`,
    {
      params: {
        hops,
        max_nodes: maxNodes,
        ...(maxTimestep !== undefined ? { max_timestep: maxTimestep } : {}),
      },
    }
  );
  return response.data;
}

export async function fetchTimestepSnapshot(
  timestep: number,
  maxNodes = 120
): Promise<GraphSubgraphResponse> {
  const response = await apiClient.get<GraphSubgraphResponse>(
    `/graph/snapshots/${timestep}`,
    { params: { max_nodes: maxNodes } }
  );
  return response.data;
}
