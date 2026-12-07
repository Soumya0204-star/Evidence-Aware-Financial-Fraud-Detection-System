import { apiClient } from "@/lib/api/client";
import type {
  MissingnessMechanism,
  ProvenanceEdgeDetailResponse,
  ProvenanceEdgeListResponse,
  ProvenanceReportResponse,
  ProvenanceState,
  ProvenanceStatusResponse,
} from "@/types/provenance";

export async function fetchProvenanceStatus(): Promise<ProvenanceStatusResponse> {
  const response = await apiClient.get<ProvenanceStatusResponse>(
    "/provenance/status"
  );
  return response.data;
}

export interface SimulateProvenancePayload {
  mechanism: MissingnessMechanism;
  missing_rate: number;
  run_benchmark: boolean;
}

export async function triggerProvenanceSimulation(
  payload: SimulateProvenancePayload
): Promise<{ status: string; message: string }> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/provenance/simulate",
    payload,
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchProvenanceReport(): Promise<ProvenanceReportResponse> {
  const response = await apiClient.get<ProvenanceReportResponse>(
    "/provenance/report"
  );
  return response.data;
}

export interface ProvenanceEdgeQuery {
  state?: ProvenanceState;
  split?: "train" | "val" | "test";
  timestep?: number;
  tx_id?: number;
  limit?: number;
  offset?: number;
}

export async function fetchProvenanceEdges(
  params: ProvenanceEdgeQuery
): Promise<ProvenanceEdgeListResponse> {
  const response = await apiClient.get<ProvenanceEdgeListResponse>(
    "/provenance/edges",
    { params }
  );
  return response.data;
}

export async function fetchProvenanceEdgeDetail(
  edgeId: string
): Promise<ProvenanceEdgeDetailResponse> {
  const response = await apiClient.get<ProvenanceEdgeDetailResponse>(
    `/provenance/edges/${encodeURIComponent(edgeId)}`
  );
  return response.data;
}
