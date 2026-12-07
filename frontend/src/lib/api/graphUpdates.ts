import { apiClient } from "@/lib/api/client";
import type {
  GraphUpdateHistoryResponse,
  GraphUpdateJobStatusResponse,
  GraphUpdateReportResponse,
  GraphUpdateStatusResponse,
  GraphUpdateSubmitResponse,
} from "@/types/graphUpdates";

export async function fetchGraphUpdatesStatus(): Promise<GraphUpdateStatusResponse> {
  const response = await apiClient.get<GraphUpdateStatusResponse>(
    "/graph-updates/status"
  );
  return response.data;
}

export async function startGraphUpdateBenchmarkJob(
  modelKey: "gat" | "graphsage" = "gat"
): Promise<GraphUpdateJobStatusResponse> {
  const response = await apiClient.post<GraphUpdateJobStatusResponse>(
    "/graph-updates/benchmark/start",
    { model_key: modelKey }
  );
  return response.data;
}

export async function fetchGraphUpdateJobStatus(
  jobId: string
): Promise<GraphUpdateJobStatusResponse> {
  const response = await apiClient.get<GraphUpdateJobStatusResponse>(
    `/graph-updates/jobs/${jobId}`
  );
  return response.data;
}

export async function fetchGraphUpdateReport(): Promise<GraphUpdateReportResponse> {
  const response = await apiClient.get<GraphUpdateReportResponse>(
    "/graph-updates/report"
  );
  return response.data;
}

export interface SubmitGraphUpdatesPayload {
  records?: Array<{
    src_tx_id: number;
    dst_tx_id: number;
    timestep: number;
    source: string;
    verification_state: string;
    reason?: string;
    is_simulated?: boolean;
  }>;
  sample_valid_count?: number;
  include_invalid_demo?: boolean;
  verify_full_equivalence?: boolean;
  model_key?: "gat" | "graphsage";
}

export async function submitGraphUpdates(
  payload: SubmitGraphUpdatesPayload
): Promise<GraphUpdateSubmitResponse> {
  const response = await apiClient.post<GraphUpdateSubmitResponse>(
    "/graph-updates/submit",
    payload,
    { timeout: 120000 }
  );
  return response.data;
}

export async function fetchGraphUpdateHistory(): Promise<GraphUpdateHistoryResponse> {
  const response = await apiClient.get<GraphUpdateHistoryResponse>(
    "/graph-updates/history"
  );
  return response.data;
}

export async function resetGraphUpdateWorkspace(): Promise<{ status: string }> {
  const response = await apiClient.post<{ status: string }>(
    "/graph-updates/reset",
    {}
  );
  return response.data;
}
