import { apiClient } from "@/lib/api/client";
import type {
  AcquisitionCandidateListResponse,
  AcquisitionExecuteResponse,
  AcquisitionFormulation,
  AcquisitionHistoryResponse,
  AcquisitionReportResponse,
  AcquisitionStatusResponse,
  AcquisitionStrategy,
} from "@/types/acquisition";

export async function fetchAcquisitionStatus(): Promise<AcquisitionStatusResponse> {
  const response = await apiClient.get<AcquisitionStatusResponse>(
    "/acquisition/status"
  );
  return response.data;
}

export async function triggerAcquisitionBenchmark(
  modelKey: "gat" | "graphsage" = "gat"
): Promise<{ status: string; message: string }> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/acquisition/benchmark",
    { model_key: modelKey },
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchAcquisitionReport(): Promise<AcquisitionReportResponse> {
  const response = await apiClient.get<AcquisitionReportResponse>(
    "/acquisition/report"
  );
  return response.data;
}

export interface CandidateQuery {
  state?: "missing" | "delayed" | "unverified";
  split?: "train" | "val" | "test";
  limit?: number;
  offset?: number;
}

export async function fetchAcquisitionCandidates(
  params: CandidateQuery
): Promise<AcquisitionCandidateListResponse> {
  const response = await apiClient.get<AcquisitionCandidateListResponse>(
    "/acquisition/candidates",
    { params }
  );
  return response.data;
}

export interface ExecuteAcquisitionPayload {
  strategy: AcquisitionStrategy;
  budget: number;
  formulation: AcquisitionFormulation;
  model_key: "gat" | "graphsage";
}

export async function executeSimulatedRetrieval(
  payload: ExecuteAcquisitionPayload
): Promise<AcquisitionExecuteResponse> {
  const response = await apiClient.post<AcquisitionExecuteResponse>(
    "/acquisition/execute",
    payload,
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchAcquisitionHistory(): Promise<AcquisitionHistoryResponse> {
  const response = await apiClient.get<AcquisitionHistoryResponse>(
    "/acquisition/history"
  );
  return response.data;
}

export async function resetAcquisitionWorkspace(): Promise<{ status: string }> {
  const response = await apiClient.post<{ status: string }>(
    "/acquisition/reset",
    {}
  );
  return response.data;
}
