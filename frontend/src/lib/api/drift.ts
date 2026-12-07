import { apiClient } from "@/lib/api/client";
import type {
  ColdStartListResponse,
  DriftReportResponse,
  DriftStatusResponse,
} from "@/types/drift";

export async function fetchDriftStatus(): Promise<DriftStatusResponse> {
  const response = await apiClient.get<DriftStatusResponse>("/drift/status");
  return response.data;
}

export async function triggerDriftAnalysis(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/drift/analyze",
    {},
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchDriftReport(): Promise<DriftReportResponse> {
  const response = await apiClient.get<DriftReportResponse>("/drift/report");
  return response.data;
}

export interface ColdStartQuery {
  history_tier?: "zero_history" | "low_history" | "established";
  assessment_status?:
    | "high_risk_evidenced"
    | "high_risk_low_evidence"
    | "inconclusive_low_evidence"
    | "low_risk_evidenced";
  split?: "train" | "val" | "test";
  tx_id?: number;
  limit?: number;
  offset?: number;
}

export async function fetchColdStartNodes(
  params: ColdStartQuery
): Promise<ColdStartListResponse> {
  const response = await apiClient.get<ColdStartListResponse>(
    "/drift/cold-start",
    { params }
  );
  return response.data;
}
