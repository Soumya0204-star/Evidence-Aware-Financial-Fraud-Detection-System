import { apiClient } from "@/lib/api/client";
import type {
  NodeReliabilityListResponse,
  ReliabilityReportResponse,
  ReliabilityStatusResponse,
  ReliabilityTier,
  RiskReliabilityQuadrant,
  TransactionReliabilityDetailResponse,
} from "@/types/reliability";

export async function fetchReliabilityStatus(): Promise<ReliabilityStatusResponse> {
  const response = await apiClient.get<ReliabilityStatusResponse>(
    "/reliability/status"
  );
  return response.data;
}

export async function triggerReliabilityAssessment(
  modelKey: "gat" | "graphsage" = "gat"
): Promise<{ status: string; message: string }> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/reliability/assess",
    { model_key: modelKey },
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchReliabilityReport(): Promise<ReliabilityReportResponse> {
  const response = await apiClient.get<ReliabilityReportResponse>(
    "/reliability/report"
  );
  return response.data;
}

export interface ReliabilityListQuery {
  tier?: ReliabilityTier;
  quadrant?: RiskReliabilityQuadrant;
  split?: "train" | "val" | "test";
  dependent_only?: boolean;
  tx_id?: number;
  sort_by?: "high_risk_low_reliability" | "lowest_reliability" | "highest_risk";
  limit?: number;
  offset?: number;
}

export async function fetchReliabilityTransactions(
  params: ReliabilityListQuery
): Promise<NodeReliabilityListResponse> {
  const response = await apiClient.get<NodeReliabilityListResponse>(
    "/reliability/transactions",
    { params }
  );
  return response.data;
}

export async function fetchTransactionReliabilityDetail(
  txId: number
): Promise<TransactionReliabilityDetailResponse> {
  const response = await apiClient.get<TransactionReliabilityDetailResponse>(
    `/reliability/transactions/${txId}`
  );
  return response.data;
}
