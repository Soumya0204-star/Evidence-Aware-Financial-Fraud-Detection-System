import { apiClient } from "@/lib/api/client";
import type {
  InvestigationCaseDetailResponse,
  InvestigationCaseListResponse,
  InvestigationHistoryResponse,
  InvestigationReportResponse,
  InvestigationStatusResponse,
  InvestigatorFeedbackItem,
} from "@/types/investigations";

export async function fetchInvestigationsStatus(): Promise<InvestigationStatusResponse> {
  const response = await apiClient.get<InvestigationStatusResponse>(
    "/investigations/status"
  );
  return response.data;
}

export async function triggerInvestigationPrioritisation(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/investigations/prioritise",
    {},
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchInvestigationReport(): Promise<InvestigationReportResponse> {
  const response = await apiClient.get<InvestigationReportResponse>(
    "/investigations/report"
  );
  return response.data;
}

export interface InvestigationCasesQuery {
  recommended_action?: string;
  split?: "train" | "val" | "test";
  sort_by?:
    | "priority_score"
    | "fraud_probability"
    | "lowest_reliability"
    | "improvement_potential";
  capacity?: number;
  tx_id?: number;
  limit?: number;
  offset?: number;
}

export async function fetchInvestigationCases(
  params: InvestigationCasesQuery
): Promise<InvestigationCaseListResponse> {
  const response = await apiClient.get<InvestigationCaseListResponse>(
    "/investigations/cases",
    { params }
  );
  return response.data;
}

export async function fetchInvestigationCaseDetail(
  caseId: string
): Promise<InvestigationCaseDetailResponse> {
  const response = await apiClient.get<InvestigationCaseDetailResponse>(
    `/investigations/cases/${encodeURIComponent(caseId)}`
  );
  return response.data;
}

export interface SubmitFeedbackPayload {
  case_id: string;
  tx_id: number;
  disposition:
    | "confirmed_suspicious_pattern"
    | "false_positive_benign"
    | "insufficient_evidence_defer"
    | "needs_more_evidence";
  confidence: number;
  analyst_id: string;
  notes: string;
  is_validated: boolean;
  provenance?: string;
}

export async function submitInvestigatorFeedback(
  payload: SubmitFeedbackPayload
): Promise<InvestigatorFeedbackItem> {
  const response = await apiClient.post<InvestigatorFeedbackItem>(
    "/investigations/feedback",
    payload
  );
  return response.data;
}

export async function fetchInvestigationHistory(): Promise<InvestigationHistoryResponse> {
  const response = await apiClient.get<InvestigationHistoryResponse>(
    "/investigations/history"
  );
  return response.data;
}
