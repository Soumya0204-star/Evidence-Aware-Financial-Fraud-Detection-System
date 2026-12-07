import { apiClient } from "@/lib/api/client";
import type {
  DataDictionaryResponse,
  DatasetAuditResponse,
  DatasetStatusResponse,
  TransactionSearchResponse,
} from "@/types/datasets";

export async function fetchDatasetStatus(): Promise<DatasetStatusResponse> {
  const response = await apiClient.get<DatasetStatusResponse>("/datasets/status");
  return response.data;
}

export async function triggerDatasetIngestion(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/datasets/ingest",
    {},
    { timeout: 120000 }
  );
  return response.data;
}

export async function fetchDatasetAudit(): Promise<DatasetAuditResponse> {
  const response = await apiClient.get<DatasetAuditResponse>("/datasets/audit");
  return response.data;
}

export async function fetchDataDictionary(): Promise<DataDictionaryResponse> {
  const response = await apiClient.get<DataDictionaryResponse>(
    "/datasets/dictionary"
  );
  return response.data;
}

export interface TransactionQueryParams {
  tx_id?: number;
  split?: string;
  label?: string;
  timestep?: number;
  limit?: number;
  offset?: number;
}

export async function fetchTransactions(
  params: TransactionQueryParams
): Promise<TransactionSearchResponse> {
  const response = await apiClient.get<TransactionSearchResponse>(
    "/transactions",
    { params }
  );
  return response.data;
}
