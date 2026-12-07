import { API_BASE_URL, apiClient } from "@/lib/api/client";
import type {
  BackgroundJobItem,
  DashboardSummaryResponse,
  DatabaseHealth,
  HealthCheckResponse,
  JobCatalogEntry,
  JobListResponse,
  SystemOverviewResponse,
  SystemSettingsResponse,
  TransactionDossierResponse,
  WorkbenchSettingsPayload,
} from "@/types/system";

export async function fetchHealth(): Promise<HealthCheckResponse> {
  const response = await apiClient.get<HealthCheckResponse>("/health");
  return response.data;
}

export async function fetchDatabaseHealth(): Promise<DatabaseHealth> {
  const response = await apiClient.get<DatabaseHealth>("/health/db");
  return response.data;
}

export async function fetchSystemOverview(): Promise<SystemOverviewResponse> {
  const response = await apiClient.get<SystemOverviewResponse>(
    "/system/overview"
  );
  return response.data;
}

export async function fetchDashboardSummary(): Promise<DashboardSummaryResponse> {
  const response = await apiClient.get<DashboardSummaryResponse>(
    "/system/dashboard"
  );
  return response.data;
}

export async function fetchSystemSettings(): Promise<SystemSettingsResponse> {
  const response = await apiClient.get<SystemSettingsResponse>(
    "/system/settings"
  );
  return response.data;
}

export async function saveWorkbenchSettings(
  payload: WorkbenchSettingsPayload
): Promise<SystemSettingsResponse> {
  const response = await apiClient.put<SystemSettingsResponse>(
    "/system/settings",
    payload
  );
  return response.data;
}

export async function fetchTransactionDossier(
  txId: number
): Promise<TransactionDossierResponse> {
  const response = await apiClient.get<TransactionDossierResponse>(
    `/transactions/${txId}/dossier`
  );
  return response.data;
}

export async function fetchJobCatalog(): Promise<{ jobs: JobCatalogEntry[] }> {
  const response = await apiClient.get<{ jobs: JobCatalogEntry[] }>(
    "/jobs/catalog"
  );
  return response.data;
}

export async function fetchBackgroundJobs(params?: {
  status?: string;
  job_type?: string;
  limit?: number;
}): Promise<JobListResponse> {
  const response = await apiClient.get<JobListResponse>("/jobs", { params });
  return response.data;
}

export async function enqueueBackgroundJob(payload: {
  job_type: string;
  params?: Record<string, unknown>;
  triggered_by?: string;
}): Promise<BackgroundJobItem> {
  const response = await apiClient.post<BackgroundJobItem>("/jobs", payload);
  return response.data;
}

export function buildJobsWebSocketUrl(): string {
  const base = API_BASE_URL.replace(/\/$/, "");
  if (base.startsWith("https://")) {
    return `wss://${base.slice("https://".length)}/jobs/ws`;
  }
  if (base.startsWith("http://")) {
    return `ws://${base.slice("http://".length)}/jobs/ws`;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${base}/jobs/ws`;
}
