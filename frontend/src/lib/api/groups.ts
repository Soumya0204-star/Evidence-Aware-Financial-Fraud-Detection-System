import { apiClient } from "@/lib/api/client";
import type {
  GroupDetailResponse,
  GroupListResponse,
  GroupReportResponse,
  GroupStatusResponse,
} from "@/types/groups";

export async function fetchGroupsStatus(): Promise<GroupStatusResponse> {
  const response = await apiClient.get<GroupStatusResponse>("/groups/status");
  return response.data;
}

export async function triggerGroupAnalysis(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/groups/analyze",
    {},
    { timeout: 180000 }
  );
  return response.data;
}

export async function fetchGroupReport(): Promise<GroupReportResponse> {
  const response = await apiClient.get<GroupReportResponse>("/groups/report");
  return response.data;
}

export interface GroupListQuery {
  group_type: "suspicious" | "control" | "all";
  split?: string;
  risk_tier?: string;
  min_size?: number;
  limit?: number;
  offset?: number;
}

export async function fetchGroupsList(
  params: GroupListQuery
): Promise<GroupListResponse> {
  const response = await apiClient.get<GroupListResponse>("/groups", {
    params,
  });
  return response.data;
}

export async function fetchGroupDetail(
  groupId: string
): Promise<GroupDetailResponse> {
  const response = await apiClient.get<GroupDetailResponse>(
    `/groups/${groupId}`
  );
  return response.data;
}
