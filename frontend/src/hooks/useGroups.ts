import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchGroupDetail,
  fetchGroupReport,
  fetchGroupsList,
  fetchGroupsStatus,
  triggerGroupAnalysis,
  type GroupListQuery,
} from "@/lib/api/groups";

export const GROUPS_QUERY_KEYS = {
  status: ["groups", "status"] as const,
  report: ["groups", "report"] as const,
  list: (params: GroupListQuery) => ["groups", "list", params] as const,
  detail: (groupId: string) => ["groups", "detail", groupId] as const,
};

export function useGroupsStatus() {
  return useQuery({
    queryKey: GROUPS_QUERY_KEYS.status,
    queryFn: fetchGroupsStatus,
    retry: 1,
  });
}

export function useGroupReport(enabled = true) {
  return useQuery({
    queryKey: GROUPS_QUERY_KEYS.report,
    queryFn: fetchGroupReport,
    enabled,
    retry: 1,
  });
}

export function useGroupsList(params: GroupListQuery, enabled = true) {
  return useQuery({
    queryKey: GROUPS_QUERY_KEYS.list(params),
    queryFn: () => fetchGroupsList(params),
    enabled,
    retry: 1,
  });
}

export function useGroupDetail(groupId: string | null, enabled = true) {
  return useQuery({
    queryKey: GROUPS_QUERY_KEYS.detail(groupId ?? ""),
    queryFn: () => fetchGroupDetail(groupId!),
    enabled: enabled && Boolean(groupId),
    retry: 0,
  });
}

export function useRunGroupAnalysis() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerGroupAnalysis,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["groups"] });
    },
  });
}
