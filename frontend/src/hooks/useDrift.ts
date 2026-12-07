import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchColdStartNodes,
  fetchDriftReport,
  fetchDriftStatus,
  triggerDriftAnalysis,
  type ColdStartQuery,
} from "@/lib/api/drift";

export const DRIFT_QUERY_KEYS = {
  status: ["drift", "status"] as const,
  report: ["drift", "report"] as const,
  coldStart: (params: ColdStartQuery) => ["drift", "cold-start", params] as const,
};

export function useDriftStatus() {
  return useQuery({
    queryKey: DRIFT_QUERY_KEYS.status,
    queryFn: fetchDriftStatus,
    retry: 1,
  });
}

export function useDriftReport(enabled = true) {
  return useQuery({
    queryKey: DRIFT_QUERY_KEYS.report,
    queryFn: fetchDriftReport,
    enabled,
    retry: 1,
  });
}

export function useColdStartNodes(params: ColdStartQuery, enabled = true) {
  return useQuery({
    queryKey: DRIFT_QUERY_KEYS.coldStart(params),
    queryFn: () => fetchColdStartNodes(params),
    enabled,
    retry: 1,
  });
}

export function useRunDriftAnalysis() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerDriftAnalysis,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["drift"] });
    },
  });
}
