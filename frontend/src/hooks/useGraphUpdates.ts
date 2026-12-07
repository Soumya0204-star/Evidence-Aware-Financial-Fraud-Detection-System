import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchGraphUpdateHistory,
  fetchGraphUpdateJobStatus,
  fetchGraphUpdateReport,
  fetchGraphUpdatesStatus,
  resetGraphUpdateWorkspace,
  startGraphUpdateBenchmarkJob,
  submitGraphUpdates,
  type SubmitGraphUpdatesPayload,
} from "@/lib/api/graphUpdates";

export const GRAPH_UPDATES_QUERY_KEYS = {
  status: ["graph-updates", "status"] as const,
  report: ["graph-updates", "report"] as const,
  history: ["graph-updates", "history"] as const,
  job: (jobId: string | null) => ["graph-updates", "job", jobId] as const,
};

export function useGraphUpdatesStatus() {
  return useQuery({
    queryKey: GRAPH_UPDATES_QUERY_KEYS.status,
    queryFn: fetchGraphUpdatesStatus,
    retry: 1,
  });
}

export function useGraphUpdateReport(enabled = true) {
  return useQuery({
    queryKey: GRAPH_UPDATES_QUERY_KEYS.report,
    queryFn: fetchGraphUpdateReport,
    enabled,
    retry: 1,
  });
}

export function useGraphUpdateHistory(enabled = true) {
  return useQuery({
    queryKey: GRAPH_UPDATES_QUERY_KEYS.history,
    queryFn: fetchGraphUpdateHistory,
    enabled,
    retry: 1,
  });
}

export function useGraphUpdateJobStatus(jobId: string | null) {
  return useQuery({
    queryKey: GRAPH_UPDATES_QUERY_KEYS.job(jobId),
    queryFn: () => fetchGraphUpdateJobStatus(jobId!),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      if (st === "completed" || st === "failed") return false;
      return 1500;
    },
  });
}

export function useStartGraphUpdateBenchmarkJob() {
  return useMutation({
    mutationFn: (modelKey: "gat" | "graphsage") =>
      startGraphUpdateBenchmarkJob(modelKey),
  });
}

export function useSubmitGraphUpdates() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: SubmitGraphUpdatesPayload) =>
      submitGraphUpdates(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["graph-updates"] });
    },
  });
}

export function useResetGraphUpdates() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: resetGraphUpdateWorkspace,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["graph-updates"] });
    },
  });
}
