import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  executeSimulatedRetrieval,
  fetchAcquisitionCandidates,
  fetchAcquisitionHistory,
  fetchAcquisitionReport,
  fetchAcquisitionStatus,
  resetAcquisitionWorkspace,
  triggerAcquisitionBenchmark,
  type CandidateQuery,
  type ExecuteAcquisitionPayload,
} from "@/lib/api/acquisition";

export const ACQUISITION_QUERY_KEYS = {
  status: ["acquisition", "status"] as const,
  report: ["acquisition", "report"] as const,
  candidates: (params: CandidateQuery) =>
    ["acquisition", "candidates", params] as const,
  history: ["acquisition", "history"] as const,
};

export function useAcquisitionStatus() {
  return useQuery({
    queryKey: ACQUISITION_QUERY_KEYS.status,
    queryFn: fetchAcquisitionStatus,
    retry: 1,
  });
}

export function useAcquisitionReport(enabled = true) {
  return useQuery({
    queryKey: ACQUISITION_QUERY_KEYS.report,
    queryFn: fetchAcquisitionReport,
    enabled,
    retry: 1,
  });
}

export function useAcquisitionCandidates(
  params: CandidateQuery,
  enabled = true
) {
  return useQuery({
    queryKey: ACQUISITION_QUERY_KEYS.candidates(params),
    queryFn: () => fetchAcquisitionCandidates(params),
    enabled,
    retry: 1,
  });
}

export function useAcquisitionHistory(enabled = true) {
  return useQuery({
    queryKey: ACQUISITION_QUERY_KEYS.history,
    queryFn: fetchAcquisitionHistory,
    enabled,
    retry: 1,
  });
}

export function useRunAcquisitionBenchmark() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (modelKey: "gat" | "graphsage") =>
      triggerAcquisitionBenchmark(modelKey),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["acquisition"] });
    },
  });
}

export function useExecuteSimulatedRetrieval() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: ExecuteAcquisitionPayload) =>
      executeSimulatedRetrieval(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["acquisition"] });
    },
  });
}

export function useResetAcquisitionWorkspace() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: resetAcquisitionWorkspace,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["acquisition"] });
    },
  });
}
