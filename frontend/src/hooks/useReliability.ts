import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchReliabilityReport,
  fetchReliabilityStatus,
  fetchReliabilityTransactions,
  fetchTransactionReliabilityDetail,
  triggerReliabilityAssessment,
  type ReliabilityListQuery,
} from "@/lib/api/reliability";

export const RELIABILITY_QUERY_KEYS = {
  status: ["reliability", "status"] as const,
  report: ["reliability", "report"] as const,
  transactions: (params: ReliabilityListQuery) =>
    ["reliability", "transactions", params] as const,
  detail: (txId: number | null) => ["reliability", "detail", txId] as const,
};

export function useReliabilityStatus() {
  return useQuery({
    queryKey: RELIABILITY_QUERY_KEYS.status,
    queryFn: fetchReliabilityStatus,
    retry: 1,
  });
}

export function useReliabilityReport(enabled = true) {
  return useQuery({
    queryKey: RELIABILITY_QUERY_KEYS.report,
    queryFn: fetchReliabilityReport,
    enabled,
    retry: 1,
  });
}

export function useReliabilityTransactions(
  params: ReliabilityListQuery,
  enabled = true
) {
  return useQuery({
    queryKey: RELIABILITY_QUERY_KEYS.transactions(params),
    queryFn: () => fetchReliabilityTransactions(params),
    enabled,
    retry: 1,
  });
}

export function useTransactionReliabilityDetail(
  txId: number | null,
  enabled = true
) {
  return useQuery({
    queryKey: RELIABILITY_QUERY_KEYS.detail(txId),
    queryFn: () => fetchTransactionReliabilityDetail(txId!),
    enabled: enabled && txId !== null,
    retry: 0,
  });
}

export function useRunReliabilityAssessment() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (modelKey: "gat" | "graphsage") =>
      triggerReliabilityAssessment(modelKey),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["reliability"] });
    },
  });
}
