import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchDataDictionary,
  fetchDatasetAudit,
  fetchDatasetStatus,
  fetchTransactions,
  triggerDatasetIngestion,
  type TransactionQueryParams,
} from "@/lib/api/datasets";

export const DATASET_QUERY_KEYS = {
  status: ["datasets", "status"] as const,
  audit: ["datasets", "audit"] as const,
  dictionary: ["datasets", "dictionary"] as const,
  transactions: (params: TransactionQueryParams) =>
    ["transactions", params] as const,
};

export function useDatasetStatus() {
  return useQuery({
    queryKey: DATASET_QUERY_KEYS.status,
    queryFn: fetchDatasetStatus,
    retry: 1,
  });
}

export function useDatasetAudit(enabled = true) {
  return useQuery({
    queryKey: DATASET_QUERY_KEYS.audit,
    queryFn: fetchDatasetAudit,
    enabled,
    retry: 1,
  });
}

export function useDataDictionary(enabled = true) {
  return useQuery({
    queryKey: DATASET_QUERY_KEYS.dictionary,
    queryFn: fetchDataDictionary,
    enabled,
    retry: 1,
  });
}

export function useTransactions(params: TransactionQueryParams, enabled = true) {
  return useQuery({
    queryKey: DATASET_QUERY_KEYS.transactions(params),
    queryFn: () => fetchTransactions(params),
    enabled,
    retry: 1,
  });
}

export function useRunDatasetIngest() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerDatasetIngestion,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      queryClient.invalidateQueries({ queryKey: ["transactions"] });
    },
  });
}
