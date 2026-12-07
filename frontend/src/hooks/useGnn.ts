import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchGNNEvaluation,
  fetchGNNPredictions,
  fetchGNNStatus,
  fetchNeighborhoodExplanation,
  predictTransactionFull,
  triggerGNNTraining,
  type GNNPredictionsQuery,
} from "@/lib/api/gnn";

export const GNN_QUERY_KEYS = {
  status: ["models", "gnn", "status"] as const,
  evaluation: ["models", "gnn", "evaluation"] as const,
  predictions: (params: GNNPredictionsQuery) =>
    ["models", "gnn", "predictions", params] as const,
  prediction: (txId: number) => ["predictions", "transaction", txId] as const,
  explanation: (txId: number, modelKey: string) =>
    ["predictions", "explanation", txId, modelKey] as const,
};

export function useGNNStatus() {
  return useQuery({
    queryKey: GNN_QUERY_KEYS.status,
    queryFn: fetchGNNStatus,
    retry: 1,
  });
}

export function useGNNEvaluation(enabled = true) {
  return useQuery({
    queryKey: GNN_QUERY_KEYS.evaluation,
    queryFn: fetchGNNEvaluation,
    enabled,
    retry: 1,
  });
}

export function useGNNPredictions(
  params: GNNPredictionsQuery,
  enabled = true
) {
  return useQuery({
    queryKey: GNN_QUERY_KEYS.predictions(params),
    queryFn: () => fetchGNNPredictions(params),
    enabled,
    retry: 1,
  });
}

export function useTransactionPrediction(txId: number | null, enabled = true) {
  return useQuery({
    queryKey: GNN_QUERY_KEYS.prediction(txId ?? 0),
    queryFn: () => predictTransactionFull(txId!),
    enabled: enabled && Boolean(txId && txId > 0),
    retry: 0,
  });
}

export function useNeighborhoodExplanation(
  txId: number | null,
  modelKey: "graphsage" | "gat",
  enabled = true
) {
  return useQuery({
    queryKey: GNN_QUERY_KEYS.explanation(txId ?? 0, modelKey),
    queryFn: () => fetchNeighborhoodExplanation(txId!, modelKey, 2, 50),
    enabled: enabled && Boolean(txId && txId > 0),
    retry: 0,
  });
}

export function useTrainGNNs() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerGNNTraining,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models", "gnn"] });
      queryClient.invalidateQueries({ queryKey: ["predictions"] });
    },
  });
}
