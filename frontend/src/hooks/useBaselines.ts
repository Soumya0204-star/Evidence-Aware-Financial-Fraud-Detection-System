import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchBaselineEvaluation,
  fetchBaselinePredictions,
  fetchBaselineStatus,
  scoreSingleTransaction,
  triggerBaselineTraining,
  type BaselinePredictionsQuery,
} from "@/lib/api/models";

export const BASELINE_QUERY_KEYS = {
  status: ["models", "baselines", "status"] as const,
  evaluation: ["models", "baselines", "evaluation"] as const,
  predictions: (params: BaselinePredictionsQuery) =>
    ["models", "baselines", "predictions", params] as const,
};

export function useBaselineStatus() {
  return useQuery({
    queryKey: BASELINE_QUERY_KEYS.status,
    queryFn: fetchBaselineStatus,
    retry: 1,
  });
}

export function useBaselineEvaluation(enabled = true) {
  return useQuery({
    queryKey: BASELINE_QUERY_KEYS.evaluation,
    queryFn: fetchBaselineEvaluation,
    enabled,
    retry: 1,
  });
}

export function useBaselinePredictions(
  params: BaselinePredictionsQuery,
  enabled = true
) {
  return useQuery({
    queryKey: BASELINE_QUERY_KEYS.predictions(params),
    queryFn: () => fetchBaselinePredictions(params),
    enabled,
    retry: 1,
  });
}

export function useTrainBaselines() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerBaselineTraining,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models", "baselines"] });
    },
  });
}

export function usePredictSingleTransaction() {
  return useMutation({
    mutationFn: scoreSingleTransaction,
  });
}
