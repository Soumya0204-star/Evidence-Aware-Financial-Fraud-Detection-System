import { apiClient } from "@/lib/api/client";
import type {
  BaselineEvaluationResponse,
  BaselinePredictionsResponse,
  BaselineStatusResponse,
  SingleTransactionPredictionResponse,
} from "@/types/models";

export async function fetchBaselineStatus(): Promise<BaselineStatusResponse> {
  const response = await apiClient.get<BaselineStatusResponse>(
    "/models/baselines/status"
  );
  return response.data;
}

export async function triggerBaselineTraining(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/models/baselines/train",
    {},
    { timeout: 300000 }
  );
  return response.data;
}

export async function fetchBaselineEvaluation(): Promise<BaselineEvaluationResponse> {
  const response = await apiClient.get<BaselineEvaluationResponse>(
    "/models/baselines/evaluation"
  );
  return response.data;
}

export interface BaselinePredictionsQuery {
  model_key: string;
  true_label?: string;
  predicted_label?: string;
  is_labeled?: boolean;
  tx_id?: number;
  limit?: number;
  offset?: number;
}

export async function fetchBaselinePredictions(
  params: BaselinePredictionsQuery
): Promise<BaselinePredictionsResponse> {
  const response = await apiClient.get<BaselinePredictionsResponse>(
    "/models/baselines/predictions",
    { params }
  );
  return response.data;
}

export async function scoreSingleTransaction(
  txId: number
): Promise<SingleTransactionPredictionResponse> {
  const response = await apiClient.post<SingleTransactionPredictionResponse>(
    "/models/baselines/predict",
    { tx_id: txId }
  );
  return response.data;
}
