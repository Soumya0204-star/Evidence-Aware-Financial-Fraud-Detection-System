import { apiClient } from "@/lib/api/client";
import type {
  GNNEvaluationResponse,
  GNNPredictionsResponse,
  GNNStatusResponse,
  NeighborhoodExplanationResponse,
  TransactionPredictionResponse,
} from "@/types/gnn";

export async function fetchGNNStatus(): Promise<GNNStatusResponse> {
  const response = await apiClient.get<GNNStatusResponse>("/models/gnn/status");
  return response.data;
}

export async function triggerGNNTraining(): Promise<{
  status: string;
  message: string;
}> {
  const response = await apiClient.post<{ status: string; message: string }>(
    "/models/gnn/train",
    {},
    { timeout: 600000 }
  );
  return response.data;
}

export async function fetchGNNEvaluation(): Promise<GNNEvaluationResponse> {
  const response = await apiClient.get<GNNEvaluationResponse>(
    "/models/gnn/evaluation"
  );
  return response.data;
}

export interface GNNPredictionsQuery {
  model_key: string;
  split?: string;
  true_label?: string;
  predicted_label?: string;
  tx_id?: number;
  limit?: number;
  offset?: number;
}

export async function fetchGNNPredictions(
  params: GNNPredictionsQuery
): Promise<GNNPredictionsResponse> {
  const response = await apiClient.get<GNNPredictionsResponse>(
    "/models/gnn/predictions",
    { params }
  );
  return response.data;
}

export async function predictTransactionFull(
  txId: number
): Promise<TransactionPredictionResponse> {
  const response = await apiClient.post<TransactionPredictionResponse>(
    "/predictions/transaction",
    { tx_id: txId }
  );
  return response.data;
}

export async function fetchNeighborhoodExplanation(
  txId: number,
  modelKey: "graphsage" | "gat" = "gat",
  hops = 2,
  maxNodes = 50
): Promise<NeighborhoodExplanationResponse> {
  const response = await apiClient.get<NeighborhoodExplanationResponse>(
    `/predictions/transaction/${txId}/explanation`,
    {
      params: {
        model_key: modelKey,
        hops,
        max_nodes: maxNodes,
      },
    }
  );
  return response.data;
}
