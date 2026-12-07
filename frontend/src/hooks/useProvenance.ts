import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchProvenanceEdgeDetail,
  fetchProvenanceEdges,
  fetchProvenanceReport,
  fetchProvenanceStatus,
  triggerProvenanceSimulation,
  type ProvenanceEdgeQuery,
  type SimulateProvenancePayload,
} from "@/lib/api/provenance";

export const PROVENANCE_QUERY_KEYS = {
  status: ["provenance", "status"] as const,
  report: ["provenance", "report"] as const,
  edges: (params: ProvenanceEdgeQuery) => ["provenance", "edges", params] as const,
  edgeDetail: (edgeId: string) => ["provenance", "edgeDetail", edgeId] as const,
};

export function useProvenanceStatus() {
  return useQuery({
    queryKey: PROVENANCE_QUERY_KEYS.status,
    queryFn: fetchProvenanceStatus,
    retry: 1,
  });
}

export function useProvenanceReport(enabled = true) {
  return useQuery({
    queryKey: PROVENANCE_QUERY_KEYS.report,
    queryFn: fetchProvenanceReport,
    enabled,
    retry: 1,
  });
}

export function useProvenanceEdges(params: ProvenanceEdgeQuery, enabled = true) {
  return useQuery({
    queryKey: PROVENANCE_QUERY_KEYS.edges(params),
    queryFn: () => fetchProvenanceEdges(params),
    enabled,
    retry: 1,
  });
}

export function useProvenanceEdgeDetail(edgeId: string | null, enabled = true) {
  return useQuery({
    queryKey: PROVENANCE_QUERY_KEYS.edgeDetail(edgeId ?? ""),
    queryFn: () => fetchProvenanceEdgeDetail(edgeId!),
    enabled: enabled && Boolean(edgeId),
    retry: 0,
  });
}

export function useRunProvenanceSimulation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: SimulateProvenancePayload) =>
      triggerProvenanceSimulation(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["provenance"] });
    },
  });
}
