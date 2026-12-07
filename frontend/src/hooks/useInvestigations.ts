import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  fetchInvestigationCaseDetail,
  fetchInvestigationCases,
  fetchInvestigationHistory,
  fetchInvestigationReport,
  fetchInvestigationsStatus,
  submitInvestigatorFeedback,
  triggerInvestigationPrioritisation,
  type InvestigationCasesQuery,
  type SubmitFeedbackPayload,
} from "@/lib/api/investigations";

export const INVESTIGATION_QUERY_KEYS = {
  status: ["investigations", "status"] as const,
  report: ["investigations", "report"] as const,
  cases: (params: InvestigationCasesQuery) =>
    ["investigations", "cases", params] as const,
  detail: (caseId: string | null) =>
    ["investigations", "detail", caseId] as const,
  history: ["investigations", "history"] as const,
};

export function useInvestigationsStatus() {
  return useQuery({
    queryKey: INVESTIGATION_QUERY_KEYS.status,
    queryFn: fetchInvestigationsStatus,
    retry: 1,
  });
}

export function useInvestigationReport(enabled = true) {
  return useQuery({
    queryKey: INVESTIGATION_QUERY_KEYS.report,
    queryFn: fetchInvestigationReport,
    enabled,
    retry: 1,
  });
}

export function useInvestigationCases(
  params: InvestigationCasesQuery,
  enabled = true
) {
  return useQuery({
    queryKey: INVESTIGATION_QUERY_KEYS.cases(params),
    queryFn: () => fetchInvestigationCases(params),
    enabled,
    retry: 1,
  });
}

export function useInvestigationCaseDetail(
  caseId: string | null,
  enabled = true
) {
  return useQuery({
    queryKey: INVESTIGATION_QUERY_KEYS.detail(caseId),
    queryFn: () => fetchInvestigationCaseDetail(caseId!),
    enabled: enabled && Boolean(caseId),
    retry: 0,
  });
}

export function useInvestigationHistory(enabled = true) {
  return useQuery({
    queryKey: INVESTIGATION_QUERY_KEYS.history,
    queryFn: fetchInvestigationHistory,
    enabled,
    retry: 1,
  });
}

export function useRunPrioritisation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: triggerInvestigationPrioritisation,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["investigations"] });
    },
  });
}

export function useSubmitFeedback() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: SubmitFeedbackPayload) =>
      submitInvestigatorFeedback(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["investigations"] });
    },
  });
}
