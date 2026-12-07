import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  buildJobsWebSocketUrl,
  enqueueBackgroundJob,
  fetchBackgroundJobs,
  fetchDashboardSummary,
  fetchHealth,
  fetchJobCatalog,
  fetchSystemOverview,
  fetchSystemSettings,
  fetchTransactionDossier,
  saveWorkbenchSettings,
} from "@/lib/api/system";
import type { WorkbenchSettingsPayload } from "@/types/system";

export const SYSTEM_QUERY_KEYS = {
  health: ["system", "health"] as const,
  overview: ["system", "overview"] as const,
  dashboard: ["system", "dashboard"] as const,
  settings: ["system", "settings"] as const,
  jobCatalog: ["system", "jobs", "catalog"] as const,
  jobs: ["system", "jobs", "list"] as const,
  txDossier: (txId: number | null) => ["transactions", "dossier", txId] as const,
};

export function useSystemHealth() {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.health,
    queryFn: fetchHealth,
    refetchInterval: 15000,
    retry: 1,
  });
}

export function useSystemOverview() {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.overview,
    queryFn: fetchSystemOverview,
    refetchInterval: 30000,
    retry: 1,
  });
}

export function useDashboardSummary() {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.dashboard,
    queryFn: fetchDashboardSummary,
    refetchInterval: 30000,
    retry: 1,
  });
}

export function useSystemSettings() {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.settings,
    queryFn: fetchSystemSettings,
    retry: 1,
  });
}

export function useUpdateSystemSettings() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: WorkbenchSettingsPayload) =>
      saveWorkbenchSettings(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: SYSTEM_QUERY_KEYS.settings });
      queryClient.invalidateQueries({ queryKey: SYSTEM_QUERY_KEYS.dashboard });
    },
  });
}

export function useTransactionDossier(txId: number | null) {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.txDossier(txId),
    queryFn: () => fetchTransactionDossier(txId as number),
    enabled: txId !== null && txId > 0,
    retry: 1,
  });
}

export function useJobCatalog() {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.jobCatalog,
    queryFn: fetchJobCatalog,
    staleTime: 60000,
  });
}

export function useBackgroundJobs(pollMs = 4000) {
  return useQuery({
    queryKey: SYSTEM_QUERY_KEYS.jobs,
    queryFn: () => fetchBackgroundJobs({ limit: 40 }),
    refetchInterval: (query) => {
      const active = query.state.data?.active_count ?? 0;
      return active > 0 ? Math.min(pollMs, 2500) : pollMs;
    },
    retry: 1,
  });
}

export function useEnqueueJob() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: enqueueBackgroundJob,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: SYSTEM_QUERY_KEYS.jobs });
    },
  });
}

export function useJobsWebSocket(enabled = true) {
  const queryClient = useQueryClient();
  const [wsState, setWsState] = useState<
    "connecting" | "connected" | "disconnected"
  >("disconnected");

  useEffect(() => {
    if (!enabled) {
      setWsState("disconnected");
      return;
    }

    let socket: WebSocket | null = null;
    let active = true;

    try {
      setWsState("connecting");
      socket = new WebSocket(buildJobsWebSocketUrl());

      socket.onopen = () => {
        if (active) setWsState("connected");
      };

      socket.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data);
          if (
            parsed?.event === "job_queued" ||
            parsed?.event === "job_updated" ||
            parsed?.event === "job_completed" ||
            parsed?.event === "job_failed"
          ) {
            queryClient.invalidateQueries({
              queryKey: SYSTEM_QUERY_KEYS.jobs,
            });
            queryClient.invalidateQueries({
              queryKey: SYSTEM_QUERY_KEYS.dashboard,
            });
          }
        } catch {
          // ignore malformed messages
        }
      };

      socket.onerror = () => {
        if (active) setWsState("disconnected");
      };

      socket.onclose = () => {
        if (active) setWsState("disconnected");
      };
    } catch {
      setWsState("disconnected");
    }

    return () => {
      active = false;
      if (socket && socket.readyState <= WebSocket.OPEN) {
        socket.close();
      }
    };
  }, [enabled, queryClient]);

  return wsState;
}
