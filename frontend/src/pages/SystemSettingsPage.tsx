import { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Database,
  Play,
  RefreshCw,
  Save,
  Server,
  ShieldCheck,
  Wifi,
  WifiOff,
} from "lucide-react";

import { DataOriginBadge } from "@/components/shared/DataOriginBadge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  useBackgroundJobs,
  useEnqueueJob,
  useJobCatalog,
  useJobsWebSocket,
  useSystemSettings,
  useUpdateSystemSettings,
} from "@/hooks/useSystemHealth";
import type { WorkbenchSettingsPayload } from "@/types/system";

const JOB_STATUS_BADGE: Record<
  string,
  "success" | "warning" | "destructive" | "secondary"
> = {
  completed: "success",
  running: "warning",
  queued: "secondary",
  failed: "destructive",
};

export function SystemSettingsPage() {
  const settingsQuery = useSystemSettings();
  const updateSettings = useUpdateSystemSettings();
  const catalogQuery = useJobCatalog();
  const enqueueMutation = useEnqueueJob();

  const [formState, setFormState] = useState<WorkbenchSettingsPayload>({
    default_capacity: 100,
    default_acquisition_budget: 15.0,
    polling_interval_ms: 4000,
    reliability_warning_threshold: 0.65,
    auto_refresh_jobs: true,
    updated_by: "analyst_workbench",
    note: "",
  });

  useEffect(() => {
    if (settingsQuery.data?.workbench) {
      setFormState(settingsQuery.data.workbench);
    }
  }, [settingsQuery.data]);

  const wsState = useJobsWebSocket(formState.auto_refresh_jobs);
  const jobsQuery = useBackgroundJobs(formState.polling_interval_ms);

  const handleSaveSettings = (e: React.FormEvent) => {
    e.preventDefault();
    updateSettings.mutate(formState);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-2xl font-semibold tracking-tight">
              System Settings &amp; Background Job Monitoring
            </h2>
            <DataOriginBadge kind="persisted_db" />
          </div>
          <p className="text-sm text-muted-foreground">
            Orchestrate long-running ML/graph tasks asynchronously over WebSocket + REST polling, and persist workbench settings to PostgreSQL.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant={wsState === "connected" ? "success" : "secondary"}>
            {wsState === "connected" ? (
              <Wifi className="mr-1 h-3 w-3" />
            ) : (
              <WifiOff className="mr-1 h-3 w-3" />
            )}
            <span>WS: {wsState}</span>
          </Badge>
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              jobsQuery.refetch();
              settingsQuery.refetch();
            }}
            disabled={jobsQuery.isFetching}
          >
            <RefreshCw
              className={`h-4 w-4 ${jobsQuery.isFetching ? "animate-spin" : ""}`}
            />
            <span>Refresh</span>
          </Button>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Activity className="h-4 w-4 text-primary" />
            <span>Asynchronous Pipeline Launcher</span>
          </CardTitle>
          <CardDescription>
            Submit any Phase 1–11 execution stage to the backend thread-pool worker and monitor status updates in real time.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {enqueueMutation.isError && (
            <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
              {enqueueMutation.error instanceof Error
                ? enqueueMutation.error.message
                : "Failed to enqueue background job."}
            </div>
          )}
          {enqueueMutation.isSuccess && (
            <div className="flex items-center gap-2 rounded-md border border-emerald-300 bg-emerald-50 p-3 text-xs text-emerald-900">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>
                Enqueued <strong>{enqueueMutation.data.title}</strong> (
                <code className="font-mono">{enqueueMutation.data.job_id}</code>
                ).
              </span>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {(catalogQuery.data?.jobs ?? []).map((item) => (
              <div
                key={item.job_type}
                className="flex flex-col justify-between rounded-md border bg-muted/20 p-3 text-xs"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-foreground">
                      {item.title}
                    </span>
                    <Badge variant="outline">{item.phase}</Badge>
                  </div>
                  <p className="mt-1.5 text-muted-foreground">
                    {item.description}
                  </p>
                </div>
                <div className="mt-3 flex items-center justify-between pt-2">
                  <span className="text-[11px] text-muted-foreground">
                    Est: {item.estimated_duration}
                  </span>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={enqueueMutation.isPending}
                    onClick={() =>
                      enqueueMutation.mutate({
                        job_type: item.job_type,
                        triggered_by: formState.updated_by || "workbench",
                      })
                    }
                  >
                    <Play className="h-3 w-3" />
                    <span>Run Async</span>
                  </Button>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="flex flex-row items-center justify-between">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <Server className="h-4 w-4 text-primary" />
              <span>Background Job Queue &amp; Execution Log</span>
            </CardTitle>
            <CardDescription>
              Active jobs: {jobsQuery.data?.active_count ?? 0} • Persisted recent runs: {jobsQuery.data?.total ?? 0}
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b uppercase text-muted-foreground">
                <th className="py-2 pr-3">Job ID</th>
                <th className="py-2 pr-3">Task</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Stage / Message</th>
                <th className="py-2 pr-3">Triggered By</th>
                <th className="py-2">Updated (UTC)</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {(jobsQuery.data?.items ?? []).map((job) => (
                <tr key={job.job_id}>
                  <td className="py-2.5 pr-3 font-mono">{job.job_id}</td>
                  <td className="py-2.5 pr-3 font-medium">{job.title}</td>
                  <td className="py-2.5 pr-3">
                    <Badge
                      variant={JOB_STATUS_BADGE[job.status] ?? "secondary"}
                    >
                      {job.status} ({job.progress_pct}%)
                    </Badge>
                  </td>
                  <td className="py-2.5 pr-3 text-muted-foreground">
                    {job.error_message ? (
                      <span className="text-destructive">
                        {job.error_message}
                      </span>
                    ) : (
                      job.current_stage
                    )}
                  </td>
                  <td className="py-2.5 pr-3">{job.triggered_by}</td>
                  <td className="py-2.5 font-mono text-[11px] text-muted-foreground">
                    {new Date(job.updated_at).toLocaleString()}
                  </td>
                </tr>
              ))}
              {(!jobsQuery.data || jobsQuery.data.items.length === 0) && (
                <tr>
                  <td
                    colSpan={6}
                    className="py-6 text-center text-muted-foreground"
                  >
                    No background jobs recorded yet. Trigger any pipeline task above to observe live WebSocket + polling tracking.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </CardContent>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Database className="h-4 w-4 text-primary" />
              <span>Persisted Workbench Settings</span>
            </CardTitle>
            <CardDescription>
              Stored in PostgreSQL (`system_settings_audit`) with actor and audit trail.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSaveSettings} className="space-y-3 text-xs">
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="font-medium text-muted-foreground">
                    Default Investigation Capacity (K)
                  </span>
                  <input
                    type="number"
                    min={10}
                    max={5000}
                    value={formState.default_capacity}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        default_capacity: Number(e.target.value),
                      }))
                    }
                    className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-muted-foreground">
                    Default Acquisition Budget
                  </span>
                  <input
                    type="number"
                    step="0.5"
                    min={1}
                    max={500}
                    value={formState.default_acquisition_budget}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        default_acquisition_budget: Number(e.target.value),
                      }))
                    }
                    className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-muted-foreground">
                    Polling Interval (ms)
                  </span>
                  <input
                    type="number"
                    min={1000}
                    max={60000}
                    step={500}
                    value={formState.polling_interval_ms}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        polling_interval_ms: Number(e.target.value),
                      }))
                    }
                    className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-muted-foreground">
                    Reliability Warning Threshold
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    value={formState.reliability_warning_threshold}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        reliability_warning_threshold: Number(e.target.value),
                      }))
                    }
                    className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  />
                </label>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="font-medium text-muted-foreground">
                    Updated By (Actor ID)
                  </span>
                  <input
                    type="text"
                    value={formState.updated_by}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        updated_by: e.target.value,
                      }))
                    }
                    className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                  />
                </label>
                <label className="flex items-center gap-2 pt-5">
                  <input
                    type="checkbox"
                    checked={formState.auto_refresh_jobs}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        auto_refresh_jobs: e.target.checked,
                      }))
                    }
                  />
                  <span className="font-medium text-foreground">
                    Enable Live WebSocket Job Updates
                  </span>
                </label>
              </div>

              <label className="block space-y-1">
                <span className="font-medium text-muted-foreground">
                  Audit Note
                </span>
                <input
                  type="text"
                  value={formState.note}
                  onChange={(e) =>
                    setFormState((prev) => ({ ...prev, note: e.target.value }))
                  }
                  placeholder="Reason for parameter update..."
                  className="h-9 w-full rounded-md border bg-background px-3 text-sm"
                />
              </label>

              {updateSettings.isSuccess && (
                <div className="rounded border border-emerald-300 bg-emerald-50 px-3 py-2 text-emerald-900">
                  Settings persisted to database.
                </div>
              )}
              {updateSettings.isError && (
                <div className="rounded border border-destructive/30 bg-destructive/10 px-3 py-2 text-destructive">
                  Failed to persist settings.
                </div>
              )}

              <Button type="submit" disabled={updateSettings.isPending}>
                <Save className="h-4 w-4" />
                <span>
                  {updateSettings.isPending
                    ? "Saving..."
                    : "Save Settings to Database"}
                </span>
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              <span>Environment, Auth Boundary &amp; Change Audit</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-xs">
            <div className="rounded-md border bg-muted/20 p-3">
              <div className="font-semibold text-foreground">
                Access &amp; Auth Mode
              </div>
              <p className="mt-1 text-muted-foreground">
                {settingsQuery.data?.data_boundaries.auth_mode_note ??
                  "Single-tenant research & analyst workbench."}
              </p>
            </div>

            <div className="grid gap-2 sm:grid-cols-2">
              <div className="rounded-md border bg-muted/20 p-2.5">
                <span className="text-muted-foreground">Environment:</span>{" "}
                <strong>{settingsQuery.data?.app_env ?? "—"}</strong>
              </div>
              <div className="rounded-md border bg-muted/20 p-2.5">
                <span className="text-muted-foreground">API Version:</span>{" "}
                <strong>{settingsQuery.data?.app_version ?? "—"}</strong>
              </div>
            </div>

            <div>
              <div className="mb-1.5 font-semibold text-foreground">
                Recent Settings Audit Log (
                {settingsQuery.data?.recent_changes.length ?? 0})
              </div>
              <div className="max-h-44 space-y-1.5 overflow-y-auto">
                {(settingsQuery.data?.recent_changes ?? []).map((entry) => (
                  <div
                    key={entry.id}
                    className="flex items-center justify-between rounded border px-2.5 py-1.5"
                  >
                    <span>
                      <strong>{entry.updated_by}</strong> • cap=
                      {entry.default_capacity}, budget=
                      {entry.default_acquisition_budget}
                      {entry.note ? ` (${entry.note})` : ""}
                    </span>
                    <span className="font-mono text-[11px] text-muted-foreground">
                      {new Date(entry.updated_at).toLocaleTimeString()}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
