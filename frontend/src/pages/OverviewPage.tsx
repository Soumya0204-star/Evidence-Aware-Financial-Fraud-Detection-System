import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Info,
  RefreshCw,
  Server,
} from "lucide-react";
import { Link } from "react-router-dom";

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
  useDashboardSummary,
  useSystemOverview,
} from "@/hooks/useSystemHealth";
import { API_BASE_URL } from "@/lib/api/client";

function formatNumber(val: number | null | undefined, digits = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return digits > 0 ? val.toFixed(digits) : val.toLocaleString();
}

export function OverviewPage() {
  const { data, isLoading, isError, error, isFetching, refetch } =
    useSystemOverview();
  const dashboardQuery = useDashboardSummary();
  const dash = dashboardQuery.data;

  const health = data?.health;
  const db = health?.database;
  const ml = health?.ml_engine;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">
            System Architecture &amp; Evidence-Aware Overview
          </h2>
          <p className="text-sm text-muted-foreground">
            End-to-end live telemetry from FastAPI ({API_BASE_URL}), PostgreSQL, and Elliptic graph analytics artifacts.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Link to="/system-settings">
            <Button type="button" variant="outline">
              <Activity className="h-4 w-4" />
              <span>Jobs &amp; Settings</span>
            </Button>
          </Link>
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              refetch();
              dashboardQuery.refetch();
            }}
            disabled={isFetching || dashboardQuery.isFetching}
          >
            <RefreshCw
              className={`h-4 w-4 ${isFetching || dashboardQuery.isFetching ? "animate-spin" : ""}`}
            />
            <span>Refresh Diagnostics</span>
          </Button>
        </div>
      </div>

      {isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-destructive">
              <AlertTriangle className="h-5 w-5" />
              <span>Backend API Connection Failed</span>
            </CardTitle>
            <CardDescription className="text-destructive/90">
              {error instanceof Error
                ? error.message
                : "Unable to communicate with FastAPI backend."}
            </CardDescription>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Verify the FastAPI server is running on{" "}
            <code className="rounded bg-muted px-1 py-0.5">{API_BASE_URL}</code>{" "}
            and{" "}
            <code className="rounded bg-muted px-1 py-0.5">CORS_ORIGINS</code>{" "}
            includes this frontend origin.
          </CardContent>
        </Card>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              FastAPI Backend
            </CardTitle>
            <Server className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-2xl font-bold">
                {isLoading
                  ? "Checking..."
                  : isError
                    ? "Offline"
                    : health?.status === "healthy"
                      ? "Healthy"
                      : "Degraded"}
              </span>
              {!isLoading && !isError && (
                <Badge
                  variant={health?.status === "healthy" ? "success" : "warning"}
                >
                  v{health?.version}
                </Badge>
              )}
            </div>
            <p className="text-xs text-muted-foreground">
              Environment:{" "}
              <span className="font-medium text-foreground">
                {health?.environment ?? "—"}
              </span>
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              PostgreSQL / SQLAlchemy
            </CardTitle>
            <Database className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-2xl font-bold">
                {isLoading
                  ? "Probing..."
                  : db?.connected
                    ? "Connected"
                    : "Disconnected"}
              </span>
              {!isLoading && db && (
                <Badge variant={db.connected ? "success" : "destructive"}>
                  {db.dialect}
                </Badge>
              )}
            </div>
            <p className="text-xs text-muted-foreground">
              {db?.connected
                ? `Latency: ${db.latency_ms ?? 0} ms${db.server_version ? ` • ${db.server_version}` : ""}`
                : db?.error ??
                  "Database status unavailable while backend is offline."}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              ML Engine Boundary
            </CardTitle>
            <Cpu className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-2xl font-bold">
                {isLoading
                  ? "Checking..."
                  : ml?.available
                    ? "Integrated"
                    : "Unavailable"}
              </span>
              {ml && (
                <Badge variant="outline">
                  {ml.submodules.length} Submodules
                </Badge>
              )}
            </div>
            <p className="text-xs text-muted-foreground">
              {ml?.available
                ? `Phase tag: ${ml.phase ?? "ready"} (isolated in ml_engine/)`
                : "Waiting for backend metadata."}
            </p>
          </CardContent>
        </Card>
      </div>

      {dash && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Elliptic Graph Scale
                </CardTitle>
                <DataOriginBadge kind="actual_dataset" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {formatNumber(dash.dataset_summary.clean_transactions)}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {formatNumber(dash.dataset_summary.clean_edges)} directed edges
                  (t{dash.dataset_summary.timestep_min ?? 1}–t
                  {dash.dataset_summary.timestep_max ?? 49})
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  GNN &amp; Baseline Benchmark
                </CardTitle>
                <DataOriginBadge kind="model_prediction" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  PR-AUC {formatNumber(dash.model_summary.best_gnn_pr_auc, 3)}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Best GNN: {dash.model_summary.best_gnn_name ?? "—"} • Best
                  Tabular: {dash.model_summary.best_baseline_name ?? "—"} (
                  {formatNumber(dash.model_summary.best_baseline_pr_auc, 3)})
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Evidence Reliability
                </CardTitle>
                <DataOriginBadge kind="simulated" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {formatNumber(dash.reliability_summary.mean_reliability, 3)}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  HR-LR uncertain cases:{" "}
                  {formatNumber(
                    dash.reliability_summary.high_risk_low_reliability_count
                  )}{" "}
                  • ECE {formatNumber(dash.reliability_summary.ece, 3)}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Acquisition &amp; Queue
                </CardTitle>
                <DataOriginBadge kind="persisted_db" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {formatNumber(dash.investigation_summary.total_cases)} cases
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  HR-LR resolved:{" "}
                  {formatNumber(
                    dash.acquisition_summary.selective_hr_lr_reduction
                  )}{" "}
                  • Cold-start nodes:{" "}
                  {formatNumber(dash.drift_summary.cold_start_nodes)}
                </p>
              </CardContent>
            </Card>
          </div>

          <Card className="border-slate-200 bg-slate-50/70">
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2 text-sm">
                <Info className="h-4 w-4 text-blue-600" />
                <span>Actual Elliptic Data vs. Controlled Simulations</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 text-xs md:grid-cols-2">
              <div className="space-y-1.5 rounded-md border bg-card p-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-foreground">
                    Actual Dataset Measurements
                  </span>
                  <DataOriginBadge kind="actual_dataset" />
                </div>
                <ul className="list-disc space-y-1 pl-4 text-muted-foreground">
                  {dash.data_boundaries.actual_dataset_components.map(
                    (line) => (
                      <li key={line}>{line}</li>
                    )
                  )}
                </ul>
              </div>
              <div className="space-y-1.5 rounded-md border bg-card p-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-foreground">
                    Controlled Research Simulations
                  </span>
                  <DataOriginBadge kind="simulated" />
                </div>
                <ul className="list-disc space-y-1 pl-4 text-muted-foreground">
                  {dash.data_boundaries.simulated_components.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-base">
                PostgreSQL Persisted Audit Telemetry
              </CardTitle>
              <CardDescription>
                Live row counts stored across ingestion, acquisition, graph updates, investigator feedback, background jobs, and settings history.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-3 text-xs sm:grid-cols-4">
              <div className="rounded-md border bg-muted/20 p-3">
                <div className="text-muted-foreground">Ingestion Runs</div>
                <div className="mt-1 text-lg font-semibold">
                  {dash.persistence_counts.dataset_ingestion_runs}
                </div>
              </div>
              <div className="rounded-md border bg-muted/20 p-3">
                <div className="text-muted-foreground">
                  Acquisition Runs / Events
                </div>
                <div className="mt-1 text-lg font-semibold">
                  {dash.persistence_counts.acquisition_runs} /{" "}
                  {dash.persistence_counts.acquisition_events}
                </div>
              </div>
              <div className="rounded-md border bg-muted/20 p-3">
                <div className="text-muted-foreground">
                  Graph Updates / Feedback
                </div>
                <div className="mt-1 text-lg font-semibold">
                  {dash.persistence_counts.graph_update_runs} /{" "}
                  {dash.persistence_counts.investigation_feedback}
                </div>
              </div>
              <div className="rounded-md border bg-muted/20 p-3">
                <div className="text-muted-foreground">
                  Background Jobs / Settings
                </div>
                <div className="mt-1 text-lg font-semibold">
                  {dash.persistence_counts.background_jobs} /{" "}
                  {dash.persistence_counts.settings_audit_entries}
                </div>
              </div>
            </CardContent>
          </Card>
        </>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Module Registry (14 Integrated Pages)</CardTitle>
          <CardDescription>
            Modules registered by FastAPI ({data?.modules.length ?? 14} active views across Phases 0–12).
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b text-xs uppercase tracking-wider text-muted-foreground">
                  <th className="py-2.5 pr-4 font-medium">Module</th>
                  <th className="py-2.5 pr-4 font-medium">Phase</th>
                  <th className="py-2.5 pr-4 font-medium">Status</th>
                  <th className="py-2.5 pr-4 font-medium">Scope</th>
                  <th className="py-2.5 text-right font-medium">Route</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {(data?.modules ?? []).map((mod) => (
                  <tr key={mod.key} className="hover:bg-muted/40">
                    <td className="py-3 pr-4 font-medium">{mod.name}</td>
                    <td className="py-3 pr-4 text-xs text-muted-foreground">
                      {mod.target_phase}
                    </td>
                    <td className="py-3 pr-4">
                      <Badge
                        variant={
                          mod.status === "active"
                            ? "success"
                            : mod.status === "scaffolded"
                              ? "warning"
                              : "secondary"
                        }
                      >
                        {mod.status}
                      </Badge>
                    </td>
                    <td className="py-3 pr-4 text-xs text-muted-foreground">
                      {mod.description}
                    </td>
                    <td className="py-3 text-right">
                      <Link
                        to={mod.route}
                        className="text-xs font-medium text-primary hover:underline"
                      >
                        Open
                      </Link>
                    </td>
                  </tr>
                ))}
                {!data && !isLoading && (
                  <tr>
                    <td
                      colSpan={5}
                      className="py-6 text-center text-sm text-muted-foreground"
                    >
                      Connect to the FastAPI backend to load the live module registry.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {data && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              <span>Runtime Configuration Summary</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3 text-xs sm:grid-cols-2">
            <div className="rounded-md border bg-muted/30 p-3">
              <div className="font-medium text-muted-foreground">
                Database Target (Masked)
              </div>
              <div className="mt-1 break-all font-mono text-foreground">
                {data.database_target}
              </div>
            </div>
            <div className="rounded-md border bg-muted/30 p-3">
              <div className="font-medium text-muted-foreground">
                Allowed CORS Origins
              </div>
              <div className="mt-1 break-all font-mono text-foreground">
                {data.cors_origins.join(", ")}
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
