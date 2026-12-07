import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  FolderOpen,
  Layers,
  Play,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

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
  useDataDictionary,
  useDatasetAudit,
  useDatasetStatus,
  useRunDatasetIngest,
} from "@/hooks/useDataset";
import { useEnqueueJob } from "@/hooks/useSystemHealth";

const CLASS_COLORS: Record<string, string> = {
  licit: "#2563eb",
  illicit: "#dc2626",
  unknown: "#64748b",
};

function formatBytes(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DatasetManagementPage() {
  const statusQuery = useDatasetStatus();
  const auditQuery = useDatasetAudit();
  const dictQuery = useDataDictionary();
  const ingestMutation = useRunDatasetIngest();
  const enqueueJob = useEnqueueJob();
  const [dictSearch, setDictSearch] = useState("");

  const status = statusQuery.data;
  const audit = auditQuery.data?.audit ?? null;
  const dictionary = dictQuery.data?.dictionary ?? null;

  const filteredColumns = (dictionary?.columns ?? []).filter((col) => {
    if (!dictSearch.trim()) return true;
    const needle = dictSearch.trim().toLowerCase();
    return (
      col.canonical_column.toLowerCase().includes(needle) ||
      col.source_table.toLowerCase().includes(needle) ||
      col.role.toLowerCase().includes(needle)
    );
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-2xl font-semibold tracking-tight">
              Dataset Management &amp; Ingestion Audit
            </h2>
            <DataOriginBadge kind="actual_dataset" />
          </div>
          <p className="text-sm text-muted-foreground">
            Inspect raw Elliptic CSV files, validate schemas and chronological splits, and audit leakage guards before graph construction.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              statusQuery.refetch();
              auditQuery.refetch();
              dictQuery.refetch();
            }}
            disabled={statusQuery.isFetching}
          >
            <RefreshCw
              className={`h-4 w-4 ${statusQuery.isFetching ? "animate-spin" : ""}`}
            />
            <span>Refresh Status</span>
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={() =>
              enqueueJob.mutate({
                job_type: "dataset_ingest",
                triggered_by: "dataset_management_page",
              })
            }
            disabled={!status?.raw_files.all_present || enqueueJob.isPending}
          >
            <Layers className="h-4 w-4" />
            <span>
              {enqueueJob.isPending ? "Queuing..." : "Queue Async Job"}
            </span>
          </Button>
          <Button
            type="button"
            onClick={() => ingestMutation.mutate()}
            disabled={!status?.raw_files.all_present || ingestMutation.isPending}
          >
            <Play className="h-4 w-4" />
            <span>
              {ingestMutation.isPending
                ? "Running Ingestion..."
                : "Run Ingestion & Audit"}
            </span>
          </Button>
        </div>
      </div>

      {enqueueJob.isSuccess && (
        <Card className="border-blue-300 bg-blue-50/70">
          <CardContent className="flex flex-wrap items-center justify-between gap-2 pt-5 text-sm text-blue-900">
            <span>
              Background job{" "}
              <code className="font-mono font-semibold">
                {enqueueJob.data.job_id}
              </code>{" "}
              queued ({enqueueJob.data.status}).
            </span>
            <Link
              to="/system-settings"
              className="text-xs font-semibold underline"
            >
              Monitor in Settings &amp; Jobs →
            </Link>
          </CardContent>
        </Card>
      )}

      {ingestMutation.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="pt-5 text-sm text-destructive">
            {ingestMutation.error instanceof Error
              ? ingestMutation.error.message
              : "Dataset ingestion failed."}
          </CardContent>
        </Card>
      )}

      {ingestMutation.isSuccess && (
        <Card className="border-emerald-300 bg-emerald-50/70">
          <CardContent className="flex items-center gap-2 pt-5 text-sm text-emerald-800">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{ingestMutation.data.message}</span>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <FolderOpen className="h-4 w-4 text-primary" />
            <span>Raw Dataset File Discovery</span>
          </CardTitle>
          <CardDescription>
            Raw directory:{" "}
            <code className="rounded bg-muted px-1.5 py-0.5 text-xs">
              {status?.raw_files.raw_dir ?? "data/raw"}
            </code>
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {statusQuery.isError ? (
            <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
              Unable to fetch dataset status from FastAPI backend.
            </div>
          ) : (
            <div className="grid gap-3 md:grid-cols-3">
              {Object.values(status?.raw_files.files ?? {}).map((file) => (
                <div
                  key={file.role}
                  className="flex flex-col justify-between rounded-md border bg-muted/20 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                      {file.role}
                    </span>
                    <Badge variant={file.exists ? "success" : "destructive"}>
                      {file.exists ? "Found" : "Missing"}
                    </Badge>
                  </div>
                  <div className="mt-2 font-mono text-xs text-foreground">
                    {file.expected_filename}
                  </div>
                  <div className="mt-1 text-xs text-muted-foreground">
                    Size: {formatBytes(file.size_bytes)}
                  </div>
                </div>
              ))}
            </div>
          )}

          {status && !status.raw_files.all_present && (
            <div className="rounded-md border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
              <div className="flex items-center gap-2 font-semibold">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>Waiting for Elliptic CSV Files</span>
              </div>
              <p className="mt-1 text-xs leading-relaxed">
                Place{" "}
                <code className="rounded bg-amber-100 px-1">
                  elliptic_txs_features.csv
                </code>
                ,{" "}
                <code className="rounded bg-amber-100 px-1">
                  elliptic_txs_classes.csv
                </code>
                , and{" "}
                <code className="rounded bg-amber-100 px-1">
                  elliptic_txs_edgelist.csv
                </code>{" "}
                into{" "}
                <code className="rounded bg-amber-100 px-1">
                  {status.raw_files.raw_dir}
                </code>
                , then click <strong>Run Ingestion &amp; Audit</strong>.
              </p>
            </div>
          )}
        </CardContent>
      </Card>

      {audit && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Clean Transactions
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {audit.summary_metrics.clean_transactions.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {audit.summary_metrics.feature_count} observed features
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Labeled vs. Unknown
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {audit.summary_metrics.illicit_count.toLocaleString()} illicit
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {audit.summary_metrics.licit_count.toLocaleString()} licit •{" "}
                  {audit.summary_metrics.unknown_count.toLocaleString()} unknown
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Clean Directed Edges
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {audit.summary_metrics.clean_edges.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Avg out-degree: {audit.summary_metrics.avg_out_degree}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Timestep Span
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {audit.summary_metrics.timestep_min} –{" "}
                  {audit.summary_metrics.timestep_max}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {audit.summary_metrics.unique_timesteps} discrete snapshots
                </p>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Class Distribution (Unknown Kept Separate)
                </CardTitle>
                <CardDescription>
                  Illicit rate among labeled transactions:{" "}
                  {(
                    audit.summary_metrics.illicit_rate_among_labeled * 100
                  ).toFixed(2)}
                  %
                </CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={audit.class_distribution}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="label" />
                    <YAxis />
                    <Tooltip />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {audit.class_distribution.map((entry) => (
                        <Cell
                          key={entry.label}
                          fill={CLASS_COLORS[entry.label] ?? "#475569"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Transactions Over Chronological Timesteps
                </CardTitle>
                <CardDescription>
                  Train ≤ t{audit.leakage_checks.max_train_timestep} | Val t
                  {audit.leakage_checks.min_val_timestep}–t
                  {audit.leakage_checks.max_val_timestep} | Test ≥ t
                  {audit.leakage_checks.min_test_timestep}
                </CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={audit.timestep_distribution}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="timestep" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="licit" stackId="a" fill="#2563eb" />
                    <Bar dataKey="illicit" stackId="a" fill="#dc2626" />
                    <Bar dataKey="unknown" stackId="a" fill="#94a3b8" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <ShieldCheck className="h-4 w-4 text-emerald-600" />
                  <span>Temporal Leakage &amp; Quality Checks</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3 text-sm">
                <div className="flex flex-wrap gap-2">
                  <Badge
                    variant={
                      audit.leakage_checks.chronological_ordering_verified
                        ? "success"
                        : "destructive"
                    }
                  >
                    Chronological Split Order:{" "}
                    {audit.leakage_checks.chronological_ordering_verified
                      ? "Verified"
                      : "Failed"}
                  </Badge>
                  <Badge
                    variant={
                      audit.leakage_checks.disjoint_timesteps_verified
                        ? "success"
                        : "destructive"
                    }
                  >
                    Disjoint Timesteps:{" "}
                    {audit.leakage_checks.disjoint_timesteps_verified
                      ? "Verified"
                      : "Failed"}
                  </Badge>
                  <Badge
                    variant={
                      audit.leakage_checks.train_only_imputation_verified
                        ? "success"
                        : "destructive"
                    }
                  >
                    Train-Only Imputation:{" "}
                    {audit.leakage_checks.train_only_imputation_verified
                      ? "Verified"
                      : "Failed"}
                  </Badge>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded border bg-muted/20 p-2.5">
                    <span className="text-muted-foreground">
                      Duplicate Tx IDs (features):
                    </span>{" "}
                    <strong>
                      {audit.validation.quality_checks.duplicate_tx_ids_in_features}
                    </strong>
                  </div>
                  <div className="rounded border bg-muted/20 p-2.5">
                    <span className="text-muted-foreground">
                      Duplicate Edges:
                    </span>{" "}
                    <strong>
                      {audit.validation.quality_checks.duplicate_edges}
                    </strong>
                  </div>
                  <div className="rounded border bg-muted/20 p-2.5">
                    <span className="text-muted-foreground">
                      Orphan Edges Dropped:
                    </span>{" "}
                    <strong>
                      {audit.validation.quality_checks.orphan_edges_count}
                    </strong>
                  </div>
                  <div className="rounded border bg-muted/20 p-2.5">
                    <span className="text-muted-foreground">
                      Cross-Split Edges:
                    </span>{" "}
                    <strong>
                      {audit.leakage_checks.cross_split_edges.toLocaleString()}
                    </strong>
                  </div>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <XCircle className="h-4 w-4 text-slate-600" />
                  <span>Unavailable Domain Fields (Not Invented)</span>
                </CardTitle>
                <CardDescription>
                  Explicitly absent from raw Elliptic files; provenance and delays are simulated separately.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2.5">
                {audit.unavailable_fields.map((field) => (
                  <div
                    key={field.field_name}
                    className="rounded-md border bg-muted/20 p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <code className="font-semibold text-foreground">
                        {field.field_name}
                      </code>
                      <Badge variant="outline">{field.status}</Badge>
                    </div>
                    <p className="mt-1 text-muted-foreground">
                      {field.explanation}
                    </p>
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <FileSpreadsheet className="h-4 w-4 text-primary" />
                <span>Inspected Raw Table Schemas</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b uppercase text-muted-foreground">
                    <th className="py-2 pr-4">File</th>
                    <th className="py-2 pr-4">Role</th>
                    <th className="py-2 pr-4">Header Detected</th>
                    <th className="py-2 pr-4">Rows</th>
                    <th className="py-2 pr-4">Columns</th>
                    <th className="py-2 pr-4">Missing Cells</th>
                    <th className="py-2">Duplicate Rows</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {Object.values(audit.validation.table_schemas).map((tbl) => (
                    <tr key={tbl.role}>
                      <td className="py-2.5 pr-4 font-mono">{tbl.filename}</td>
                      <td className="py-2.5 pr-4">{tbl.role}</td>
                      <td className="py-2.5 pr-4">
                        <Badge variant="secondary">
                          {tbl.header_detected ? "Yes" : "Headerless"}
                        </Badge>
                      </td>
                      <td className="py-2.5 pr-4">
                        {tbl.row_count.toLocaleString()}
                      </td>
                      <td className="py-2.5 pr-4">{tbl.column_count}</td>
                      <td className="py-2.5 pr-4">
                        {tbl.missing_values_total.toLocaleString()}
                      </td>
                      <td className="py-2.5">
                        {tbl.exact_duplicate_rows.toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {dictionary && (
            <Card>
              <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Database className="h-4 w-4 text-primary" />
                    <span>
                      Authoritative Data Dictionary ({dictionary.columns.length}{" "}
                      columns)
                    </span>
                  </CardTitle>
                </div>
                <input
                  type="text"
                  value={dictSearch}
                  onChange={(e) => setDictSearch(e.target.value)}
                  placeholder="Filter column or role..."
                  aria-label="Filter data dictionary columns"
                  className="h-8 w-full rounded-md border bg-background px-3 text-xs sm:w-64"
                />
              </CardHeader>
              <CardContent className="max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-card">
                    <tr className="border-b uppercase text-muted-foreground">
                      <th className="py-2 pr-3">Canonical</th>
                      <th className="py-2 pr-3">Source</th>
                      <th className="py-2 pr-3">Raw Column</th>
                      <th className="py-2 pr-3">Type</th>
                      <th className="py-2">Role</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {filteredColumns.slice(0, 60).map((col) => (
                      <tr key={`${col.table}-${col.canonical_column}`}>
                        <td className="py-1.5 pr-3 font-mono font-medium">
                          {col.canonical_column}
                        </td>
                        <td className="py-1.5 pr-3">{col.source_table}</td>
                        <td className="py-1.5 pr-3 font-mono">
                          {col.raw_column}
                        </td>
                        <td className="py-1.5 pr-3">{col.dtype}</td>
                        <td className="py-1.5">{col.role}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {filteredColumns.length > 60 && (
                  <p className="mt-2 text-xs text-muted-foreground">
                    Showing first 60 of {filteredColumns.length} matching columns.
                  </p>
                )}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
