import { useEffect, useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Cpu,
  History,
  Info,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  XCircle,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  useGraphUpdateHistory,
  useGraphUpdateJobStatus,
  useGraphUpdateReport,
  useGraphUpdatesStatus,
  useResetGraphUpdates,
  useStartGraphUpdateBenchmarkJob,
  useSubmitGraphUpdates,
} from "@/hooks/useGraphUpdates";
import type { GraphUpdateSubmitResponse } from "@/types/graphUpdates";

const OUTCOME_BADGE: Record<string, string> = {
  verified: "bg-emerald-50 text-emerald-700 border-emerald-200",
  rejected_duplicate: "bg-amber-50 text-amber-800 border-amber-200",
  rejected_conflict: "bg-rose-50 text-rose-700 border-rose-200",
  rejected_unverified: "bg-purple-50 text-purple-700 border-purple-200",
  rejected_schema: "bg-slate-100 text-slate-700 border-slate-300",
};

export function GraphUpdatesPage() {
  const queryClient = useQueryClient();
  const [sampleCount, setSampleCount] = useState<number>(10);
  const [includeInvalidDemo, setIncludeInvalidDemo] = useState<boolean>(true);
  const [verifyFull, setVerifyFull] = useState<boolean>(true);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [latestUpdate, setLatestUpdate] =
    useState<GraphUpdateSubmitResponse | null>(null);

  // Optional custom manual submission state
  const [customSrc, setCustomSrc] = useState<string>("");
  const [customDst, setCustomDst] = useState<string>("");
  const [customTs, setCustomTs] = useState<string>("45");
  const [customVerState, setCustomVerState] = useState<string>("verified");

  const statusQuery = useGraphUpdatesStatus();
  const status = statusQuery.data;
  const ready = Boolean(status?.updates_ready);

  const reportQuery = useGraphUpdateReport(ready);
  const report = reportQuery.data?.report ?? null;
  const historyQuery = useGraphUpdateHistory(true);

  const jobStatusQuery = useGraphUpdateJobStatus(activeJobId);
  const jobData = jobStatusQuery.data;

  useEffect(() => {
    if (jobData?.status === "completed") {
      queryClient.invalidateQueries({ queryKey: ["graph-updates"] });
    }
  }, [jobData?.status, queryClient]);

  const startJobMutation = useStartGraphUpdateBenchmarkJob();
  const submitMutation = useSubmitGraphUpdates();
  const resetMutation = useResetGraphUpdates();

  const fullGraphBenchmarkRows = useMemo(() => {
    const rows = report?.benchmark_rows ?? [];
    if (!rows.length) return [];
    const maxNodes = Math.max(...rows.map((r) => r.graph_nodes));
    return rows
      .filter((r) => r.graph_nodes === maxNodes)
      .sort((a, b) => a.update_edges_count - b.update_edges_count);
  }, [report]);

  const handleSubmitBatch = () => {
    submitMutation.mutate(
      {
        sample_valid_count: sampleCount,
        include_invalid_demo: includeInvalidDemo,
        verify_full_equivalence: verifyFull,
        model_key: "gat",
      },
      {
        onSuccess: (res) => setLatestUpdate(res),
      }
    );
  };

  const handleCustomSubmit = () => {
    const s = Number(customSrc.trim());
    const d = Number(customDst.trim());
    const t = Number(customTs.trim());
    if (Number.isNaN(s) || Number.isNaN(d) || Number.isNaN(t)) return;
    submitMutation.mutate(
      {
        records: [
          {
            src_tx_id: s,
            dst_tx_id: d,
            timestep: t,
            source: "simulated_manual_analyst_submission",
            verification_state: customVerState,
            reason: "Submitted from Graph Updates UI",
            is_simulated: true,
          },
        ],
        verify_full_equivalence: verifyFull,
        model_key: "gat",
      },
      {
        onSuccess: (res) => setLatestUpdate(res),
      }
    );
  };

  const handleStartJob = () => {
    startJobMutation.mutate("gat", {
      onSuccess: (job) => setActiveJobId(job.job_id),
    });
  };

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Verified Incremental Graph Updating
            </h1>
            <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
              Active Observed Edges:{" "}
              {status?.active_observed_edges?.toLocaleString() ?? "—"}
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Validates schema, duplicates, consistency, and provenance before
            admitting edges and recomputing exact L-hop GNN neighborhoods.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleStartJob}
            disabled={
              startJobMutation.isPending ||
              jobData?.status === "running" ||
              !status?.inputs_ready
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            {jobData?.status === "running" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            Run Scaling Benchmark Job
          </button>

          <button
            type="button"
            onClick={() => resetMutation.mutate()}
            disabled={resetMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              historyQuery.refetch();
            }}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Live Job-Status Polling Banner */}
      {jobData && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-3 text-xs ${
            jobData.status === "completed"
              ? "border-emerald-200 bg-emerald-50 text-emerald-900"
              : jobData.status === "failed"
                ? "border-rose-200 bg-rose-50 text-rose-900"
                : "border-indigo-200 bg-indigo-50 text-indigo-900"
          }`}
        >
          <div className="flex items-center gap-2">
            {jobData.status === "running" && (
              <Loader2 className="h-4 w-4 animate-spin" />
            )}
            {jobData.status === "completed" && (
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            )}
            <span className="font-mono font-semibold">{jobData.job_id}</span>
            <span>· {jobData.message}</span>
          </div>
          <span className="font-semibold uppercase">
            {jobData.status} ({jobData.progress_pct}%)
          </span>
        </div>
      )}

      {/* Architectural Limitation & Exactness Explanation */}
      <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
        <div>
          <span className="font-semibold text-slate-900">
            GNN Incremental Architecture Note:{" "}
          </span>
          {status?.architectural_note ??
            "2-layer GNN updates are localized via 3-hop enclosing subgraphs for exact equivalence to full-graph recomputation."}
        </div>
      </div>

      {/* Controlled Simulated Submission Panel */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">
            Simulated Evidence Batch Submission
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Submits simulated evidence records through the verification gate and
            benchmarks incremental k-hop vs. full recomputation.
          </p>

          <div className="mt-4 flex flex-wrap items-center gap-3 text-xs">
            <select
              value={String(sampleCount)}
              onChange={(e) => setSampleCount(Number(e.target.value))}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-slate-700"
            >
              <option value="1">1 Pending Edge</option>
              <option value="10">10 Pending Edges</option>
              <option value="25">25 Pending Edges</option>
              <option value="50">50 Pending Edges</option>
            </select>

            <label className="flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={includeInvalidDemo}
                onChange={(e) => setIncludeInvalidDemo(e.target.checked)}
              />
              Include invalid/duplicate/unverified test records
            </label>

            <label className="flex items-center gap-1.5 text-slate-700">
              <input
                type="checkbox"
                checked={verifyFull}
                onChange={(e) => setVerifyFull(e.target.checked)}
              />
              Compare vs Full Recomputation
            </label>
          </div>

          <button
            type="button"
            onClick={handleSubmitBatch}
            disabled={submitMutation.isPending || !status?.inputs_ready}
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {submitMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Verify & Apply Simulated Batch
          </button>
        </div>

        {/* Manual Record Submission */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900">
            Manual Record Verification Test
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Submit a single transaction pair (`src_tx_id → dst_tx_id`) to test
            validation & rejection guards directly.
          </p>

          <div className="mt-4 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
            <input
              type="text"
              placeholder="src_tx_id"
              value={customSrc}
              onChange={(e) => setCustomSrc(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-2"
            />
            <input
              type="text"
              placeholder="dst_tx_id"
              value={customDst}
              onChange={(e) => setCustomDst(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-2"
            />
            <input
              type="text"
              placeholder="timestep"
              value={customTs}
              onChange={(e) => setCustomTs(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-2"
            />
            <select
              value={customVerState}
              onChange={(e) => setCustomVerState(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value="verified">verified</option>
              <option value="unverified">unverified (reject)</option>
            </select>
          </div>

          <button
            type="button"
            onClick={handleCustomSubmit}
            disabled={
              submitMutation.isPending ||
              !customSrc.trim() ||
              !customDst.trim() ||
              !status?.inputs_ready
            }
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
          >
            Submit Record
          </button>
        </div>
      </div>

      {/* Latest Verification & Performance Stats */}
      {latestUpdate && (
        <div className="space-y-4 rounded-xl border border-indigo-200 bg-indigo-50/30 p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Zap className="h-4 w-4 text-indigo-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Verification & Recomputation Summary ({latestUpdate.update_id})
              </h2>
            </div>
            <span className="text-xs text-slate-600">
              Edges: {latestUpdate.edges_before.toLocaleString()} →{" "}
              {latestUpdate.edges_after.toLocaleString()}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Accepted / Rejected</div>
              <div className="mt-1 text-base font-bold text-slate-900">
                <span className="text-emerald-700">
                  {latestUpdate.accepted_count}
                </span>{" "}
                /{" "}
                <span className="text-rose-700">
                  {latestUpdate.rejected_count}
                </span>
              </div>
              <div className="text-[11px] text-slate-500">
                of {latestUpdate.total_submitted} submitted
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Incremental Latency</div>
              <div className="mt-1 text-base font-bold text-indigo-700">
                {latestUpdate.recomputation.incremental_latency_ms} ms
              </div>
              <div className="text-[11px] text-slate-500">
                Full: {latestUpdate.recomputation.full_latency_ms} ms (
                {latestUpdate.recomputation.speedup_ratio}x)
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Affected / Recomputed</div>
              <div className="mt-1 text-base font-bold text-slate-900">
                {latestUpdate.recomputation.affected_nodes_count} /{" "}
                {latestUpdate.recomputation.recomputed_nodes_count}
              </div>
              <div className="text-[11px] text-slate-500">
                {(latestUpdate.recomputation.recompute_fraction * 100).toFixed(
                  2
                )}
                % of graph
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Exactness vs Full Graph</div>
              <div className="mt-1 text-base font-bold text-emerald-700">
                {latestUpdate.recomputation.max_abs_diff_vs_full.toExponential(
                  1
                )}
              </div>
              <div className="text-[11px] text-slate-500">
                Max |p_inc - p_full|
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Prediction Impact</div>
              <div className="mt-1 text-base font-bold text-amber-700">
                {latestUpdate.recomputation.decision_flips_count} flips
              </div>
              <div className="text-[11px] text-slate-500">
                Max Δp: {latestUpdate.recomputation.max_abs_prob_change}
              </div>
            </div>
          </div>

          {/* Per-Record Validation Outcomes Table */}
          <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Edge ID</th>
                  <th className="px-3 py-2 font-medium">Timestep</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 font-medium">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {latestUpdate.outcomes.map((o, idx) => (
                  <tr key={`${o.edge_id}-${idx}`}>
                    <td className="px-3 py-2 font-mono font-semibold text-slate-800">
                      {o.edge_id}
                    </td>
                    <td className="px-3 py-2">t{o.timestep}</td>
                    <td className="px-3 py-2">
                      <span
                        className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${OUTCOME_BADGE[o.status] ?? OUTCOME_BADGE.rejected_schema}`}
                      >
                        {o.status}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-slate-600">{o.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Benchmark Charts + Persisted History */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Incremental k-Hop vs. Full Graph Recomputation Benchmarks
          </h2>
          <p className="mb-4 mt-1 text-xs text-slate-500">
            Measured latency (ms) across verified update batch sizes on the full
            Elliptic transaction graph.
          </p>

          {fullGraphBenchmarkRows.length > 0 ? (
            <>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fullGraphBenchmarkRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="update_edges_count"
                      tickFormatter={(v) => `+${v} edges`}
                      fontSize={11}
                    />
                    <YAxis fontSize={11} />
                    <Tooltip formatter={(val: number) => `${val} ms`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar
                      dataKey="incremental_latency_ms"
                      name="Incremental k-Hop (ms)"
                      fill="#4f46e5"
                    />
                    <Bar
                      dataKey="full_latency_ms"
                      name="Full Graph Recomputation (ms)"
                      fill="#94a3b8"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Graph Size</th>
                      <th className="px-3 py-2 font-medium">Edges Added</th>
                      <th className="px-3 py-2 font-medium">Recomputed</th>
                      <th className="px-3 py-2 font-medium">Inc (ms)</th>
                      <th className="px-3 py-2 font-medium">Full (ms)</th>
                      <th className="px-3 py-2 font-medium">Speedup</th>
                      <th className="px-3 py-2 font-medium">Max |Δ|</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report!.benchmark_rows.map((r, i) => (
                      <tr key={i}>
                        <td className="px-3 py-2">
                          {r.graph_nodes.toLocaleString()}
                        </td>
                        <td className="px-3 py-2">+{r.update_edges_count}</td>
                        <td className="px-3 py-2">
                          {r.recomputed_nodes_count.toLocaleString()} (
                          {(r.recompute_fraction * 100).toFixed(2)}%)
                        </td>
                        <td className="px-3 py-2 font-semibold text-indigo-700">
                          {r.incremental_latency_ms}
                        </td>
                        <td className="px-3 py-2">{r.full_latency_ms}</td>
                        <td className="px-3 py-2 font-semibold text-emerald-700">
                          {r.speedup_ratio}x
                        </td>
                        <td className="px-3 py-2 font-mono">
                          {r.max_abs_diff_vs_full.toExponential(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              No scaling benchmark data generated yet. Click{" "}
              <strong>Run Scaling Benchmark Job</strong> above.
            </div>
          )}
        </div>

        {/* Persisted Graph Update History */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">
              Graph Update History
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Verified & rejected update batches persisted in PostgreSQL.
          </p>

          <div className="mt-4 space-y-3 text-xs">
            {(historyQuery.data?.runs ?? []).length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 p-5 text-center text-slate-500">
                No update submissions persisted yet.
              </div>
            ) : (
              historyQuery.data!.runs.slice(0, 6).map((run) => (
                <div
                  key={run.update_id}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 p-3"
                >
                  <div className="flex items-center justify-between font-semibold text-slate-800">
                    <span className="font-mono">{run.update_id}</span>
                    <span className="text-indigo-700">
                      {run.speedup_ratio}x speedup
                    </span>
                  </div>
                  <div className="mt-1 flex gap-3 text-[11px]">
                    <span className="inline-flex items-center gap-1 text-emerald-700">
                      <CheckCircle2 className="h-3 w-3" />
                      Accepted: {run.accepted_count}
                    </span>
                    <span className="inline-flex items-center gap-1 text-rose-700">
                      <XCircle className="h-3 w-3" />
                      Rejected: {run.rejected_count}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-500">
                    Recomputed {run.recomputed_nodes_count.toLocaleString()} nodes
                    in {run.incremental_latency_ms} ms
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
