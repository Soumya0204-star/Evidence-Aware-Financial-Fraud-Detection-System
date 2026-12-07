import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Coins,
  History,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  useAcquisitionCandidates,
  useAcquisitionHistory,
  useAcquisitionReport,
  useAcquisitionStatus,
  useExecuteSimulatedRetrieval,
  useResetAcquisitionWorkspace,
  useRunAcquisitionBenchmark,
} from "@/hooks/useAcquisition";
import type { CandidateQuery } from "@/lib/api/acquisition";
import type {
  AcquisitionExecuteResponse,
  AcquisitionFormulation,
  AcquisitionStrategy,
} from "@/types/acquisition";

export function EvidenceAcquisitionPage() {
  const [strategy, setStrategy] = useState<AcquisitionStrategy>(
    "selective_reliability_aware"
  );
  const [formulation, setFormulation] =
    useState<AcquisitionFormulation>("submodular_ratio");
  const [budget, setBudget] = useState<number>(100);
  const [stateFilter, setStateFilter] = useState<string>("all");
  const [splitFilter, setSplitFilter] = useState<string>("all");
  const [offset, setOffset] = useState<number>(0);
  const [latestExecution, setLatestExecution] =
    useState<AcquisitionExecuteResponse | null>(null);
  const limit = 15;

  const statusQuery = useAcquisitionStatus();
  const status = statusQuery.data;
  const ready = Boolean(status?.acquisition_ready);

  const reportQuery = useAcquisitionReport(ready);
  const report = reportQuery.data?.report ?? null;

  const candParams: CandidateQuery = useMemo(
    () => ({
      state:
        stateFilter === "all"
          ? undefined
          : (stateFilter as "missing" | "delayed" | "unverified"),
      split:
        splitFilter === "all"
          ? undefined
          : (splitFilter as "train" | "val" | "test"),
      limit,
      offset,
    }),
    [stateFilter, splitFilter, limit, offset]
  );

  const candsQuery = useAcquisitionCandidates(candParams, ready);
  const historyQuery = useAcquisitionHistory(true);

  const benchmarkMutation = useRunAcquisitionBenchmark();
  const executeMutation = useExecuteSimulatedRetrieval();
  const resetMutation = useResetAcquisitionWorkspace();

  // Pivot strategy comparison rows by budget for Recharts
  const budgetChartData = useMemo(() => {
    const rows = report?.strategy_comparison ?? [];
    const byBudget = new Map<number, Record<string, number>>();
    for (const r of rows) {
      const entry = byBudget.get(r.budget) ?? { budget: r.budget };
      entry[r.strategy] = r.cumulative_reliability_gain;
      entry[`hr_${r.strategy}`] = r.hr_lr_reduction;
      byBudget.set(r.budget, entry);
    }
    return Array.from(byBudget.values()).sort((a, b) => a.budget - b.budget);
  }, [report]);

  const handleExecute = () => {
    executeMutation.mutate(
      {
        strategy,
        budget,
        formulation,
        model_key: "gat",
      },
      {
        onSuccess: (res) => {
          setLatestExecution(res);
          setOffset(0);
        },
      }
    );
  };

  return (
    <div className="space-y-6">
      {/* Header & Execution Controls */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm xl:flex-row xl:items-center xl:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Provenance-Aware Selective Evidence Acquisition
            </h1>
            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase text-indigo-800">
              Proposed Core Engine
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Selects candidate missing/delayed/unverified edges maximizing
            expected reliability gain per unit retrieval cost under budget.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={strategy}
            onChange={(e) => setStrategy(e.target.value as AcquisitionStrategy)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700"
          >
            <option value="selective_reliability_aware">
              Selective Reliability-Aware
            </option>
            <option value="highest_risk_region">Highest-Risk Region</option>
            <option value="fixed_priority">Fixed Priority</option>
            <option value="random">Random Baseline</option>
          </select>

          {strategy === "selective_reliability_aware" && (
            <select
              value={formulation}
              onChange={(e) =>
                setFormulation(e.target.value as AcquisitionFormulation)
              }
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700"
            >
              <option value="submodular_ratio">Submodular Ratio</option>
              <option value="cost_normalized_ratio">Raw Ratio (E[ΔQ]/C)</option>
              <option value="lagrangian_penalized">Lagrangian (E[ΔQ]-λC)</option>
              <option value="reliability_only_ratio">Reliability-Only</option>
            </select>
          )}

          <select
            value={String(budget)}
            onChange={(e) => setBudget(Number(e.target.value))}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700"
          >
            <option value="50">Budget: 50</option>
            <option value="100">Budget: 100</option>
            <option value="150">Budget: 150</option>
            <option value="250">Budget: 250</option>
          </select>

          <button
            type="button"
            onClick={handleExecute}
            disabled={executeMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {executeMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Execute Simulated Retrieval
          </button>

          <button
            type="button"
            onClick={() => benchmarkMutation.mutate("gat")}
            disabled={benchmarkMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            {benchmarkMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Coins className="h-3.5 w-3.5" />
            )}
            Run Benchmark
          </button>

          <button
            type="button"
            onClick={() => resetMutation.mutate()}
            disabled={resetMutation.isPending || !ready}
            title="Reset working graph back to baseline"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50 disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              candsQuery.refetch();
              historyQuery.refetch();
            }}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Simulation Disclosure */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
        <div>
          <span className="font-semibold">Simulated Retrieval Notice: </span>
          Candidate scoring runs strictly without hidden reference edges or test
          labels. Selecting <strong>Execute Simulated Retrieval</strong> queries
          the isolated experimental reference oracle, runs verification checks,
          updates the observed graph & reliability scores, and persists history
          to PostgreSQL—no real external bank records are accessed.
        </div>
      </div>

      {!ready && !statusQuery.isLoading && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
          <AlertTriangle className="h-5 w-5 text-amber-500" />
          <span>
            Phase 8 acquisition benchmarks have not been run yet. Click{" "}
            <strong>Run Benchmark</strong> above or run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              scripts/run_phase8_acquisition.py
            </code>
            .
          </span>
        </div>
      )}

      {/* Latest Interactive Execution Summary & Verification Progress */}
      {latestExecution && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-5 w-5 text-emerald-600" />
              <h2 className="text-sm font-semibold text-emerald-950">
                Simulated Retrieval Run Completed ({latestExecution.run_id})
              </h2>
            </div>
            <span className="text-xs font-medium text-emerald-800">
              Strategy: {latestExecution.strategy} · Cost:{" "}
              {latestExecution.total_cost} / {latestExecution.budget}
            </span>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Requests / Verified</div>
              <div className="mt-1 text-base font-bold text-slate-900">
                {latestExecution.verified_count} /{" "}
                {latestExecution.requests_executed}
              </div>
              <div className="text-[11px] text-rose-600">
                Rejected: {latestExecution.rejected_count}
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Cumulative Rel Gain</div>
              <div className="mt-1 text-base font-bold text-indigo-700">
                +{latestExecution.cumulative_reliability_gain.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-500">
                {latestExecution.quality_gain_per_cost.toFixed(3)} per cost
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Touched Nodes ΔR</div>
              <div className="mt-1 text-base font-bold text-emerald-700">
                +{(latestExecution.touched_reliability_gain * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500">
                Across {latestExecution.touched_nodes_count} endpoints
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Uncertain Alerts Resolved</div>
              <div className="mt-1 text-base font-bold text-amber-700">
                {latestExecution.hr_lr_reduction}
              </div>
              <div className="text-[11px] text-slate-500">
                High-Risk / Low-Rel delta
              </div>
            </div>

            <div className="rounded-lg bg-white p-3 shadow-sm">
              <div className="text-slate-500">Observed Coverage Gain</div>
              <div className="mt-1 text-base font-bold text-slate-900">
                +{(latestExecution.coverage_gain * 100).toFixed(3)}%
              </div>
              <div className="text-[11px] text-slate-500">
                Mean R:{" "}
                {latestExecution.before_metrics.mean_reliability?.toFixed(4)} →{" "}
                {latestExecution.after_metrics.mean_reliability?.toFixed(4)}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Strategy Comparison & Ablation Charts */}
      {ready && report && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">
              Strategy Comparison Across Acquisition Budgets
            </h2>
            <p className="mb-4 text-xs text-slate-500">
              Cumulative graph reliability gain achieved under strict cost
              budgets (50 – 500).
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={budgetChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="budget" fontSize={11} />
                  <YAxis fontSize={11} />
                  <Tooltip
                    formatter={(val: number) => val.toFixed(2)}
                    labelFormatter={(b) => `Budget: ${b}`}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line
                    type="monotone"
                    dataKey="selective_reliability_aware"
                    name="Selective (Proposed)"
                    stroke="#4f46e5"
                    strokeWidth={2.5}
                  />
                  <Line
                    type="monotone"
                    dataKey="highest_risk_region"
                    name="Highest-Risk Region"
                    stroke="#dc2626"
                    strokeWidth={2}
                  />
                  <Line
                    type="monotone"
                    dataKey="fixed_priority"
                    name="Fixed Priority"
                    stroke="#d97706"
                    strokeWidth={2}
                  />
                  <Line
                    type="monotone"
                    dataKey="random"
                    name="Random"
                    stroke="#64748b"
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">
              Objective Formulation & Utility Ablation (Budget ={" "}
              {report.default_budget})
            </h2>
            <p className="mb-4 text-xs text-slate-500">
              Reliability gain per unit retrieval cost across alternative
              mathematical objectives.
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={report.ablation_results}
                  layout="vertical"
                  margin={{ left: 30 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" fontSize={11} />
                  <YAxis
                    type="category"
                    dataKey="variant_name"
                    width={155}
                    fontSize={10}
                  />
                  <Tooltip formatter={(val: number) => val.toFixed(4)} />
                  <Bar
                    dataKey="quality_gain_per_cost"
                    name="Gain / Cost"
                    fill="#4f46e5"
                    radius={[0, 4, 4, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Candidate Acquisition Requests Table + Persisted History */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Ranked Candidate Evidence Requests
              </h2>
              <p className="text-xs text-slate-500">
                Top missing/delayed/unverified edges ranked by label-free
                expected benefit per unit cost E[ΔQ(a)] / C(a).
              </p>
            </div>

            <div className="flex gap-2">
              <select
                value={stateFilter}
                onChange={(e) => {
                  setStateFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="all">All Non-Observed</option>
                <option value="delayed">Delayed (cost 0.95)</option>
                <option value="unverified">Unverified (cost 1.20)</option>
                <option value="missing">Missing (cost 2.50)</option>
              </select>

              <select
                value={splitFilter}
                onChange={(e) => {
                  setSplitFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="all">All Splits</option>
                <option value="test">Test Split</option>
                <option value="val">Val Split</option>
                <option value="train">Train Split</option>
              </select>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Edge ID</th>
                  <th className="px-3 py-2 font-medium">State</th>
                  <th className="px-3 py-2 font-medium">E[ΔQ(a)]</th>
                  <th className="px-3 py-2 font-medium">Cost C(a)</th>
                  <th className="px-3 py-2 font-medium">Score / Cost</th>
                  <th className="px-3 py-2 font-medium">Selection Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {candsQuery.isLoading ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-3 py-8 text-center text-slate-500"
                    >
                      Loading candidates...
                    </td>
                  </tr>
                ) : (candsQuery.data?.items ?? []).length === 0 ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-3 py-8 text-center text-slate-500"
                    >
                      No acquisition candidates available.
                    </td>
                  </tr>
                ) : (
                  candsQuery.data!.items.map((c) => (
                    <tr key={c.edge_id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-mono font-semibold text-slate-800">
                        {c.edge_id}
                      </td>
                      <td className="px-3 py-2 capitalize">
                        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                          {c.provenance_state}
                        </span>
                      </td>
                      <td className="px-3 py-2 font-medium text-indigo-700">
                        {c.expected_delta_q.toFixed(4)}
                      </td>
                      <td className="px-3 py-2">{c.retrieval_cost.toFixed(2)}</td>
                      <td className="px-3 py-2 font-semibold text-emerald-700">
                        {c.utility_per_cost.toFixed(4)}
                      </td>
                      <td className="px-3 py-2 text-slate-600">
                        {c.selection_reason}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {candsQuery.data && (
            <div className="mt-4 flex items-center justify-between text-xs text-slate-500">
              <span>
                Showing{" "}
                {Math.min(
                  candsQuery.data.total_matching,
                  offset + 1
                ).toLocaleString()}
                –
                {Math.min(
                  candsQuery.data.total_matching,
                  offset + limit
                ).toLocaleString()}{" "}
                of {candsQuery.data.total_matching.toLocaleString()}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - limit))}
                  className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={offset + limit >= candsQuery.data.total_matching}
                  onClick={() => setOffset(offset + limit)}
                  className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Persisted Acquisition History Panel (PostgreSQL) */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">
              Persisted Acquisition History
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Execution runs & verification outcomes stored in PostgreSQL.
          </p>

          <div className="mt-4 space-y-3 text-xs">
            {(historyQuery.data?.runs ?? []).length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 p-5 text-center text-slate-500">
                No retrieval runs persisted yet. Click{" "}
                <strong>Execute Simulated Retrieval</strong> to run a budgeted
                acquisition cycle.
              </div>
            ) : (
              historyQuery.data!.runs.slice(0, 6).map((run) => (
                <div
                  key={run.run_id}
                  className="rounded-lg border border-slate-200 bg-slate-50/70 p-3"
                >
                  <div className="flex items-center justify-between font-semibold text-slate-800">
                    <span className="font-mono">{run.run_id}</span>
                    <span className="text-indigo-700">
                      +{run.cumulative_reliability_gain.toFixed(2)} gain
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-600">
                    {run.strategy} · Budget {run.budget} (Spent{" "}
                    {run.total_cost.toFixed(1)})
                  </div>
                  <div className="mt-1 flex items-center gap-3 text-[11px]">
                    <span className="text-emerald-700">
                      Verified: {run.verified_count}
                    </span>
                    <span className="text-rose-700">
                      Rejected: {run.rejected_count}
                    </span>
                    <span className="text-amber-700">
                      HR/LR Resolved: {run.hr_lr_reduction}
                    </span>
                  </div>
                </div>
              ))
            )}

            {(historyQuery.data?.recent_events ?? []).length > 0 && (
              <div className="pt-2">
                <div className="mb-2 font-semibold text-slate-800">
                  Recent Verification Outcomes
                </div>
                <div className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                  {historyQuery.data!.recent_events
                    .slice(0, 12)
                    .map((ev, idx) => (
                      <div
                        key={`${ev.edge_id}-${idx}`}
                        className="flex items-center justify-between rounded border border-slate-100 bg-white px-2.5 py-1.5"
                      >
                        <div className="flex items-center gap-1.5">
                          {ev.verified ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                          ) : (
                            <XCircle className="h-3.5 w-3.5 text-rose-600" />
                          )}
                          <span className="font-mono text-[11px] text-slate-800">
                            {ev.edge_id}
                          </span>
                        </div>
                        <span className="text-[11px] text-slate-500">
                          cost {ev.cost.toFixed(2)}
                        </span>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
