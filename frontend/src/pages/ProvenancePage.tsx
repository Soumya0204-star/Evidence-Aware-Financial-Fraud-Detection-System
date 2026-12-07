import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  EyeOff,
  GitFork,
  HelpCircle,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import {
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
  useProvenanceEdgeDetail,
  useProvenanceEdges,
  useProvenanceReport,
  useProvenanceStatus,
  useRunProvenanceSimulation,
} from "@/hooks/useProvenance";
import type { ProvenanceEdgeQuery } from "@/lib/api/provenance";
import type {
  MissingnessMechanism,
  ProvenanceState,
} from "@/types/provenance";

const STATE_BADGE: Record<
  ProvenanceState,
  { label: string; badgeClass: string; icon: typeof CheckCircle2 }
> = {
  observed: {
    label: "Observed",
    badgeClass: "bg-emerald-50 text-emerald-700 border-emerald-200",
    icon: CheckCircle2,
  },
  missing: {
    label: "Missing",
    badgeClass: "bg-rose-50 text-rose-700 border-rose-200",
    icon: EyeOff,
  },
  delayed: {
    label: "Delayed",
    badgeClass: "bg-amber-50 text-amber-700 border-amber-200",
    icon: Clock,
  },
  unverified: {
    label: "Unverified",
    badgeClass: "bg-purple-50 text-purple-700 border-purple-200",
    icon: HelpCircle,
  },
};

const MECHANISM_LABELS: Record<MissingnessMechanism, string> = {
  random: "Random Missingness",
  temporal_delay: "Time-Dependent Delayed Arrival",
  selective_regional: "Selective Regional Missingness",
};

function ProvenanceStateBadge({ state }: { state: ProvenanceState }) {
  const meta = STATE_BADGE[state] ?? STATE_BADGE.unverified;
  const Icon = meta.icon;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${meta.badgeClass}`}
    >
      <Icon className="h-3 w-3" />
      {meta.label}
    </span>
  );
}

export function ProvenancePage() {
  const [mechanism, setMechanism] =
    useState<MissingnessMechanism>("selective_regional");
  const [missingRate, setMissingRate] = useState<number>(0.2);
  const [rerunBenchmark, setRerunBenchmark] = useState<boolean>(false);

  const [stateFilter, setStateFilter] = useState<string>("all");
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [txIdInput, setTxIdInput] = useState<string>("");
  const [offset, setOffset] = useState<number>(0);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const limit = 20;

  const statusQuery = useProvenanceStatus();
  const status = statusQuery.data;
  const provenanceReady = Boolean(status?.provenance_ready);

  const reportQuery = useProvenanceReport(provenanceReady);
  const report = reportQuery.data?.report ?? null;

  const edgeQueryParams: ProvenanceEdgeQuery = useMemo(() => {
    const parsedTx = Number(txIdInput.trim());
    return {
      state:
        stateFilter === "all" ? undefined : (stateFilter as ProvenanceState),
      split:
        splitFilter === "all"
          ? undefined
          : (splitFilter as "train" | "val" | "test"),
      tx_id:
        txIdInput.trim() !== "" && !Number.isNaN(parsedTx)
          ? parsedTx
          : undefined,
      limit,
      offset,
    };
  }, [stateFilter, splitFilter, txIdInput, limit, offset]);

  const edgesQuery = useProvenanceEdges(edgeQueryParams, provenanceReady);
  const edgeDetailQuery = useProvenanceEdgeDetail(
    selectedEdgeId,
    provenanceReady
  );
  const simMutation = useRunProvenanceSimulation();

  // Build Recharts data pivoting benchmark conditions by missing_pct across mechanisms
  const degradationChartData = useMemo(() => {
    const conditions = report?.benchmark?.conditions ?? [];
    if (!conditions.length) return [];
    const primaryModel = (report?.benchmark?.models_evaluated ?? []).includes(
      "gat"
    )
      ? "gat"
      : (report?.benchmark?.models_evaluated ?? [])[0];
    const byPct = new Map<number, Record<string, number>>();
    for (const c of conditions) {
      const row = byPct.get(c.missing_pct) ?? { missing_pct: c.missing_pct };
      if (primaryModel && c.models[primaryModel]) {
        row[`pr_auc_${c.mechanism}`] = c.models[primaryModel].pr_auc;
      }
      row[`wcc_${c.mechanism}`] = c.structure.wcc_count;
      byPct.set(c.missing_pct, row);
    }
    return Array.from(byPct.values()).sort(
      (a, b) => a.missing_pct - b.missing_pct
    );
  }, [report]);

  const activeSummary = report?.active_scenario?.ledger_summary;
  const refStruct = report?.benchmark?.reference_baseline?.structure;
  const activeCond = useMemo(() => {
    const conds = report?.benchmark?.conditions ?? [];
    if (!report?.active_scenario) return null;
    const pct = Math.round(report.active_scenario.missing_rate * 100);
    return (
      conds.find(
        (c) =>
          c.mechanism === report.active_scenario.mechanism &&
          c.missing_pct === pct
      ) ?? null
    );
  }, [report]);

  const handleSimulate = () => {
    simMutation.mutate({
      mechanism,
      missing_rate: missingRate,
      run_benchmark: rerunBenchmark || !provenanceReady,
    });
  };

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <GitFork className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Partial Observability & Simulated Provenance
            </h1>
            <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-amber-800">
              Simulated Evidence Layer
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Isolates the complete reference graph from the observed graph under
            5%, 10%, 20%, and 40% simulated non-observability.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={mechanism}
            onChange={(e) =>
              setMechanism(e.target.value as MissingnessMechanism)
            }
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="selective_regional">Selective Regional</option>
            <option value="temporal_delay">Temporal Delay</option>
            <option value="random">Random Missingness</option>
          </select>

          <select
            value={String(missingRate)}
            onChange={(e) => setMissingRate(Number(e.target.value))}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="0.05">5% Missing</option>
            <option value="0.1">10% Missing</option>
            <option value="0.2">20% Missing</option>
            <option value="0.4">40% Missing</option>
          </select>

          <label className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={rerunBenchmark}
              onChange={(e) => setRerunBenchmark(e.target.checked)}
              className="rounded border-slate-300"
            />
            Full Sweep
          </label>

          <button
            type="button"
            onClick={handleSimulate}
            disabled={simMutation.isPending || !status?.phase2_ready}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {simMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {provenanceReady ? "Apply Scenario" : "Run Simulation"}
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              edgesQuery.refetch();
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Explicit Simulated Evidence Disclosure */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
        <div>
          <span className="font-semibold">Methodology Disclosure: </span>
          {status?.disclosure?.note ??
            "All edge observability states (Observed, Missing, Delayed, Unverified), arrival delays, sources, and verification flags are controlled experimental simulations. The Elliptic dataset does not contain real bank evidence provenance."}
        </div>
      </div>

      {simMutation.isError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          Simulation request failed. Verify FastAPI and Phase 2 graph artifacts
          are ready.
        </div>
      )}

      {!provenanceReady && !statusQuery.isLoading && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
          <AlertTriangle className="h-5 w-5 text-amber-500" />
          <span>
            Phase 6 provenance artifacts have not been generated yet. Click{" "}
            <strong>Run Simulation</strong> above or run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              scripts/run_phase6_provenance.py
            </code>
            .
          </span>
        </div>
      )}

      {provenanceReady && report && activeSummary && (
        <>
          {/* Summary KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Active Scenario
              </div>
              <div className="mt-1 text-base font-semibold text-slate-900">
                {MECHANISM_LABELS[report.active_scenario.mechanism]}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Target missingness:{" "}
                {Math.round(report.active_scenario.missing_rate * 100)}%
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-emerald-700">
                Observed Edges
              </div>
              <div className="mt-1 text-2xl font-bold text-emerald-800">
                {activeSummary.state_counts.observed.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-emerald-700">
                of {activeSummary.total_reference_edges.toLocaleString()}{" "}
                reference edges
              </div>
            </div>

            <div className="rounded-xl border border-rose-200 bg-rose-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-rose-700">
                Missing Edges
              </div>
              <div className="mt-1 text-2xl font-bold text-rose-800">
                {activeSummary.state_counts.missing.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-rose-700">
                Excluded from inference graph
              </div>
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-amber-700">
                Delayed / Unverified
              </div>
              <div className="mt-1 text-2xl font-bold text-amber-800">
                {(
                  activeSummary.state_counts.delayed +
                  activeSummary.state_counts.unverified
                ).toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-amber-700">
                Delayed {activeSummary.state_counts.delayed.toLocaleString()} ·
                Unverified{" "}
                {activeSummary.state_counts.unverified.toLocaleString()}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Structural Fragmentation
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {activeCond
                  ? activeCond.structure.wcc_count.toLocaleString()
                  : refStruct?.wcc_count.toLocaleString() ?? "—"}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                WCCs (Reference: {refStruct?.wcc_count.toLocaleString() ?? "—"})
              </div>
            </div>
          </div>

          {/* Charts: PR-AUC Degradation + Structural Fragmentation */}
          {degradationChartData.length > 0 && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="text-sm font-semibold text-slate-900">
                  Test PR-AUC Across Missingness Mechanisms (GAT)
                </h2>
                <p className="mb-4 text-xs text-slate-500">
                  Evaluated strictly on ObservedGraphView without hidden
                  reference leakage.
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={degradationChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="missing_pct"
                        tickFormatter={(v) => `${v}%`}
                        fontSize={11}
                      />
                      <YAxis domain={["auto", "auto"]} fontSize={11} />
                      <Tooltip
                        formatter={(val: number) => val.toFixed(4)}
                        labelFormatter={(lbl) => `${lbl}% Non-Observed Edges`}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line
                        type="monotone"
                        dataKey="pr_auc_random"
                        name="Random"
                        stroke="#2563eb"
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="pr_auc_temporal_delay"
                        name="Temporal Delay"
                        stroke="#d97706"
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="pr_auc_selective_regional"
                        name="Selective Regional"
                        stroke="#dc2626"
                        strokeWidth={2}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="text-sm font-semibold text-slate-900">
                  Observed vs. Reference Graph Fragmentation (WCC Count)
                </h2>
                <p className="mb-4 text-xs text-slate-500">
                  Weakly connected components increase as edges are withheld.
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={degradationChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="missing_pct"
                        tickFormatter={(v) => `${v}%`}
                        fontSize={11}
                      />
                      <YAxis fontSize={11} />
                      <Tooltip
                        formatter={(val: number) => val.toLocaleString()}
                        labelFormatter={(lbl) => `${lbl}% Non-Observed Edges`}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line
                        type="monotone"
                        dataKey="wcc_random"
                        name="Random"
                        stroke="#2563eb"
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="wcc_temporal_delay"
                        name="Temporal Delay"
                        stroke="#d97706"
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="wcc_selective_regional"
                        name="Selective Regional"
                        stroke="#dc2626"
                        strokeWidth={2}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Provenance Relationship Ledger + Detail Inspector */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Simulated Relationship Provenance Ledger
                  </h2>
                  <p className="text-xs text-slate-500">
                    Filter relationships by observability state, split, or
                    transaction ID and select one to inspect provenance fields.
                  </p>
                </div>
              </div>

              {/* Filter Bar */}
              <div className="mt-4 flex flex-wrap items-center gap-2">
                {(
                  ["all", "observed", "missing", "delayed", "unverified"] as const
                ).map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => {
                      setStateFilter(st);
                      setOffset(0);
                    }}
                    className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium capitalize transition ${
                      stateFilter === st
                        ? "border-indigo-600 bg-indigo-600 text-white"
                        : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                    }`}
                  >
                    {st}
                  </button>
                ))}

                <select
                  value={splitFilter}
                  onChange={(e) => {
                    setSplitFilter(e.target.value);
                    setOffset(0);
                  }}
                  className="ml-auto rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="all">All Splits</option>
                  <option value="train">Train (t1–t34)</option>
                  <option value="val">Val (t35–t42)</option>
                  <option value="test">Test (t43–t49)</option>
                </select>

                <input
                  type="text"
                  placeholder="Filter tx_id..."
                  value={txIdInput}
                  onChange={(e) => {
                    setTxIdInput(e.target.value);
                    setOffset(0);
                  }}
                  className="w-36 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Edge ID</th>
                      <th className="px-3 py-2 font-medium">Src → Dst Tx</th>
                      <th className="px-3 py-2 font-medium">Timestep</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                      <th className="px-3 py-2 font-medium">In Observed</th>
                      <th className="px-3 py-2 font-medium">Verification</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {edgesQuery.isLoading ? (
                      <tr>
                        <td
                          colSpan={6}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          Loading provenance ledger...
                        </td>
                      </tr>
                    ) : (edgesQuery.data?.items ?? []).length === 0 ? (
                      <tr>
                        <td
                          colSpan={6}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          No relationships match the selected filters.
                        </td>
                      </tr>
                    ) : (
                      edgesQuery.data!.items.map((edge) => {
                        const isSelected = selectedEdgeId === edge.edge_id;
                        return (
                          <tr
                            key={edge.edge_id}
                            onClick={() => setSelectedEdgeId(edge.edge_id)}
                            className={`cursor-pointer transition hover:bg-indigo-50/50 ${
                              isSelected ? "bg-indigo-50" : ""
                            }`}
                          >
                            <td className="px-3 py-2 font-mono font-medium text-slate-800">
                              {edge.edge_id}
                            </td>
                            <td className="px-3 py-2 font-mono text-slate-600">
                              {edge.src_tx_id} → {edge.dst_tx_id}
                            </td>
                            <td className="px-3 py-2 text-slate-600">
                              t{edge.effective_timestep} ({edge.split})
                            </td>
                            <td className="px-3 py-2">
                              <ProvenanceStateBadge
                                state={edge.provenance_state}
                              />
                            </td>
                            <td className="px-3 py-2">
                              {edge.in_observed_graph ? (
                                <span className="font-medium text-emerald-700">
                                  Yes
                                </span>
                              ) : (
                                <span className="font-medium text-rose-700">
                                  Hidden
                                </span>
                              )}
                            </td>
                            <td className="px-3 py-2 text-slate-600">
                              {edge.verification_state}
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>

              {/* Pagination */}
              {edgesQuery.data && (
                <div className="mt-4 flex items-center justify-between text-xs text-slate-500">
                  <span>
                    Showing{" "}
                    {Math.min(
                      edgesQuery.data.total_matching,
                      offset + 1
                    ).toLocaleString()}
                    –
                    {Math.min(
                      edgesQuery.data.total_matching,
                      offset + limit
                    ).toLocaleString()}{" "}
                    of {edgesQuery.data.total_matching.toLocaleString()} edges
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
                      disabled={offset + limit >= edgesQuery.data.total_matching}
                      onClick={() => setOffset(offset + limit)}
                      className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Selected Relationship Provenance Inspector */}
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Provenance Detail Inspector
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Select any relationship row to view its simulated source,
                observation timing, verification state, and reason.
              </p>

              {!selectedEdgeId ? (
                <div className="mt-6 rounded-lg border border-dashed border-slate-300 p-6 text-center text-xs text-slate-500">
                  No relationship selected. Click a row in the provenance ledger.
                </div>
              ) : edgeDetailQuery.isLoading ? (
                <div className="mt-6 flex items-center justify-center py-8 text-xs text-slate-500">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Loading metadata...
                </div>
              ) : edgeDetailQuery.data ? (
                <div className="mt-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                    <span className="font-mono font-semibold text-slate-900">
                      {edgeDetailQuery.data.edge_id}
                    </span>
                    <ProvenanceStateBadge
                      state={edgeDetailQuery.data.provenance_state}
                    />
                  </div>

                  <dl className="space-y-2">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Transactions</dt>
                      <dd className="font-mono text-slate-800">
                        {edgeDetailQuery.data.src_tx_id} →{" "}
                        {edgeDetailQuery.data.dst_tx_id}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Source System</dt>
                      <dd className="font-mono text-slate-800">
                        {edgeDetailQuery.data.source}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Verification State</dt>
                      <dd className="font-medium text-slate-800">
                        {edgeDetailQuery.data.verification_state}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Observation Time</dt>
                      <dd className="text-slate-800">
                        {edgeDetailQuery.data.observation_time !== null
                          ? `t${edgeDetailQuery.data.observation_time}`
                          : "Not yet observed"}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Expected Arrival</dt>
                      <dd className="text-slate-800">
                        {edgeDetailQuery.data.expected_arrival_time !== null
                          ? `t${edgeDetailQuery.data.expected_arrival_time}`
                          : "N/A"}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Mechanism</dt>
                      <dd className="text-slate-800">
                        {edgeDetailQuery.data.mechanism} (
                        {Math.round(edgeDetailQuery.data.missing_rate * 100)}%)
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Simulated Tag</dt>
                      <dd className="font-semibold text-amber-700">
                        {edgeDetailQuery.data.is_simulated
                          ? "is_simulated = true"
                          : "false"}
                      </dd>
                    </div>
                  </dl>

                  <div className="rounded-lg bg-slate-50 p-3 text-slate-700">
                    <div className="font-semibold text-slate-800">Reason</div>
                    <p className="mt-1 leading-relaxed">
                      {edgeDetailQuery.data.reason}
                    </p>
                  </div>
                </div>
              ) : (
                <div className="mt-6 text-xs text-rose-700">
                  Failed to load details for {selectedEdgeId}.
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
