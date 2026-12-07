import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  HelpCircle,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  useColdStartNodes,
  useDriftReport,
  useDriftStatus,
  useRunDriftAnalysis,
} from "@/hooks/useDrift";
import type { ColdStartQuery } from "@/lib/api/drift";

const STATUS_BADGE: Record<string, string> = {
  high_risk_evidenced: "bg-rose-50 text-rose-800 border-rose-200",
  high_risk_low_evidence: "bg-amber-50 text-amber-800 border-amber-200",
  inconclusive_low_evidence: "bg-purple-50 text-purple-800 border-purple-200",
  low_risk_evidenced: "bg-emerald-50 text-emerald-700 border-emerald-200",
};

export function DriftMonitoringPage() {
  const [tierFilter, setTierFilter] = useState<string>("zero_history");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [txInput, setTxInput] = useState<string>("");
  const [offset, setOffset] = useState<number>(0);
  const limit = 20;

  const statusQuery = useDriftStatus();
  const status = statusQuery.data;
  const ready = Boolean(status?.drift_ready);

  const reportQuery = useDriftReport(ready);
  const report = reportQuery.data?.report ?? null;

  const coldParams: ColdStartQuery = useMemo(() => {
    const parsedTx = Number(txInput.trim());
    return {
      history_tier:
        tierFilter === "all"
          ? undefined
          : (tierFilter as "zero_history" | "low_history" | "established"),
      assessment_status:
        statusFilter === "all"
          ? undefined
          : (statusFilter as ColdStartQuery["assessment_status"]),
      split:
        splitFilter === "all"
          ? undefined
          : (splitFilter as "train" | "val" | "test"),
      tx_id:
        txInput.trim() !== "" && !Number.isNaN(parsedTx) ? parsedTx : undefined,
      limit,
      offset,
    };
  }, [tierFilter, statusFilter, splitFilter, txInput, limit, offset]);

  const coldQuery = useColdStartNodes(coldParams, ready);
  const analyzeMutation = useRunDriftAnalysis();

  const timeline = report?.drift_analysis?.timeline ?? [];
  const alerts = report?.drift_analysis?.alerts_summary;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Temporal Drift Monitoring & Cold-Start Assessment
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Tracks ADWIN & Page-Hinkley feature/structure shifts across t1–t49,
            compares adaptation strategies, and assesses low-history accounts
            without fabricating transaction history.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => analyzeMutation.mutate()}
            disabled={analyzeMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {analyzeMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {ready ? "Re-run Drift Analysis" : "Run Drift & Cold-Start Analysis"}
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              coldQuery.refetch();
            }}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Explicit Caveats on Covariate Shift != Concept Drift */}
      <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-950">
        <div className="flex items-center gap-2 font-semibold">
          <ShieldAlert className="h-4 w-4 text-amber-600" />
          Drift Signal Limitations & Cold-Start Constraints
        </div>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-amber-900">
          {(status?.limitations ?? []).map((lim, idx) => (
            <li key={idx}>{lim}</li>
          ))}
        </ul>
      </div>

      {!ready && !statusQuery.isLoading && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
          <AlertTriangle className="h-5 w-5 text-amber-500" />
          <span>
            Phase 10 drift & cold-start results have not been computed yet.
            Click <strong>Run Drift & Cold-Start Analysis</strong> above or run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              scripts/run_phase10_drift.py
            </code>
            .
          </span>
        </div>
      )}

      {ready && report && (
        <>
          {/* Alert & Cold-Start Summary Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                ADWIN Feature Alerts
              </div>
              <div className="mt-1 text-2xl font-bold text-indigo-700">
                {alerts?.adwin_feature_timesteps.length ?? 0}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Timesteps:{" "}
                {(alerts?.adwin_feature_timesteps ?? []).join(", ") || "None"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Page-Hinkley Alerts (Feat / Struct)
              </div>
              <div className="mt-1 text-2xl font-bold text-amber-700">
                {alerts?.ph_feature_timesteps.length ?? 0} /{" "}
                {alerts?.ph_structure_timesteps.length ?? 0}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Concept alerts:{" "}
                {(alerts?.adwin_concept_timesteps ?? []).join(", ") || "None"}
              </div>
            </div>

            <div className="rounded-xl border border-purple-200 bg-purple-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-purple-800">
                Cold-Start Nodes (≤1 Obs Link)
              </div>
              <div className="mt-1 text-2xl font-bold text-purple-900">
                {report.cold_start_analysis.summary.cold_start_total.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-purple-700">
                {report.cold_start_analysis.summary.cold_start_share_pct}% of
                observed graph
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Inconclusive Low-Evidence
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {(
                  report.cold_start_analysis.summary.assessment_status_counts
                    .inconclusive_low_evidence ?? 0
                ).toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Separated from confirmed low risk
              </div>
            </div>
          </div>

          {/* Temporal Drift Charts */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Feature Shift (KS) & Illicit Rate Over Time (t1–t49)
                </h2>
              </div>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Covariate distribution shift relative to t1–t34 vs. delayed
                labeled illicit fraction.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={timeline}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="timestep" fontSize={11} />
                    <YAxis fontSize={11} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine
                      x={43}
                      stroke="#64748b"
                      strokeDasharray="4 4"
                    />
                    <Line
                      type="monotone"
                      dataKey="feature_mean_ks"
                      name="Mean Feature KS"
                      stroke="#2563eb"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="empirical_illicit_rate"
                      name="Illicit Rate"
                      stroke="#d97706"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Graph Structural Drift (Mean Degree & Cold-Start Share)
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Monitors connectivity density and sparse-history transaction
                share across timesteps.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={timeline}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="timestep" fontSize={11} />
                    <YAxis fontSize={11} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine
                      x={43}
                      stroke="#64748b"
                      strokeDasharray="4 4"
                    />
                    <Line
                      type="monotone"
                      dataKey="mean_degree"
                      name="Mean Degree"
                      stroke="#059669"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="cold_start_share"
                      name="Cold-Start Share (deg<=1)"
                      stroke="#7c3aed"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Dedicated Temporal Model Performance Chart (PR-AUC & F1 over t1-t49) */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">
              Temporal Model Performance Across Timesteps (t1–t49)
            </h2>
            <p className="mb-3 mt-1 text-xs text-slate-500">
              Chronological PR-AUC and F1 progression comparing frozen GAT and
              tabular XGBoost across train (t1–t34), validation (t35–t42), and
              held-out test (t43–t49) windows.
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="timestep" fontSize={11} />
                  <YAxis domain={[0, 1]} fontSize={11} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <ReferenceLine
                    x={35}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                  />
                  <ReferenceLine
                    x={43}
                    stroke="#dc2626"
                    strokeDasharray="4 4"
                  />
                  <Line
                    type="monotone"
                    dataKey="gat_pr_auc"
                    name="GAT PR-AUC"
                    stroke="#4f46e5"
                    strokeWidth={2}
                    connectNulls
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="xgb_pr_auc"
                    name="XGBoost PR-AUC"
                    stroke="#059669"
                    strokeWidth={2}
                    connectNulls
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="gat_f1"
                    name="GAT F1"
                    stroke="#d97706"
                    strokeWidth={1.8}
                    connectNulls
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Controlled Drift Experiment & Adaptation Strategy Table */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Controlled Experiment: Covariate Shift vs. Concept Drift
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Demonstrates that high feature PSI alone does not necessarily
                cause the same collapse as adversarial concept drift.
              </p>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Scenario</th>
                      <th className="px-3 py-2 font-medium">PSI</th>
                      <th className="px-3 py-2 font-medium">PR-AUC</th>
                      <th className="px-3 py-2 font-medium">ROC-AUC</th>
                      <th className="px-3 py-2 font-medium">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.controlled_drift_experiment.scenarios.map((sc) => (
                      <tr key={sc.scenario}>
                        <td className="px-3 py-2 font-medium text-slate-800">
                          {sc.label}
                        </td>
                        <td className="px-3 py-2">{sc.feature_psi_l2}</td>
                        <td className="px-3 py-2 font-semibold text-indigo-700">
                          {sc.pr_auc}
                        </td>
                        <td className="px-3 py-2">{sc.roc_auc}</td>
                        <td className="px-3 py-2">{sc.f1}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Adaptation Strategy Overhead & Test Performance (t43–t49)
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Compares static frozen model vs. periodic, drift-triggered, and
                sliding-window fine-tuning.
              </p>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Strategy</th>
                      <th className="px-3 py-2 font-medium">Adaptations</th>
                      <th className="px-3 py-2 font-medium">Time (s)</th>
                      <th className="px-3 py-2 font-medium">PR-AUC</th>
                      <th className="px-3 py-2 font-medium">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.adaptation_evaluation.post_drift_strategies.map(
                      (st) => (
                        <tr key={st.strategy_key}>
                          <td className="px-3 py-2 font-medium text-slate-800">
                            {st.label}
                          </td>
                          <td className="px-3 py-2">
                            {st.adaptation_frequency}
                          </td>
                          <td className="px-3 py-2">{st.overhead_seconds}s</td>
                          <td className="px-3 py-2 font-semibold text-indigo-700">
                            {st.test_pr_auc}
                          </td>
                          <td className="px-3 py-2">{st.test_f1}</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Cold-Start Evaluation + Explorer */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-center gap-2">
              <HelpCircle className="h-4 w-4 text-indigo-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Cold-Start Model Comparison & Low-History Explorer (No History
                Fabricated)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {report.cold_start_analysis.summary.limitation_note}
            </p>

            {/* Tier comparison table */}
            <div className="mt-4 overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-500">
                  <tr>
                    <th className="px-3 py-2 font-medium">History Tier</th>
                    <th className="px-3 py-2 font-medium">Test Nodes</th>
                    <th className="px-3 py-2 font-medium">Model</th>
                    <th className="px-3 py-2 font-medium">PR-AUC</th>
                    <th className="px-3 py-2 font-medium">ROC-AUC</th>
                    <th className="px-3 py-2 font-medium">F1</th>
                    <th className="px-3 py-2 font-medium">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(
                    report.cold_start_analysis.tier_evaluation
                  ).flatMap(([tier, tInfo]) =>
                    Object.entries(tInfo.models).map(([mKey, mVal]) => (
                      <tr key={`${tier}-${mKey}`}>
                        <td className="px-3 py-2 font-semibold text-slate-800">
                          {tier}
                        </td>
                        <td className="px-3 py-2">
                          {tInfo.test_labeled_count.toLocaleString()}
                        </td>
                        <td className="px-3 py-2">{mVal.display_name}</td>
                        <td className="px-3 py-2 font-semibold text-indigo-700">
                          {mVal.pr_auc}
                        </td>
                        <td className="px-3 py-2">{mVal.roc_auc}</td>
                        <td className="px-3 py-2">{mVal.f1}</td>
                        <td className="px-3 py-2">{mVal.brier_score}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {/* Cold-start node filters */}
            <div className="mt-6 flex flex-wrap items-center gap-2">
              <select
                value={tierFilter}
                onChange={(e) => {
                  setTierFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="zero_history">Zero History (deg = 0)</option>
                <option value="low_history">Low History (deg = 1)</option>
                <option value="established">Established (deg ≥ 2)</option>
                <option value="all">All Tiers</option>
              </select>

              <select
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="all">All Assessment Statuses</option>
                <option value="high_risk_low_evidence">
                  High Risk / Low Evidence
                </option>
                <option value="inconclusive_low_evidence">
                  Inconclusive / Low Evidence
                </option>
                <option value="high_risk_evidenced">
                  High Risk / Evidenced
                </option>
                <option value="low_risk_evidenced">
                  Low Risk / Evidenced
                </option>
              </select>

              <select
                value={splitFilter}
                onChange={(e) => {
                  setSplitFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
              >
                <option value="test">Test Split</option>
                <option value="val">Val Split</option>
                <option value="train">Train Split</option>
                <option value="all">All Splits</option>
              </select>

              <input
                type="text"
                placeholder="Search tx_id..."
                value={txInput}
                onChange={(e) => {
                  setTxInput(e.target.value);
                  setOffset(0);
                }}
                className="ml-auto w-32 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-700"
              />
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-500">
                  <tr>
                    <th className="px-3 py-2 font-medium">Tx ID</th>
                    <th className="px-3 py-2 font-medium">Obs Degree</th>
                    <th className="px-3 py-2 font-medium">
                      Evidence Availability
                    </th>
                    <th className="px-3 py-2 font-medium">GAT Prob</th>
                    <th className="px-3 py-2 font-medium">XGB Prob</th>
                    <th className="px-3 py-2 font-medium">Cold-Start Hybrid</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-3 py-2 font-medium">History Uncertainty</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(coldQuery.data?.items ?? []).map((item) => {
                    const isUncertain =
                      item.uncertain_due_to_history ??
                      (item.evidence_availability_score < 0.55 ||
                        item.is_cold_start);
                    return (
                      <tr key={item.tx_id} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono font-semibold text-slate-800">
                          {item.tx_id} (t{item.timestep})
                        </td>
                        <td className="px-3 py-2">{item.observed_degree}</td>
                        <td className="px-3 py-2 font-semibold text-purple-700">
                          {(item.evidence_availability_score * 100).toFixed(0)}%
                        </td>
                        <td className="px-3 py-2">
                          {(item.prob_gat * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2">
                          {(item.prob_xgboost * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2 font-semibold text-slate-900">
                          {(item.prob_cold_start_hybrid * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${STATUS_BADGE[item.assessment_status] ?? "bg-slate-100 text-slate-700"}`}
                          >
                            {item.assessment_status}
                          </span>
                        </td>
                        <td className="px-3 py-2">
                          <div className="flex flex-col gap-0.5">
                            <span
                              className={`inline-block w-fit rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                                isUncertain
                                  ? "border-amber-200 bg-amber-50 text-amber-800"
                                  : "border-emerald-200 bg-emerald-50 text-emerald-700"
                              }`}
                            >
                              {isUncertain
                                ? "Uncertain — Insufficient History"
                                : "Sufficient History"}
                            </span>
                            {item.uncertainty_reason && (
                              <span className="text-[10px] text-slate-500">
                                {item.uncertainty_reason}
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {coldQuery.data && (
              <div className="mt-4 flex items-center justify-between text-xs text-slate-500">
                <span>
                  Showing{" "}
                  {Math.min(
                    coldQuery.data.total_matching,
                    offset + 1
                  ).toLocaleString()}
                  –
                  {Math.min(
                    coldQuery.data.total_matching,
                    offset + limit
                  ).toLocaleString()}{" "}
                  of {coldQuery.data.total_matching.toLocaleString()}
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
                    disabled={offset + limit >= coldQuery.data.total_matching}
                    onClick={() => setOffset(offset + limit)}
                    className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
