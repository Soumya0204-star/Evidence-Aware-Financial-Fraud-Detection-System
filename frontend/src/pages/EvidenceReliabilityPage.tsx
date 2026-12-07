import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { SupportingRegionCanvas } from "@/components/graph/SupportingRegionCanvas";
import {
  useReliabilityReport,
  useReliabilityStatus,
  useReliabilityTransactions,
  useRunReliabilityAssessment,
  useTransactionReliabilityDetail,
} from "@/hooks/useReliability";
import type { ReliabilityListQuery } from "@/lib/api/reliability";
import type {
  ReliabilityTier,
  RiskReliabilityQuadrant,
} from "@/types/reliability";

const QUADRANT_BADGE: Record<
  RiskReliabilityQuadrant,
  { label: string; cls: string }
> = {
  high_risk_high_reliability: {
    label: "High Risk / High Reliability",
    cls: "bg-rose-50 text-rose-800 border-rose-200",
  },
  high_risk_low_reliability: {
    label: "High Risk / Low Reliability (Verify)",
    cls: "bg-amber-50 text-amber-800 border-amber-200",
  },
  low_risk_high_reliability: {
    label: "Low Risk / High Reliability",
    cls: "bg-emerald-50 text-emerald-800 border-emerald-200",
  },
  low_risk_low_reliability: {
    label: "Low Risk / Low Reliability (Blind Spot)",
    cls: "bg-slate-100 text-slate-700 border-slate-300",
  },
};

export function EvidenceReliabilityPage() {
  const [modelKey, setModelKey] = useState<"gat" | "graphsage">("gat");
  const [quadrantFilter, setQuadrantFilter] = useState<string>("all");
  const [tierFilter, setTierFilter] = useState<string>("all");
  const [dependentOnly, setDependentOnly] = useState<boolean>(false);
  const [txIdInput, setTxIdInput] = useState<string>("");
  const [offset, setOffset] = useState<number>(0);
  const [selectedTxId, setSelectedTxId] = useState<number | null>(null);
  const limit = 20;

  const statusQuery = useReliabilityStatus();
  const status = statusQuery.data;
  const ready = Boolean(status?.reliability_ready);

  const reportQuery = useReliabilityReport(ready);
  const report = reportQuery.data?.report ?? null;

  const listParams: ReliabilityListQuery = useMemo(() => {
    const parsedTx = Number(txIdInput.trim());
    return {
      quadrant:
        quadrantFilter === "all"
          ? undefined
          : (quadrantFilter as RiskReliabilityQuadrant),
      tier:
        tierFilter === "all" ? undefined : (tierFilter as ReliabilityTier),
      dependent_only: dependentOnly || undefined,
      tx_id:
        txIdInput.trim() !== "" && !Number.isNaN(parsedTx)
          ? parsedTx
          : undefined,
      sort_by: "high_risk_low_reliability",
      limit,
      offset,
    };
  }, [quadrantFilter, tierFilter, dependentOnly, txIdInput, limit, offset]);

  const txListQuery = useReliabilityTransactions(listParams, ready);
  const detailQuery = useTransactionReliabilityDetail(selectedTxId, ready);
  const assessMutation = useRunReliabilityAssessment();

  // Pivot calibration curves for Recharts (All Test vs High Reliability vs Low Reliability)
  const calibrationChartData = useMemo(() => {
    const overallBins = report?.calibration?.overall?.bins ?? [];
    const hiBins = report?.calibration?.high_reliability?.bins ?? [];
    const loBins = report?.calibration?.low_reliability?.bins ?? [];
    return overallBins.map((b, idx) => ({
      midpoint: b.bin_midpoint,
      perfect: b.bin_midpoint,
      overall: b.empirical_illicit_rate,
      high_rel: hiBins[idx]?.empirical_illicit_rate ?? null,
      low_rel: loBins[idx]?.empirical_illicit_rate ?? null,
    }));
  }, [report]);

  const highRiskLowRelPoints = useMemo(
    () =>
      (report?.scatter_sample ?? []).filter(
        (p) => p.quadrant === "high_risk_low_reliability"
      ),
    [report]
  );
  const highRiskHighRelPoints = useMemo(
    () =>
      (report?.scatter_sample ?? []).filter(
        (p) => p.quadrant === "high_risk_high_reliability"
      ),
    [report]
  );
  const lowRiskPoints = useMemo(
    () =>
      (report?.scatter_sample ?? []).filter(
        (p) =>
          p.quadrant === "low_risk_high_reliability" ||
          p.quadrant === "low_risk_low_reliability"
      ),
    [report]
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Evidence Reliability Assessment
            </h1>
            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase text-indigo-800">
              Risk ≠ Reliability
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Decouples GNN fraud risk probability from evidence coverage,
            perturbation stability, calibration, and explanation consistency.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={modelKey}
            onChange={(e) =>
              setModelKey(e.target.value as "gat" | "graphsage")
            }
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700"
          >
            <option value="gat">GAT Model</option>
            <option value="graphsage">GraphSAGE Model</option>
          </select>

          <button
            type="button"
            onClick={() => assessMutation.mutate(modelKey)}
            disabled={assessMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {assessMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {ready ? "Re-run Assessment" : "Run Assessment"}
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              txListQuery.refetch();
            }}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {!ready && !statusQuery.isLoading && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
          <AlertTriangle className="h-5 w-5 text-amber-500" />
          <span>
            Phase 7 evidence reliability artifacts are not generated yet. Ensure
            Phase 4 & Phase 6 are ready and click <strong>Run Assessment</strong>{" "}
            or run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              scripts/run_phase7_reliability.py
            </code>
            .
          </span>
        </div>
      )}

      {ready && report && (
        <>
          {/* Separate Dimensions KPI Row */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Mean Fraud Probability (p)
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {(report.summary.mean_fraud_probability * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Raw model risk score only ({report.display_name})
              </div>
            </div>

            <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-indigo-700">
                Mean Evidence Coverage (C)
              </div>
              <div className="mt-1 text-2xl font-bold text-indigo-900">
                {(report.summary.mean_coverage * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-xs text-indigo-700">
                1-hop & 2-hop observed link ratio
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4 shadow-sm">
              <div className="text-xs font-medium text-emerald-700">
                Prediction Stability (S)
              </div>
              <div className="mt-1 text-2xl font-bold text-emerald-900">
                {(report.summary.mean_stability * 100).toFixed(1)}%
              </div>
              <div className="mt-1 text-xs text-emerald-700">
                Across {report.num_perturbations} alternative observations
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">
                Test Calibration (ECE / Brier)
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {report.calibration.overall.ece.toFixed(4)}
              </div>
              <div className="mt-1 text-xs text-slate-500">
                Brier: {report.calibration.overall.brier_score.toFixed(4)} · Exp
                Jaccard: {report.explanation_stability.mean_top3_jaccard.toFixed(2)}
              </div>
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/50 p-4 shadow-sm">
              <div className="text-xs font-medium text-amber-800">
                High Risk / Low Reliability
              </div>
              <div className="mt-1 text-2xl font-bold text-amber-900">
                {(
                  report.summary.quadrant_counts.high_risk_low_reliability ?? 0
                ).toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-amber-800">
                Flagged predictions needing evidence verification
              </div>
            </div>
          </div>

          {/* Charts Row 1: Risk vs Reliability Scatter + Calibration Diagram */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Fraud Probability vs. Evidence Reliability (Quadrants)
                </h2>
              </div>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Demonstrates that high fraud probability (x ≥{" "}
                {report.model_threshold}) can coincide with low evidence
                reliability (y &lt; 0.55).
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      type="number"
                      dataKey="fraud_probability"
                      name="Fraud Prob p"
                      domain={[0, 1]}
                      fontSize={11}
                    />
                    <YAxis
                      type="number"
                      dataKey="evidence_reliability_score"
                      name="Reliability R"
                      domain={[0, 1]}
                      fontSize={11}
                    />
                    <Tooltip
                      formatter={(val: number) => val.toFixed(3)}
                      cursor={{ strokeDasharray: "3 3" }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine
                      x={report.model_threshold}
                      stroke="#64748b"
                      strokeDasharray="4 4"
                    />
                    <ReferenceLine
                      y={0.55}
                      stroke="#64748b"
                      strokeDasharray="4 4"
                    />
                    <Scatter
                      name="High Risk / Low Reliability"
                      data={highRiskLowRelPoints}
                      fill="#d97706"
                    />
                    <Scatter
                      name="High Risk / High Reliability"
                      data={highRiskHighRelPoints}
                      fill="#dc2626"
                    />
                    <Scatter
                      name="Low Risk"
                      data={lowRiskPoints}
                      fill="#10b981"
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Model Calibration Stratified by Reliability Tier
                </h2>
              </div>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Empirical illicit rate vs. predicted probability across test bins.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={calibrationChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="midpoint" fontSize={11} />
                    <YAxis domain={[0, 1]} fontSize={11} />
                    <Tooltip
                      formatter={(val: number) =>
                        val !== null ? val.toFixed(3) : "N/A"
                      }
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line
                      type="monotone"
                      dataKey="perfect"
                      name="Ideal Diagonal"
                      stroke="#94a3b8"
                      strokeDasharray="4 4"
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="overall"
                      name="All Test"
                      stroke="#2563eb"
                      strokeWidth={2}
                      connectNulls
                    />
                    <Line
                      type="monotone"
                      dataKey="high_rel"
                      name="High Reliability"
                      stroke="#059669"
                      strokeWidth={2}
                      connectNulls
                    />
                    <Line
                      type="monotone"
                      dataKey="low_rel"
                      name="Low Reliability"
                      stroke="#dc2626"
                      strokeWidth={2}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Controlled Missingness Comparison + Mathematical Definitions */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Reliability Under Controlled Missingness Rates (5% – 40%)
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Tracks coverage, stability, and calibration as edges are
                systematically hidden.
              </p>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Missing %</th>
                      <th className="px-3 py-2 font-medium">Mean R</th>
                      <th className="px-3 py-2 font-medium">Coverage C</th>
                      <th className="px-3 py-2 font-medium">Stability S</th>
                      <th className="px-3 py-2 font-medium">Low-Rel %</th>
                      <th className="px-3 py-2 font-medium">Brier</th>
                      <th className="px-3 py-2 font-medium">ECE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.missingness_comparison.map((row) => (
                      <tr key={row.missing_pct}>
                        <td className="px-3 py-2 font-semibold text-slate-800">
                          {row.missing_pct}%
                        </td>
                        <td className="px-3 py-2">{row.mean_reliability.toFixed(3)}</td>
                        <td className="px-3 py-2">{row.mean_coverage.toFixed(3)}</td>
                        <td className="px-3 py-2">{row.mean_stability.toFixed(3)}</td>
                        <td className="px-3 py-2 text-amber-700">
                          {row.low_reliability_share_pct}%
                        </td>
                        <td className="px-3 py-2">{row.brier_score.toFixed(4)}</td>
                        <td className="px-3 py-2">{row.ece.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Mathematical Definitions & Assumptions
                </h2>
              </div>
              <div className="mt-3 space-y-2 text-xs text-slate-700">
                {Object.entries(report.mathematical_definitions).map(
                  ([key, formula]) => (
                    <div key={key} className="rounded-lg bg-slate-50 p-2.5">
                      <span className="font-mono font-semibold text-indigo-700">
                        {key}
                      </span>
                      <p className="mt-0.5 text-slate-600">{formula}</p>
                    </div>
                  )
                )}
              </div>
            </div>
          </div>

          {/* Interactive Transaction Reliability Explorer + Supporting Graph Region */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Transaction Reliability Breakdown & Missing-Edge Dependence
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Fraud probability, coverage, stability, and composite
                reliability displayed separately. Select a row to inspect its
                supporting graph region and reliability explanation.
              </p>

              {/* Filters */}
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <select
                  value={quadrantFilter}
                  onChange={(e) => {
                    setQuadrantFilter(e.target.value);
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="all">All Quadrants</option>
                  <option value="high_risk_low_reliability">
                    High Risk / Low Reliability
                  </option>
                  <option value="high_risk_high_reliability">
                    High Risk / High Reliability
                  </option>
                  <option value="low_risk_low_reliability">
                    Low Risk / Low Reliability
                  </option>
                  <option value="low_risk_high_reliability">
                    Low Risk / High Reliability
                  </option>
                </select>

                <select
                  value={tierFilter}
                  onChange={(e) => {
                    setTierFilter(e.target.value);
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="all">All Tiers</option>
                  <option value="low">Low Reliability</option>
                  <option value="medium">Medium Reliability</option>
                  <option value="high">High Reliability</option>
                </select>

                <label className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700">
                  <input
                    type="checkbox"
                    checked={dependentOnly}
                    onChange={(e) => {
                      setDependentOnly(e.target.checked);
                      setOffset(0);
                    }}
                  />
                  Missing/Unverified Dependent
                </label>

                <input
                  type="text"
                  placeholder="Search tx_id..."
                  value={txIdInput}
                  onChange={(e) => {
                    setTxIdInput(e.target.value);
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
                      <th className="px-3 py-2 font-medium">Fraud Prob p</th>
                      <th className="px-3 py-2 font-medium">Reliability R</th>
                      <th className="px-3 py-2 font-medium">Coverage C</th>
                      <th className="px-3 py-2 font-medium">Stability S</th>
                      <th className="px-3 py-2 font-medium">Non-Obs Edges</th>
                      <th className="px-3 py-2 font-medium">Quadrant</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {txListQuery.isLoading ? (
                      <tr>
                        <td
                          colSpan={7}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          Loading reliability assessments...
                        </td>
                      </tr>
                    ) : (txListQuery.data?.items ?? []).length === 0 ? (
                      <tr>
                        <td
                          colSpan={7}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          No transactions match selected filters.
                        </td>
                      </tr>
                    ) : (
                      txListQuery.data!.items.map((item) => {
                        const qMeta =
                          QUADRANT_BADGE[item.risk_reliability_quadrant];
                        const nonObs =
                          item.missing_incident_edges +
                          item.delayed_incident_edges +
                          item.unverified_incident_edges;
                        return (
                          <tr
                            key={item.tx_id}
                            onClick={() => setSelectedTxId(item.tx_id)}
                            className={`cursor-pointer transition hover:bg-indigo-50/50 ${
                              selectedTxId === item.tx_id ? "bg-indigo-50" : ""
                            }`}
                          >
                            <td className="px-3 py-2 font-mono font-semibold text-slate-800">
                              {item.tx_id}
                            </td>
                            <td className="px-3 py-2 font-semibold text-slate-900">
                              {(item.fraud_probability * 100).toFixed(1)}%
                            </td>
                            <td className="px-3 py-2 font-semibold text-indigo-700">
                              {(item.evidence_reliability_score * 100).toFixed(
                                1
                              )}
                              %
                            </td>
                            <td className="px-3 py-2">
                              {(item.coverage_score * 100).toFixed(0)}%
                            </td>
                            <td className="px-3 py-2">
                              {(item.stability_score * 100).toFixed(0)}%
                            </td>
                            <td className="px-3 py-2 text-rose-700">
                              {nonObs} /{" "}
                              {nonObs + item.observed_incident_edges}
                            </td>
                            <td className="px-3 py-2">
                              <span
                                className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${qMeta.cls}`}
                              >
                                {qMeta.label}
                              </span>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>

              {txListQuery.data && (
                <div className="mt-4 flex items-center justify-between text-xs text-slate-500">
                  <span>
                    Showing{" "}
                    {Math.min(
                      txListQuery.data.total_matching,
                      offset + 1
                    ).toLocaleString()}
                    –
                    {Math.min(
                      txListQuery.data.total_matching,
                      offset + limit
                    ).toLocaleString()}{" "}
                    of {txListQuery.data.total_matching.toLocaleString()}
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
                      disabled={
                        offset + limit >= txListQuery.data.total_matching
                      }
                      onClick={() => setOffset(offset + limit)}
                      className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Transaction Reliability Inspector + Supporting Region Graph */}
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Reliability Explanation & Supporting Region
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Displays separate scores, human-readable reliability rationale,
                and surrounding observed vs. missing/unverified links.
              </p>

              {selectedTxId === null ? (
                <div className="mt-6 rounded-lg border border-dashed border-slate-300 p-6 text-center text-xs text-slate-500">
                  Click any transaction row to inspect its reliability
                  decomposition and supporting graph region.
                </div>
              ) : detailQuery.isLoading ? (
                <div className="mt-6 flex items-center justify-center py-8 text-xs text-slate-500">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Loading supporting region...
                </div>
              ) : detailQuery.data ? (
                <div className="mt-4 space-y-4 text-xs">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                    <span className="font-mono text-sm font-bold text-slate-900">
                      Tx {detailQuery.data.tx_id} (t{detailQuery.data.timestep})
                    </span>
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium capitalize text-slate-700">
                      Label: {detailQuery.data.true_label}
                    </span>
                  </div>

                  {/* Separated Metrics Bars */}
                  <div className="space-y-2">
                    <div>
                      <div className="flex justify-between font-medium">
                        <span>Fraud Probability (Model Risk)</span>
                        <span>
                          {(detailQuery.data.fraud_probability * 100).toFixed(
                            1
                          )}
                          %
                        </span>
                      </div>
                      <div className="mt-1 h-2 w-full rounded-full bg-slate-100">
                        <div
                          className="h-2 rounded-full bg-rose-500"
                          style={{
                            width: `${Math.round(detailQuery.data.fraud_probability * 100)}%`,
                          }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between font-medium text-indigo-800">
                        <span>Evidence Reliability Score (R)</span>
                        <span>
                          {(
                            detailQuery.data.evidence_reliability_score * 100
                          ).toFixed(1)}
                          %
                        </span>
                      </div>
                      <div className="mt-1 h-2 w-full rounded-full bg-slate-100">
                        <div
                          className="h-2 rounded-full bg-indigo-600"
                          style={{
                            width: `${Math.round(detailQuery.data.evidence_reliability_score * 100)}%`,
                          }}
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-3 gap-2 pt-1 text-center">
                      <div className="rounded bg-slate-50 p-2">
                        <div className="text-[10px] text-slate-500">
                          Coverage
                        </div>
                        <div className="font-semibold text-slate-800">
                          {(detailQuery.data.coverage_score * 100).toFixed(0)}%
                        </div>
                      </div>
                      <div className="rounded bg-slate-50 p-2">
                        <div className="text-[10px] text-slate-500">
                          Stability
                        </div>
                        <div className="font-semibold text-slate-800">
                          {(detailQuery.data.stability_score * 100).toFixed(0)}%
                        </div>
                      </div>
                      <div className="rounded bg-slate-50 p-2">
                        <div className="text-[10px] text-slate-500">
                          Flip Rate
                        </div>
                        <div className="font-semibold text-slate-800">
                          {(
                            detailQuery.data.perturbation_flip_rate * 100
                          ).toFixed(0)}
                          %
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Explanation of Reliability */}
                  <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-amber-950">
                    <div className="font-semibold">Reliability Assessment</div>
                    <p className="mt-1 leading-relaxed">
                      {detailQuery.data.reliability_reason}
                    </p>
                  </div>

                  {/* Supporting Region Cytoscape Viewer */}
                  <div>
                    <div className="mb-1.5 flex items-center justify-between font-semibold text-slate-800">
                      <span>Supporting Graph Region</span>
                      <span className="text-[10px] font-normal text-slate-500">
                        Solid=Observed · Dashed=Missing/Delayed/Unverified
                      </span>
                    </div>
                    {detailQuery.data.supporting_region.nodes.length > 0 ? (
                      <SupportingRegionCanvas
                        nodes={detailQuery.data.supporting_region.nodes}
                        edges={detailQuery.data.supporting_region.edges}
                      />
                    ) : (
                      <div className="rounded border border-dashed border-slate-300 p-4 text-center text-slate-500">
                        No supporting edges in public provenance region.
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="mt-6 text-xs text-rose-700">
                  Failed to load details for tx {selectedTxId}.
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
