import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  History,
  Info,
  Loader2,
  Play,
  RefreshCw,
  Scale,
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
  useInvestigationCaseDetail,
  useInvestigationCases,
  useInvestigationHistory,
  useInvestigationReport,
  useInvestigationsStatus,
  useRunPrioritisation,
  useSubmitFeedback,
} from "@/hooks/useInvestigations";
import type { InvestigationCasesQuery } from "@/lib/api/investigations";

const ACTION_BADGE: Record<string, { label: string; cls: string }> = {
  analyst_review_well_evidenced: {
    label: "Analyst Review (Well Evidenced)",
    cls: "bg-rose-50 text-rose-800 border-rose-200",
  },
  acquire_evidence_before_escalation: {
    label: "Acquire Evidence First",
    cls: "bg-amber-50 text-amber-800 border-amber-200",
  },
  cautious_review_sparse_context: {
    label: "Cautious Review (Sparse Context)",
    cls: "bg-purple-50 text-purple-800 border-purple-200",
  },
  monitor_incomplete_evidence: {
    label: "Monitor Incomplete Evidence",
    cls: "bg-sky-50 text-sky-800 border-sky-200",
  },
  routine_monitoring: {
    label: "Routine Monitoring",
    cls: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
};

export function InvestigationQueuePage() {
  const [sortBy, setSortBy] = useState<InvestigationCasesQuery["sort_by"]>(
    "priority_score"
  );
  const [actionFilter, setActionFilter] = useState<string>("all");
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [capacity, setCapacity] = useState<string>("100");
  const [txInput, setTxInput] = useState<string>("");
  const [offset, setOffset] = useState<number>(0);
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const limit = 20;

  // Hypothetical feedback form state
  const [disposition, setDisposition] = useState<
    | "confirmed_suspicious_pattern"
    | "false_positive_benign"
    | "insufficient_evidence_defer"
    | "needs_more_evidence"
  >("needs_more_evidence");
  const [confidence, setConfidence] = useState<number>(0.8);
  const [analystId, setAnalystId] = useState<string>("analyst_sim_01");
  const [notes, setNotes] = useState<string>("");
  const [isValidated, setIsValidated] = useState<boolean>(false);

  const statusQuery = useInvestigationsStatus();
  const status = statusQuery.data;
  const ready = Boolean(status?.investigations_ready);

  const reportQuery = useInvestigationReport(ready);
  const report = reportQuery.data?.report ?? null;

  const caseParams: InvestigationCasesQuery = useMemo(() => {
    const parsedTx = Number(txInput.trim());
    const parsedCap = Number(capacity);
    return {
      recommended_action: actionFilter === "all" ? undefined : actionFilter,
      split:
        splitFilter === "all"
          ? undefined
          : (splitFilter as "train" | "val" | "test"),
      sort_by: sortBy,
      capacity:
        capacity !== "all" && !Number.isNaN(parsedCap) ? parsedCap : undefined,
      tx_id:
        txInput.trim() !== "" && !Number.isNaN(parsedTx) ? parsedTx : undefined,
      limit,
      offset,
    };
  }, [actionFilter, splitFilter, sortBy, capacity, txInput, limit, offset]);

  const casesQuery = useInvestigationCases(caseParams, ready);
  const detailQuery = useInvestigationCaseDetail(selectedCaseId, ready);
  const historyQuery = useInvestigationHistory(true);

  const runMutation = useRunPrioritisation();
  const fbMutation = useSubmitFeedback();

  // Pivot ranking evaluation by K for Recharts comparison
  const rankingChartData = useMemo(() => {
    const rows = report?.ranking_evaluation?.rows ?? [];
    const byK = new Map<number, Record<string, number>>();
    for (const r of rows) {
      const entry = byK.get(r.k) ?? { k: r.k };
      entry[`prec_${r.ranker}`] = r.precision_at_k;
      entry[`ndcg_${r.ranker}`] = r.ndcg_at_k;
      byK.set(r.k, entry);
    }
    return Array.from(byK.values()).sort((a, b) => a.k - b.k);
  }, [report]);

  const handleSubmitFeedback = () => {
    if (!detailQuery.data) return;
    fbMutation.mutate(
      {
        case_id: detailQuery.data.case_id,
        tx_id: detailQuery.data.tx_id,
        disposition,
        confidence,
        analyst_id: analystId,
        notes,
        is_validated: isValidated,
        provenance: isValidated
          ? "simulated_corroborated_investigator_ui"
          : "simulated_tentative_investigator_ui",
      },
      {
        onSuccess: () => setNotes(""),
      }
    );
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Scale className="h-5 w-5 text-indigo-600" />
            <h1 className="text-xl font-semibold text-slate-900">
              Evidence-Aware Investigation Prioritisation Queue
            </h1>
            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase text-indigo-800">
              Decision-Support Only
            </span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Ranks cases under limited review capacity by combining fraud risk,
            evidence reliability, and evidence-improvement potential without
            fabricating financial exposure.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => runMutation.mutate()}
            disabled={runMutation.isPending || !status?.inputs_ready}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50"
          >
            {runMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {ready ? "Recompute Queue" : "Build Investigation Queue"}
          </button>

          <button
            type="button"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              casesQuery.refetch();
              historyQuery.refetch();
            }}
            className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Explicit Ethical Decision-Support & Exposure Disclosures */}
      <div className="space-y-2">
        <div className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50/70 px-4 py-3 text-xs text-rose-950">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{status?.decision_support_disclaimer}</span>
        </div>
        <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-xs text-slate-700">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
          <span>{status?.exposure_note}</span>
        </div>
      </div>

      {!ready && !statusQuery.isLoading && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-sm">
          <AlertTriangle className="h-5 w-5 text-amber-500" />
          <span>
            Phase 11 investigation queue has not been generated yet. Click{" "}
            <strong>Build Investigation Queue</strong> above or run{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">
              scripts/run_phase11_investigations.py
            </code>
            .
          </span>
        </div>
      )}

      {ready && report && (
        <>
          {/* Ranking Evaluation & Validated Feedback Charts */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Ranking Quality Across Capacity K (Evidence-Aware vs Risk-Only)
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Precision@K on held-out test cases across review capacities 25 –
                500.
              </p>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rankingChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="k" fontSize={11} />
                    <YAxis fontSize={11} />
                    <Tooltip
                      formatter={(val: number) => val.toFixed(4)}
                      labelFormatter={(k) => `Capacity K = ${k}`}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line
                      type="monotone"
                      dataKey="prec_evidence_aware_priority"
                      name="Evidence-Aware Priority"
                      stroke="#4f46e5"
                      strokeWidth={2.5}
                    />
                    <Line
                      type="monotone"
                      dataKey="prec_fraud_score_only"
                      name="Fraud-Score-Only"
                      stroke="#dc2626"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="prec_random_capacity"
                      name="Random"
                      stroke="#64748b"
                      strokeWidth={1.8}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900">
                Controlled Validated-Feedback Model Update Experiment
              </h2>
              <p className="mb-3 mt-1 text-xs text-slate-500">
                Uses ONLY validated investigator feedback ({report.feedback_experiment.validated_feedback_accepted}{" "}
                accepted, {report.feedback_experiment.unvalidated_or_deferred_excluded}{" "}
                unvalidated/deferred excluded).
              </p>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Condition</th>
                      <th className="px-3 py-2 font-medium">Records</th>
                      <th className="px-3 py-2 font-medium">PR-AUC</th>
                      <th className="px-3 py-2 font-medium">P@100</th>
                      <th className="px-3 py-2 font-medium">Brier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.feedback_experiment.results.map((r) => (
                      <tr key={r.condition_key}>
                        <td className="px-3 py-2 font-medium text-slate-800">
                          {r.label}
                        </td>
                        <td className="px-3 py-2">{r.feedback_records_used}</td>
                        <td className="px-3 py-2 font-semibold text-indigo-700">
                          {r.test_pr_auc}
                        </td>
                        <td className="px-3 py-2">{r.precision_at_100}</td>
                        <td className="px-3 py-2">{r.test_brier}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Interactive Case Queue + Case Detail & Feedback Drawer */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Prioritised Case Queue
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Displays Risk (p), Reliability (R), Completeness, and
                transparent Priority Rationale separately.
              </p>

              {/* Sorting, Capacity & Filter Bar */}
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <select
                  value={sortBy}
                  onChange={(e) => {
                    setSortBy(
                      e.target.value as InvestigationCasesQuery["sort_by"]
                    );
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="priority_score">Sort: Evidence-Aware Priority</option>
                  <option value="fraud_probability">Sort: Fraud Risk Only</option>
                  <option value="lowest_reliability">Sort: Lowest Reliability</option>
                  <option value="improvement_potential">Sort: Improvable Evidence</option>
                </select>

                <select
                  value={actionFilter}
                  onChange={(e) => {
                    setActionFilter(e.target.value);
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="all">All Triage Actions</option>
                  <option value="analyst_review_well_evidenced">
                    Well-Evidenced Review
                  </option>
                  <option value="acquire_evidence_before_escalation">
                    Acquire Evidence First
                  </option>
                  <option value="cautious_review_sparse_context">
                    Cautious Review (Sparse)
                  </option>
                </select>

                <select
                  value={capacity}
                  onChange={(e) => {
                    setCapacity(e.target.value);
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
                >
                  <option value="25">Capacity: Top 25</option>
                  <option value="50">Capacity: Top 50</option>
                  <option value="100">Capacity: Top 100</option>
                  <option value="250">Capacity: Top 250</option>
                  <option value="all">Full Queue</option>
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
                  className="ml-auto w-28 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-700"
                />
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Rank</th>
                      <th className="px-3 py-2 font-medium">Case / Tx</th>
                      <th className="px-3 py-2 font-medium">Priority</th>
                      <th className="px-3 py-2 font-medium">Risk p</th>
                      <th className="px-3 py-2 font-medium">Reliability R</th>
                      <th className="px-3 py-2 font-medium">Completeness</th>
                      <th className="px-3 py-2 font-medium">Recommended Triage</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {casesQuery.isLoading ? (
                      <tr>
                        <td
                          colSpan={7}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          Loading prioritised queue...
                        </td>
                      </tr>
                    ) : (casesQuery.data?.items ?? []).length === 0 ? (
                      <tr>
                        <td
                          colSpan={7}
                          className="px-3 py-8 text-center text-slate-500"
                        >
                          No cases match selected filters.
                        </td>
                      </tr>
                    ) : (
                      casesQuery.data!.items.map((c) => {
                        const aMeta = ACTION_BADGE[c.recommended_action] ?? {
                          label: c.recommended_action,
                          cls: "bg-slate-100 text-slate-700 border-slate-200",
                        };
                        return (
                          <tr
                            key={c.case_id}
                            onClick={() => setSelectedCaseId(c.case_id)}
                            className={`cursor-pointer transition hover:bg-indigo-50/50 ${
                              selectedCaseId === c.case_id ? "bg-indigo-50" : ""
                            }`}
                          >
                            <td className="px-3 py-2 font-semibold text-slate-700">
                              #{c.priority_rank}
                            </td>
                            <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                              {c.tx_id} (t{c.timestep})
                            </td>
                            <td className="px-3 py-2 font-bold text-indigo-700">
                              {(c.priority_score * 100).toFixed(1)}
                            </td>
                            <td className="px-3 py-2 font-semibold text-rose-700">
                              {(c.fraud_probability * 100).toFixed(1)}%
                            </td>
                            <td className="px-3 py-2 font-semibold text-slate-800">
                              {(c.evidence_reliability_score * 100).toFixed(0)}%
                            </td>
                            <td className="px-3 py-2">
                              {(c.evidence_completeness * 100).toFixed(0)}%
                            </td>
                            <td className="px-3 py-2">
                              <span
                                className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${aMeta.cls}`}
                              >
                                {aMeta.label}
                              </span>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>

              {casesQuery.data && (
                <div className="mt-4 flex items-center justify-between text-xs text-slate-500">
                  <span>
                    Showing{" "}
                    {Math.min(
                      casesQuery.data.total_matching,
                      offset + 1
                    ).toLocaleString()}
                    –
                    {Math.min(
                      casesQuery.data.total_matching,
                      offset + limit
                    ).toLocaleString()}{" "}
                    of {casesQuery.data.total_matching.toLocaleString()}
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
                      disabled={offset + limit >= casesQuery.data.total_matching}
                      onClick={() => setOffset(offset + limit)}
                      className="rounded border border-slate-300 px-2.5 py-1 hover:bg-slate-50 disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Case Detail & Hypothetical Investigator Feedback */}
            <div className="space-y-6">
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="flex items-center gap-2">
                  <ClipboardCheck className="h-4 w-4 text-indigo-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    Case Detail & Simulated Feedback
                  </h2>
                </div>

                {!selectedCaseId ? (
                  <div className="mt-4 rounded-lg border border-dashed border-slate-300 p-5 text-center text-xs text-slate-500">
                    Select any case row to inspect priority rationale and log
                    hypothetical investigator feedback.
                  </div>
                ) : detailQuery.isLoading ? (
                  <div className="mt-6 flex items-center justify-center py-8 text-xs text-slate-500">
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    Loading case detail...
                  </div>
                ) : detailQuery.data ? (
                  <div className="mt-4 space-y-4 text-xs">
                    <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                      <span className="font-mono text-sm font-bold text-slate-900">
                        {detailQuery.data.case_id} (Rank #
                        {detailQuery.data.priority_rank})
                      </span>
                      <span className="font-semibold text-indigo-700">
                        Priority {(detailQuery.data.priority_score * 100).toFixed(1)}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-center">
                      <div className="rounded bg-rose-50 p-2">
                        <div className="text-[10px] text-rose-700">
                          Fraud Risk (Not Proof)
                        </div>
                        <div className="font-bold text-rose-900">
                          {(detailQuery.data.fraud_probability * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="rounded bg-indigo-50 p-2">
                        <div className="text-[10px] text-indigo-700">
                          Evidence Reliability
                        </div>
                        <div className="font-bold text-indigo-900">
                          {(
                            detailQuery.data.evidence_reliability_score * 100
                          ).toFixed(0)}
                          %
                        </div>
                      </div>
                      <div className="rounded bg-slate-50 p-2">
                        <div className="text-[10px] text-slate-500">
                          Completeness
                        </div>
                        <div className="font-semibold text-slate-800">
                          {(detailQuery.data.evidence_completeness * 100).toFixed(
                            0
                          )}
                          %
                        </div>
                      </div>
                      <div className="rounded bg-slate-50 p-2">
                        <div className="text-[10px] text-slate-500">
                          Acq Improvement Potential
                        </div>
                        <div className="font-semibold text-slate-800">
                          {(
                            detailQuery.data.evidence_improvement_potential *
                            100
                          ).toFixed(0)}
                          %
                        </div>
                      </div>
                    </div>

                    <div className="rounded-lg bg-slate-50 p-3 text-slate-700">
                      <div className="font-semibold text-slate-900">
                        Priority Rationale
                      </div>
                      <p className="mt-1 leading-relaxed">
                        {detailQuery.data.priority_reason}
                      </p>
                    </div>

                    {/* Hypothetical Feedback Form */}
                    <div className="space-y-2 border-t border-slate-100 pt-3">
                      <div className="font-semibold text-slate-900">
                        Record Hypothetical Investigator Decision
                      </div>
                      <select
                        value={disposition}
                        onChange={(e) =>
                          setDisposition(
                            e.target.value as typeof disposition
                          )
                        }
                        className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
                      >
                        <option value="needs_more_evidence">
                          Needs More Evidence
                        </option>
                        <option value="insufficient_evidence_defer">
                          Insufficient Evidence — Defer
                        </option>
                        <option value="confirmed_suspicious_pattern">
                          Confirmed Suspicious Pattern (Simulated)
                        </option>
                        <option value="false_positive_benign">
                          False Positive / Benign (Simulated)
                        </option>
                      </select>

                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={analystId}
                          onChange={(e) => setAnalystId(e.target.value)}
                          placeholder="Analyst ID"
                          className="w-1/2 rounded-lg border border-slate-300 px-2.5 py-1.5"
                        />
                        <input
                          type="number"
                          min="0"
                          max="1"
                          step="0.05"
                          value={confidence}
                          onChange={(e) =>
                            setConfidence(Number(e.target.value))
                          }
                          className="w-1/2 rounded-lg border border-slate-300 px-2.5 py-1.5"
                        />
                      </div>

                      <textarea
                        rows={2}
                        placeholder="Review notes (saved with provenance & timestamp)..."
                        value={notes}
                        onChange={(e) => setNotes(e.target.value)}
                        className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
                      />

                      <label className="flex items-center gap-1.5 text-slate-700">
                        <input
                          type="checkbox"
                          checked={isValidated}
                          onChange={(e) => setIsValidated(e.target.checked)}
                        />
                        Mark as Validated Corroboration (eligible for model
                        updates)
                      </label>

                      <button
                        type="button"
                        onClick={handleSubmitFeedback}
                        disabled={fbMutation.isPending}
                        className="w-full rounded-lg bg-indigo-600 py-2 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                      >
                        {fbMutation.isPending
                          ? "Saving..."
                          : "Save Hypothetical Feedback"}
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>

              {/* Persisted Investigation History */}
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="flex items-center gap-2">
                  <History className="h-4 w-4 text-indigo-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    Persisted Investigation History
                  </h2>
                </div>
                <div className="mt-3 space-y-2 text-xs">
                  {(historyQuery.data?.items ?? []).length === 0 ? (
                    <div className="rounded border border-dashed border-slate-300 p-4 text-center text-slate-500">
                      No feedback records logged yet.
                    </div>
                  ) : (
                    historyQuery.data!.items.slice(0, 8).map((fb) => (
                      <div
                        key={fb.feedback_id}
                        className="rounded border border-slate-200 bg-slate-50 p-2.5"
                      >
                        <div className="flex items-center justify-between font-semibold text-slate-800">
                          <span className="font-mono">{fb.case_id}</span>
                          {fb.is_validated ? (
                            <span className="inline-flex items-center gap-1 text-emerald-700">
                              <CheckCircle2 className="h-3 w-3" /> Validated
                            </span>
                          ) : (
                            <span className="text-amber-700">Tentative</span>
                          )}
                        </div>
                        <div className="mt-0.5 text-[11px] text-slate-600">
                          {fb.disposition} · {fb.analyst_id}
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
