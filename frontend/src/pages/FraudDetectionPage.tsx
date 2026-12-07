import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  GitBranch,
  Info,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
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

import { ExplanationGraphCanvas } from "@/components/graph/ExplanationGraphCanvas";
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
  useGNNEvaluation,
  useGNNPredictions,
  useGNNStatus,
  useNeighborhoodExplanation,
  useTrainGNNs,
  useTransactionPrediction,
} from "@/hooks/useGnn";
import type { ExplanationNode } from "@/types/gnn";

export function FraudDetectionPage() {
  const statusQuery = useGNNStatus();
  const evalQuery = useGNNEvaluation(Boolean(statusQuery.data?.gnn_ready));
  const trainMutation = useTrainGNNs();

  const [selectedModel, setSelectedModel] = useState<"gat" | "graphsage">("gat");
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [trueLabelFilter, setTrueLabelFilter] = useState<string>("");
  const [predLabelFilter, setPredLabelFilter] = useState<string>("");
  const [offset, setOffset] = useState(0);
  const limit = 15;

  const predsQuery = useGNNPredictions(
    {
      model_key: selectedModel,
      split: splitFilter || undefined,
      true_label: trueLabelFilter || undefined,
      predicted_label: predLabelFilter || undefined,
      limit,
      offset,
    },
    Boolean(statusQuery.data?.gnn_ready)
  );

  const [txInput, setTxInput] = useState("");
  const [activeTxId, setActiveTxId] = useState<number | null>(null);
  const [selectedExplainNode, setSelectedExplainNode] =
    useState<ExplanationNode | null>(null);

  useEffect(() => {
    if (
      activeTxId === null &&
      predsQuery.data?.available &&
      predsQuery.data.items.length > 0
    ) {
      const firstId = predsQuery.data.items[0].tx_id;
      setActiveTxId(firstId);
      setTxInput(String(firstId));
    }
  }, [activeTxId, predsQuery.data]);

  const txPredictionQuery = useTransactionPrediction(
    activeTxId,
    Boolean(statusQuery.data?.gnn_ready)
  );
  const explainQuery = useNeighborhoodExplanation(
    activeTxId,
    selectedModel,
    Boolean(statusQuery.data?.gnn_ready)
  );

  const status = statusQuery.data;
  const report = evalQuery.data?.report ?? null;

  const handleAnalyzeSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = Number(txInput.trim());
    if (!Number.isNaN(parsed) && parsed > 0) {
      setSelectedExplainNode(null);
      setActiveTxId(parsed);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">
            GNN Fraud Detection (GraphSAGE &amp; GAT)
          </h2>
          <p className="text-sm text-muted-foreground">
            PyTorch Geometric message-passing models trained chronologically, compared against tabular baselines, with neighborhood visual explanations.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              statusQuery.refetch();
              evalQuery.refetch();
            }}
            disabled={statusQuery.isFetching}
          >
            <RefreshCw
              className={`h-4 w-4 ${statusQuery.isFetching ? "animate-spin" : ""}`}
            />
            <span>Refresh</span>
          </Button>
          <Button
            type="button"
            onClick={() => trainMutation.mutate()}
            disabled={!status?.phase2_ready || trainMutation.isPending}
          >
            <Play className="h-4 w-4" />
            <span>
              {trainMutation.isPending
                ? "Training GraphSAGE & GAT..."
                : status?.gnn_ready
                  ? "Retrain GNN Models"
                  : "Train & Evaluate GNNs"}
            </span>
          </Button>
        </div>
      </div>

      {trainMutation.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="pt-5 text-sm text-destructive">
            {trainMutation.error instanceof Error
              ? trainMutation.error.message
              : "GNN training failed."}
          </CardContent>
        </Card>
      )}

      {trainMutation.isSuccess && (
        <Card className="border-emerald-300 bg-emerald-50/70">
          <CardContent className="flex items-center gap-2 pt-5 text-sm text-emerald-800">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{trainMutation.data.message}</span>
          </CardContent>
        </Card>
      )}

      {status && !status.gnn_ready && (
        <Card className="border-blue-200 bg-blue-50/60">
          <CardContent className="flex items-start gap-3 pt-5 text-sm text-blue-950">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
            <div>
              {status.phase2_ready
                ? "Click Train & Evaluate GNNs above (or run scripts/run_phase4_gnn.py) to train GraphSAGE and GAT on the PyG split graphs."
                : "Phase 2 PyTorch Geometric split graphs are required first. Build graphs on the Graph Explorer page."}
            </div>
          </CardContent>
        </Card>
      )}

      {status?.gnn_ready && (
        <>
          <Card>
            <CardHeader>
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Search className="h-4 w-4 text-primary" />
                    <span>Transaction-Level Fraud Risk &amp; Neighborhood Explanation</span>
                  </CardTitle>
                  <CardDescription>
                    Inspect a transaction&apos;s fraud score separately from evidence reliability, with neighborhood message-passing explanation.
                  </CardDescription>
                </div>

                <form onSubmit={handleAnalyzeSubmit} className="flex flex-wrap gap-2">
                  <input
                    type="text"
                    value={txInput}
                    onChange={(e) => setTxInput(e.target.value)}
                    placeholder="Transaction tx_id..."
                    className="h-9 w-48 rounded-md border bg-background px-3 text-sm"
                  />
                  <select
                    value={selectedModel}
                    onChange={(e) =>
                      setSelectedModel(e.target.value as "gat" | "graphsage")
                    }
                    aria-label="Explanation GNN model"
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                  >
                    <option value="gat">GAT (Attention)</option>
                    <option value="graphsage">GraphSAGE (Gradient)</option>
                  </select>
                  <Button type="submit">Inspect</Button>
                </form>
              </div>
            </CardHeader>
            <CardContent className="space-y-5">
              {txPredictionQuery.isError && (
                <div className="rounded border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
                  {txPredictionQuery.error instanceof Error
                    ? txPredictionQuery.error.message
                    : "Could not score transaction."}
                </div>
              )}

              {txPredictionQuery.data && (
                <div className="grid gap-4 lg:grid-cols-3">
                  <div className="rounded-md border p-4 space-y-3 lg:col-span-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-sm font-semibold">
                          tx_id: {txPredictionQuery.data.tx_id}
                        </span>
                        <Badge variant="outline">
                          t{txPredictionQuery.data.timestep} ({txPredictionQuery.data.split})
                        </Badge>
                      </div>
                      <Badge
                        variant={
                          txPredictionQuery.data.true_label === "illicit"
                            ? "destructive"
                            : txPredictionQuery.data.true_label === "licit"
                              ? "default"
                              : "secondary"
                        }
                      >
                        Ground Truth: {txPredictionQuery.data.true_label}
                      </Badge>
                    </div>

                    <div className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                      Fraud Probability Predictions (Model Risk Scores Only)
                    </div>
                    <div className="grid gap-2 sm:grid-cols-2">
                      {txPredictionQuery.data.gnn_predictions.map((p) => (
                        <div
                          key={p.model_key}
                          className="rounded border bg-purple-50/50 p-3 text-xs"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold">{p.display_name}</span>
                            <Badge
                              variant={
                                p.predicted_label === "illicit"
                                  ? "destructive"
                                  : "outline"
                              }
                            >
                              {p.predicted_label}
                            </Badge>
                          </div>
                          <div className="mt-1 font-mono text-lg font-bold text-foreground">
                            {(p.fraud_probability * 100).toFixed(2)}%
                          </div>
                          <div className="text-[11px] text-muted-foreground">
                            GNN • Threshold: {p.threshold}
                          </div>
                        </div>
                      ))}
                    </div>

                    {txPredictionQuery.data.baseline_predictions.length > 0 && (
                      <div className="grid gap-2 pt-1 sm:grid-cols-3">
                        {txPredictionQuery.data.baseline_predictions.map((p) => (
                          <div
                            key={p.model_key}
                            className="rounded border bg-muted/20 p-2.5 text-xs"
                          >
                            <div className="font-medium">{p.display_name}</div>
                            <div className="mt-1 flex items-center justify-between">
                              <span className="font-mono font-semibold">
                                {(p.fraud_probability * 100).toFixed(2)}%
                              </span>
                              <Badge variant="outline">{p.predicted_label}</Badge>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rounded-md border border-amber-300 bg-amber-50/70 p-4 space-y-2.5">
                    <div className="flex items-center gap-2 text-sm font-semibold text-amber-950">
                      <AlertCircle className="h-4 w-4 shrink-0 text-amber-700" />
                      <span>Evidence Reliability (Separate Metric)</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-amber-900">Status</span>
                      <Badge variant="warning">
                        {txPredictionQuery.data.evidence_reliability.status}
                      </Badge>
                    </div>
                    <div className="rounded border border-amber-200 bg-white p-2.5 text-xs text-amber-950">
                      Reliability Score:{" "}
                      <strong>Not Yet Computed (Pending Phase 5)</strong>
                    </div>
                    <p className="text-xs leading-relaxed text-amber-900">
                      {txPredictionQuery.data.evidence_reliability.note}
                    </p>
                  </div>
                </div>
              )}

              {explainQuery.data && (
                <div className="grid gap-4 lg:grid-cols-3">
                  <div className="space-y-2 lg:col-span-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold">
                        Neighborhood Explanation:{" "}
                        <span className="text-primary">
                          {explainQuery.data.explanation_method}
                        </span>
                      </span>
                      <span className="text-muted-foreground">
                        {explainQuery.data.nodes.length} nodes •{" "}
                        {explainQuery.data.edges.length} edges
                      </span>
                    </div>
                    <ExplanationGraphCanvas
                      nodes={explainQuery.data.nodes}
                      edges={explainQuery.data.edges}
                      onSelectNode={setSelectedExplainNode}
                    />
                  </div>

                  <div className="space-y-3">
                    <div className="rounded-md border bg-muted/20 p-3 text-xs space-y-2">
                      <div className="flex items-center gap-1.5 font-semibold">
                        <GitBranch className="h-3.5 w-3.5 text-primary" />
                        <span>Top Contributing Neighbors</span>
                      </div>
                      <div className="space-y-1.5 max-h-56 overflow-y-auto">
                        {explainQuery.data.top_contributing_neighbors.map(
                          (nbr) => (
                            <button
                              key={nbr.tx_id}
                              type="button"
                              onClick={() => {
                                setTxInput(String(nbr.tx_id));
                                setActiveTxId(nbr.tx_id);
                              }}
                              className="flex w-full items-center justify-between rounded border bg-card px-2.5 py-1.5 text-left hover:bg-accent"
                            >
                              <div>
                                <div className="font-mono font-medium">
                                  {nbr.tx_id}
                                </div>
                                <div className="text-[11px] text-muted-foreground">
                                  {nbr.label} • p=
                                  {(nbr.fraud_probability * 100).toFixed(1)}%
                                </div>
                              </div>
                              <Badge variant="outline">
                                w={nbr.importance_score.toFixed(2)}
                              </Badge>
                            </button>
                          )
                        )}
                        {explainQuery.data.top_contributing_neighbors.length ===
                          0 && (
                          <div className="text-muted-foreground">
                            No neighbors found within causal boundary.
                          </div>
                        )}
                      </div>
                    </div>

                    {selectedExplainNode && (
                      <div className="rounded-md border p-3 text-xs space-y-1.5">
                        <div className="font-mono font-semibold">
                          Selected: {selectedExplainNode.tx_id}
                        </div>
                        <div>Label: {selectedExplainNode.label}</div>
                        <div>
                          Fraud Prob:{" "}
                          {(selectedExplainNode.fraud_probability * 100).toFixed(
                            2
                          )}
                          %
                        </div>
                        <div>
                          Importance:{" "}
                          {selectedExplainNode.importance_score.toFixed(4)}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {report && (
            <>
              <Card className="border-purple-200 bg-purple-50/40">
                <CardHeader className="pb-2">
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Info className="h-4 w-4 text-purple-700" />
                    <span>
                      GNN vs. Conventional ML Summary &amp; Message Passing
                    </span>
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-sm text-foreground">
                  <p className="font-medium">{report.comparison_summary}</p>
                  <p className="text-xs text-muted-foreground">
                    {report.message_passing_explanation}
                  </p>
                </CardContent>
              </Card>

              <div className="grid gap-4 lg:grid-cols-2">
                <Card>
                  <CardHeader>
                    <CardTitle className="text-base">
                      Held-Out Test Comparison: GNNs vs. Conventional ML
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b uppercase text-muted-foreground">
                          <th className="py-2 pr-2">Model</th>
                          <th className="py-2 pr-2">Val PR-AUC</th>
                          <th className="py-2 pr-2">Precision</th>
                          <th className="py-2 pr-2">Recall</th>
                          <th className="py-2 pr-2">F1</th>
                          <th className="py-2 pr-2">PR-AUC</th>
                          <th className="py-2">ROC-AUC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y">
                        {report.comparison_table.map((row) => (
                          <tr key={row.model_key} className="hover:bg-muted/40">
                            <td className="py-2 pr-2 font-semibold">
                              {row.display_name}
                            </td>
                            <td className="py-2 pr-2 font-mono">
                              {row.val_pr_auc.toFixed(4)}
                            </td>
                            <td className="py-2 pr-2 font-mono">
                              {row.test_precision.toFixed(4)}
                            </td>
                            <td className="py-2 pr-2 font-mono">
                              {row.test_recall.toFixed(4)}
                            </td>
                            <td className="py-2 pr-2 font-mono font-semibold">
                              {row.test_f1.toFixed(4)}
                            </td>
                            <td className="py-2 pr-2 font-mono font-semibold text-primary">
                              {row.test_pr_auc.toFixed(4)}
                            </td>
                            <td className="py-2 font-mono">
                              {row.test_roc_auc.toFixed(4)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle className="text-base">
                      PR-AUC, ROC-AUC &amp; F1 Across All Models
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={report.comparison_table}>
                        <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                        <XAxis dataKey="display_name" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} />
                        <Tooltip />
                        <Legend />
                        <Bar
                          dataKey="test_pr_auc"
                          name="PR-AUC"
                          fill="#7c3aed"
                          radius={[3, 3, 0, 0]}
                        />
                        <Bar
                          dataKey="test_roc_auc"
                          name="ROC-AUC"
                          fill="#2563eb"
                          radius={[3, 3, 0, 0]}
                        />
                        <Bar
                          dataKey="test_f1"
                          name="F1"
                          fill="#059669"
                          radius={[3, 3, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </div>
            </>
          )}

          <Card>
            <CardHeader>
              <CardTitle className="text-base">
                GNN Transaction Predictions Browser (Click any row to inspect)
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-4">
                <select
                  value={selectedModel}
                  onChange={(e) => {
                    setSelectedModel(e.target.value as "gat" | "graphsage");
                    setOffset(0);
                  }}
                  aria-label="Prediction model"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="gat">GAT</option>
                  <option value="graphsage">GraphSAGE</option>
                </select>
                <select
                  value={splitFilter}
                  onChange={(e) => {
                    setSplitFilter(e.target.value);
                    setOffset(0);
                  }}
                  aria-label="Prediction split"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="test">test (held-out)</option>
                  <option value="val">val</option>
                  <option value="train">train</option>
                </select>
                <select
                  value={trueLabelFilter}
                  onChange={(e) => {
                    setTrueLabelFilter(e.target.value);
                    setOffset(0);
                  }}
                  aria-label="Prediction true label"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="">All true labels</option>
                  <option value="illicit">illicit</option>
                  <option value="licit">licit</option>
                  <option value="unknown">unknown</option>
                </select>
                <select
                  value={predLabelFilter}
                  onChange={(e) => {
                    setPredLabelFilter(e.target.value);
                    setOffset(0);
                  }}
                  aria-label="Prediction output label"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="">All predictions</option>
                  <option value="illicit">Predicted illicit</option>
                  <option value="licit">Predicted licit</option>
                </select>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b uppercase text-muted-foreground">
                      <th className="py-2 pr-3">tx_id</th>
                      <th className="py-2 pr-3">Timestep</th>
                      <th className="py-2 pr-3">True Label</th>
                      <th className="py-2 pr-3">Fraud Probability</th>
                      <th className="py-2 pr-3">Predicted</th>
                      <th className="py-2">Reliability</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {(predsQuery.data?.items ?? []).map((item) => (
                      <tr
                        key={item.tx_id}
                        onClick={() => {
                          setSelectedExplainNode(null);
                          setTxInput(String(item.tx_id));
                          setActiveTxId(item.tx_id);
                        }}
                        className="cursor-pointer hover:bg-muted/50"
                      >
                        <td className="py-2 pr-3 font-mono font-medium text-primary">
                          {item.tx_id}
                        </td>
                        <td className="py-2 pr-3">{item.timestep}</td>
                        <td className="py-2 pr-3">
                          <Badge
                            variant={
                              item.true_label === "illicit"
                                ? "destructive"
                                : item.true_label === "licit"
                                  ? "default"
                                  : "secondary"
                            }
                          >
                            {item.true_label}
                          </Badge>
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {(item.fraud_probability * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3">
                          <Badge
                            variant={
                              item.predicted_label === "illicit"
                                ? "destructive"
                                : "outline"
                            }
                          >
                            {item.predicted_label}
                          </Badge>
                        </td>
                        <td className="py-2 text-muted-foreground">
                          Not assessed (Phase 5)
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {predsQuery.data && (
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>
                    Showing {predsQuery.data.items.length} of{" "}
                    {predsQuery.data.total_matching.toLocaleString()} nodes
                  </span>
                  <div className="flex gap-2">
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={offset === 0}
                      onClick={() => setOffset(Math.max(0, offset - limit))}
                    >
                      Previous
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={offset + limit >= predsQuery.data.total_matching}
                      onClick={() => setOffset(offset + limit)}
                    >
                      Next
                    </Button>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
