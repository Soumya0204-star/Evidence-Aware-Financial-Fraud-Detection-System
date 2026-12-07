import { useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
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
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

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
  useBaselineEvaluation,
  useBaselinePredictions,
  useBaselineStatus,
  usePredictSingleTransaction,
  useTrainBaselines,
} from "@/hooks/useBaselines";
import type { ModelEvaluationEntry } from "@/types/models";

const MODEL_COLORS: Record<string, string> = {
  logistic_regression: "#2563eb",
  random_forest: "#059669",
  xgboost: "#dc2626",
};

function interpolatePrPrecision(
  curve: Array<{ recall: number; precision: number }>,
  targetRecall: number
): number | null {
  if (!curve.length) return null;
  let closest = curve[0];
  let bestDist = Math.abs(curve[0].recall - targetRecall);
  for (const pt of curve) {
    const dist = Math.abs(pt.recall - targetRecall);
    if (dist < bestDist) {
      bestDist = dist;
      closest = pt;
    }
  }
  return Number(closest.precision.toFixed(4));
}

function buildSharedPrData(models: ModelEvaluationEntry[]) {
  const grid = Array.from({ length: 41 }, (_, i) => Number((i * 0.025).toFixed(3)));
  return grid.map((recallVal) => {
    const row: Record<string, number | null> = { recall: recallVal };
    for (const model of models) {
      row[model.model_key] = interpolatePrPrecision(
        model.curves.pr_curve,
        recallVal
      );
    }
    return row;
  });
}

export function ModelEvaluationPage() {
  const statusQuery = useBaselineStatus();
  const evalQuery = useBaselineEvaluation(
    Boolean(statusQuery.data?.baselines_ready)
  );
  const trainMutation = useTrainBaselines();
  const predictMutation = usePredictSingleTransaction();

  const [selectedModel, setSelectedModel] = useState<string>("xgboost");
  const [trueLabelFilter, setTrueLabelFilter] = useState<string>("");
  const [predLabelFilter, setPredLabelFilter] = useState<string>("");
  const [txFilterInput, setTxFilterInput] = useState<string>("");
  const [offset, setOffset] = useState(0);
  const [scoreTxInput, setScoreTxInput] = useState<string>("");
  const limit = 15;

  const parsedFilterTxId =
    txFilterInput.trim() !== "" && !Number.isNaN(Number(txFilterInput))
      ? Number(txFilterInput)
      : undefined;

  const predsQuery = useBaselinePredictions(
    {
      model_key: selectedModel,
      true_label: trueLabelFilter || undefined,
      predicted_label: predLabelFilter || undefined,
      tx_id: parsedFilterTxId,
      limit,
      offset,
    },
    Boolean(statusQuery.data?.baselines_ready)
  );

  const status = statusQuery.data;
  const report = evalQuery.data?.report ?? null;

  const metricBarData = useMemo(() => {
    if (!report) return [];
    const metrics = [
      { key: "pr_auc", label: "PR-AUC" },
      { key: "roc_auc", label: "ROC-AUC" },
      { key: "f1", label: "F1" },
      { key: "precision", label: "Precision" },
      { key: "recall", label: "Recall" },
    ] as const;

    return metrics.map((m) => {
      const entry: Record<string, string | number> = { metric: m.label };
      for (const model of report.models) {
        entry[model.model_key] = model.test_metrics[m.key];
      }
      return entry;
    });
  }, [report]);

  const sharedPrData = useMemo(
    () => (report ? buildSharedPrData(report.models) : []),
    [report]
  );

  const handleScoreSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = Number(scoreTxInput.trim());
    if (!Number.isNaN(parsed) && parsed > 0) {
      predictMutation.mutate(parsed);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">
            Conventional ML Baselines &amp; Model Evaluation
          </h2>
          <p className="text-sm text-muted-foreground">
            Chronological train/val tuning and held-out test evaluation for Logistic Regression, Random Forest, and XGBoost.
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
            disabled={!status?.phase1_ready || trainMutation.isPending}
          >
            <Play className="h-4 w-4" />
            <span>
              {trainMutation.isPending
                ? "Training & Evaluating..."
                : status?.baselines_ready
                  ? "Retrain Baselines"
                  : "Train & Evaluate Baselines"}
            </span>
          </Button>
        </div>
      </div>

      {trainMutation.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="pt-5 text-sm text-destructive">
            {trainMutation.error instanceof Error
              ? trainMutation.error.message
              : "Baseline training failed."}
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

      {status && !status.baselines_ready && (
        <Card className="border-blue-200 bg-blue-50/60">
          <CardContent className="flex items-start gap-3 pt-5 text-sm text-blue-950">
            <BarChart3 className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
            <div>
              {status.phase1_ready
                ? "Click Train & Evaluate Baselines above (or run scripts/run_phase3_baselines.py) to train Logistic Regression, Random Forest, and XGBoost on the chronological Elliptic splits."
                : "Phase 1 processed data is required before training baseline models."}
            </div>
          </CardContent>
        </Card>
      )}

      {report && (
        <>
          <Card className="border-amber-300 bg-amber-50/70">
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center gap-2 text-base text-amber-950">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
                <span>Why Accuracy Alone Is Insufficient for Fraud Detection</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm text-amber-900">
              <p>{report.accuracy_insufficiency.summary}</p>
              <div className="flex flex-wrap gap-2 text-xs">
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Test Labeled Rows:{" "}
                  {report.accuracy_insufficiency.test_labeled_total.toLocaleString()}
                </Badge>
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Illicit Rate:{" "}
                  {(report.accuracy_insufficiency.test_illicit_rate * 100).toFixed(2)}%
                </Badge>
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Trivial All-Licit Accuracy:{" "}
                  {(report.accuracy_insufficiency.trivial_all_licit_accuracy * 100).toFixed(2)}%
                  (0.00% Fraud Recall)
                </Badge>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">
                Held-Out Test Model Comparison (Val-Tuned Hyperparameters &amp; Thresholds)
              </CardTitle>
              <CardDescription>
                Train t{report.split_metadata.train_timestep_range[0]}–t
                {report.split_metadata.train_timestep_range[1]} (
                {report.split_metadata.train_labeled_rows.toLocaleString()} labeled) •
                Val t{report.split_metadata.val_timestep_range[0]}–t
                {report.split_metadata.val_timestep_range[1]} (
                {report.split_metadata.val_labeled_rows.toLocaleString()} labeled) •
                Test t{report.split_metadata.test_timestep_range[0]}–t
                {report.split_metadata.test_timestep_range[1]} (
                {report.split_metadata.test_labeled_rows.toLocaleString()} labeled)
              </CardDescription>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b uppercase text-muted-foreground">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Val PR-AUC</th>
                    <th className="py-2 pr-3">Thr (Val)</th>
                    <th className="py-2 pr-3">Test Precision</th>
                    <th className="py-2 pr-3">Test Recall</th>
                    <th className="py-2 pr-3">Test F1</th>
                    <th className="py-2 pr-3">Test PR-AUC</th>
                    <th className="py-2 pr-3">Test ROC-AUC</th>
                    <th className="py-2 pr-3">Accuracy</th>
                    <th className="py-2 pr-3">Train (s)</th>
                    <th className="py-2">Size (KB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {report.models.map((m) => (
                    <tr key={m.model_key} className="hover:bg-muted/40">
                      <td className="py-2.5 pr-3 font-semibold">
                        {m.display_name}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.validation_metrics.pr_auc.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.selected_threshold.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.test_metrics.precision.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.test_metrics.recall.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono font-semibold">
                        {m.test_metrics.f1.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono font-semibold text-primary">
                        {m.test_metrics.pr_auc.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.test_metrics.roc_auc.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-muted-foreground">
                        {m.test_metrics.accuracy.toFixed(4)}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {m.resource_usage.tuning_and_training_seconds.toFixed(2)}
                      </td>
                      <td className="py-2.5 font-mono">
                        {m.resource_usage.artifact_size_kb ?? "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Model Metric Comparison (Held-Out Test)
                </CardTitle>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metricBarData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="metric" />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Legend />
                    {report.models.map((m) => (
                      <Bar
                        key={m.model_key}
                        dataKey={m.model_key}
                        name={m.display_name}
                        fill={MODEL_COLORS[m.model_key] ?? "#475569"}
                        radius={[3, 3, 0, 0]}
                      />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Held-Out Test Precision-Recall Curves
                </CardTitle>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={sharedPrData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="recall" type="number" domain={[0, 1]} />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Legend />
                    {report.models.map((m) => (
                      <Line
                        key={m.model_key}
                        type="monotone"
                        dataKey={m.model_key}
                        name={`${m.display_name} (${m.test_metrics.pr_auc.toFixed(3)})`}
                        stroke={MODEL_COLORS[m.model_key] ?? "#475569"}
                        dot={false}
                        strokeWidth={2}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 md:grid-cols-3">
            {report.models.map((m) => {
              const cm = m.test_metrics.confusion_matrix;
              return (
                <Card key={m.model_key}>
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">{m.display_name}</CardTitle>
                    <CardDescription className="text-xs">
                      Confusion Matrix (Threshold {m.selected_threshold})
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="grid grid-cols-2 gap-2 text-center text-xs">
                    <div className="rounded border bg-emerald-50 p-3">
                      <div className="text-muted-foreground">TN (Licit OK)</div>
                      <div className="mt-1 text-lg font-bold text-emerald-800">
                        {cm.tn.toLocaleString()}
                      </div>
                    </div>
                    <div className="rounded border bg-amber-50 p-3">
                      <div className="text-muted-foreground">FP (False Alarm)</div>
                      <div className="mt-1 text-lg font-bold text-amber-800">
                        {cm.fp.toLocaleString()}
                      </div>
                    </div>
                    <div className="rounded border bg-red-50 p-3">
                      <div className="text-muted-foreground">FN (Missed Fraud)</div>
                      <div className="mt-1 text-lg font-bold text-red-800">
                        {cm.fn.toLocaleString()}
                      </div>
                    </div>
                    <div className="rounded border bg-blue-50 p-3">
                      <div className="text-muted-foreground">TP (Fraud Caught)</div>
                      <div className="mt-1 text-lg font-bold text-blue-800">
                        {cm.tp.toLocaleString()}
                      </div>
                    </div>
                  </CardContent>
                </Card>
              );
            })}
          </div>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Cpu className="h-4 w-4 text-primary" />
                <span>On-Demand Transaction Risk Scorer</span>
              </CardTitle>
              <CardDescription>
                Score any transaction ID from the processed Elliptic dataset across all three saved baseline models.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <form onSubmit={handleScoreSubmit} className="flex flex-wrap gap-3">
                <input
                  type="text"
                  value={scoreTxInput}
                  onChange={(e) => setScoreTxInput(e.target.value)}
                  placeholder="Enter transaction tx_id..."
                  className="h-9 w-64 rounded-md border bg-background px-3 text-sm"
                />
                <Button type="submit" disabled={predictMutation.isPending}>
                  <ShieldAlert className="h-4 w-4" />
                  <span>
                    {predictMutation.isPending ? "Scoring..." : "Score Transaction"}
                  </span>
                </Button>
              </form>

              {predictMutation.isError && (
                <div className="rounded border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
                  {predictMutation.error instanceof Error
                    ? predictMutation.error.message
                    : "Transaction scoring failed."}
                </div>
              )}

              {predictMutation.data && (
                <div className="space-y-2 rounded-md border bg-muted/20 p-4 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono font-semibold">
                      tx_id: {predictMutation.data.tx_id}
                    </span>
                    <Badge variant="outline">
                      t{predictMutation.data.timestep} ({predictMutation.data.split})
                    </Badge>
                    <Badge variant="secondary">
                      True label: {predictMutation.data.true_label}
                    </Badge>
                  </div>
                  <div className="grid gap-2 pt-2 sm:grid-cols-3">
                    {predictMutation.data.predictions.map((p) => (
                      <div key={p.model_key} className="rounded border bg-card p-3">
                        <div className="font-semibold">{p.display_name}</div>
                        <div className="mt-1 flex items-center justify-between">
                          <span className="font-mono text-sm font-bold">
                            {(p.fraud_probability * 100).toFixed(2)}%
                          </span>
                          <Badge
                            variant={
                              p.predicted_label === "illicit"
                                ? "destructive"
                                : "default"
                            }
                          >
                            {p.predicted_label}
                          </Badge>
                        </div>
                        <div className="mt-1 text-[11px] text-muted-foreground">
                          Threshold: {p.threshold}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Search className="h-4 w-4 text-primary" />
                <span>Held-Out Test Predictions Explorer</span>
              </CardTitle>
              <CardDescription>
                Inspect saved test-window predictions sorted by highest fraud probability.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-4">
                <select
                  value={selectedModel}
                  onChange={(e) => {
                    setSelectedModel(e.target.value);
                    setOffset(0);
                  }}
                  aria-label="Select model"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="xgboost">XGBoost</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="logistic_regression">Logistic Regression</option>
                </select>
                <select
                  value={trueLabelFilter}
                  onChange={(e) => {
                    setTrueLabelFilter(e.target.value);
                    setOffset(0);
                  }}
                  aria-label="Filter true label"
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
                  aria-label="Filter predicted label"
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                >
                  <option value="">All predictions</option>
                  <option value="illicit">Predicted illicit</option>
                  <option value="licit">Predicted licit</option>
                </select>
                <input
                  type="text"
                  value={txFilterInput}
                  onChange={(e) => {
                    setTxFilterInput(e.target.value);
                    setOffset(0);
                  }}
                  placeholder="Filter tx_id..."
                  className="h-9 rounded-md border bg-background px-3 text-sm"
                />
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b uppercase text-muted-foreground">
                      <th className="py-2 pr-4">tx_id</th>
                      <th className="py-2 pr-4">Timestep</th>
                      <th className="py-2 pr-4">True Label</th>
                      <th className="py-2 pr-4">Fraud Probability</th>
                      <th className="py-2">Predicted</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {(predsQuery.data?.items ?? []).map((item) => (
                      <tr key={item.tx_id}>
                        <td className="py-2 pr-4 font-mono">{item.tx_id}</td>
                        <td className="py-2 pr-4">{item.timestep}</td>
                        <td className="py-2 pr-4">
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
                        <td className="py-2 pr-4 font-mono">
                          {(item.fraud_probability * 100).toFixed(2)}%
                        </td>
                        <td className="py-2">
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
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {predsQuery.data && (
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>
                    Showing {predsQuery.data.items.length} of{" "}
                    {predsQuery.data.total_matching.toLocaleString()} test
                    records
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
