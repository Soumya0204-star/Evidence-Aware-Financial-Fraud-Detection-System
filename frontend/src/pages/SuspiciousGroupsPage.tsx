import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Network,
  Play,
  RefreshCw,
  ShieldCheck,
  Users,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { GroupSubgraphCanvas } from "@/components/graph/GroupSubgraphCanvas";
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
  useGroupDetail,
  useGroupReport,
  useGroupsList,
  useGroupsStatus,
  useRunGroupAnalysis,
} from "@/hooks/useGroups";
import type { GroupMember } from "@/types/groups";

export function SuspiciousGroupsPage() {
  const statusQuery = useGroupsStatus();
  const reportQuery = useGroupReport(Boolean(statusQuery.data?.groups_ready));
  const analyzeMutation = useRunGroupAnalysis();

  const [groupType, setGroupType] = useState<"suspicious" | "control" | "all">(
    "suspicious"
  );
  const [splitFilter, setSplitFilter] = useState<string>("");
  const [tierFilter, setTierFilter] = useState<string>("");
  const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null);
  const [selectedMember, setSelectedMember] = useState<GroupMember | null>(
    null
  );

  const listQuery = useGroupsList(
    {
      group_type: groupType,
      split: splitFilter || undefined,
      risk_tier: tierFilter || undefined,
      limit: 30,
      offset: 0,
    },
    Boolean(statusQuery.data?.groups_ready)
  );

  useEffect(() => {
    if (
      listQuery.data?.available &&
      listQuery.data.items.length > 0 &&
      (!selectedGroupId ||
        !listQuery.data.items.some((g) => g.group_id === selectedGroupId))
    ) {
      setSelectedGroupId(listQuery.data.items[0].group_id);
      setSelectedMember(null);
    }
  }, [listQuery.data, selectedGroupId]);

  const detailQuery = useGroupDetail(
    selectedGroupId,
    Boolean(statusQuery.data?.groups_ready)
  );

  const status = statusQuery.data;
  const report = reportQuery.data?.report ?? null;
  const detail = detailQuery.data ?? null;

  const enrichmentChartData = useMemo(() => {
    if (!report) return [];
    const comp = report.evaluation.group_vs_transaction_comparison;
    const ctrlPurity =
      report.evaluation.control_summary.overall_labeled_illicit_purity ?? 0;
    return [
      {
        name: "Background Rate",
        value: Number(
          (comp.background_labeled_illicit_rate * 100).toFixed(2)
        ),
        color: "#94a3b8",
      },
      {
        name: "Control Regions",
        value: Number((ctrlPurity * 100).toFixed(2)),
        color: "#2563eb",
      },
      {
        name: "Tx-Level Flagged",
        value: Number((comp.tx_level_flagged_precision * 100).toFixed(2)),
        color: "#7c3aed",
      },
      {
        name: "Suspicious Groups",
        value: Number(
          ((comp.group_level_labeled_illicit_purity ?? 0) * 100).toFixed(2)
        ),
        color: "#dc2626",
      },
    ];
  }, [report]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">
            Suspicious Group &amp; Fraud-Ring Analysis
          </h2>
          <p className="text-sm text-muted-foreground">
            Localized risk-induced subgraph extraction, structural motif scoring, and control-component comparison.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              statusQuery.refetch();
              reportQuery.refetch();
              listQuery.refetch();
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
            onClick={() => analyzeMutation.mutate()}
            disabled={!status?.inputs_ready || analyzeMutation.isPending}
          >
            <Play className="h-4 w-4" />
            <span>
              {analyzeMutation.isPending
                ? "Analyzing Groups..."
                : status?.groups_ready
                  ? "Re-run Group Analysis"
                  : "Run Group Analysis"}
            </span>
          </Button>
        </div>
      </div>

      {analyzeMutation.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="pt-5 text-sm text-destructive">
            {analyzeMutation.error instanceof Error
              ? analyzeMutation.error.message
              : "Suspicious group analysis failed."}
          </CardContent>
        </Card>
      )}

      {analyzeMutation.isSuccess && (
        <Card className="border-emerald-300 bg-emerald-50/70">
          <CardContent className="flex items-center gap-2 pt-5 text-sm text-emerald-800">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{analyzeMutation.data.message}</span>
          </CardContent>
        </Card>
      )}

      {status && !status.groups_ready && (
        <Card className="border-blue-200 bg-blue-50/60">
          <CardContent className="flex items-start gap-3 pt-5 text-sm text-blue-950">
            <Users className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
            <div>
              {status.inputs_ready
                ? "Click Run Group Analysis above (or run scripts/run_phase5_groups.py) to extract suspicious subgraphs and control connected regions."
                : "Phase 2 NetworkX graph and Phase 4 GNN predictions are required before running group analysis."}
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
                <span>
                  Absence of Ground-Truth Fraud-Ring Labels &amp; Non-Guilt Principle
                </span>
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-amber-900">
              <p>{report.evaluation.dataset_limitation_note}</p>
              <div className="flex flex-wrap gap-2">
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Explicit Ring Labels:{" "}
                  {report.evaluation.explicit_group_labels_available
                    ? "Yes"
                    : "None in Elliptic"}
                </Badge>
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Suspicious Mean Risk:{" "}
                  {report.evaluation.suspicious_summary.mean_group_risk_score.toFixed(
                    3
                  )}
                </Badge>
                <Badge variant="outline" className="border-amber-400 bg-white">
                  Control Mean Risk:{" "}
                  {report.evaluation.control_summary.mean_group_risk_score.toFixed(
                    3
                  )}
                </Badge>
              </div>
            </CardContent>
          </Card>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Suspicious Groups
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {report.evaluation.suspicious_summary.group_count}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {report.evaluation.suspicious_summary.total_member_nodes.toLocaleString()}{" "}
                  member transactions
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Group Labeled Purity
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {(
                    (report.evaluation.suspicious_summary
                      .overall_labeled_illicit_purity ?? 0) * 100
                  ).toFixed(1)}
                  %
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Lift:{" "}
                  {report.evaluation.group_vs_transaction_comparison
                    .group_enrichment_lift_vs_background ?? "—"}
                  x vs. background
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Control Regions Purity
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {(
                    (report.evaluation.control_summary
                      .overall_labeled_illicit_purity ?? 0) * 100
                  ).toFixed(1)}
                  %
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {report.evaluation.control_summary.group_count} benign
                  connected regions
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Unknown Bridges Surfaced
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {report.evaluation.group_vs_transaction_comparison.unknown_nodes_surfaced_in_groups.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Unlabeled transactions inside groups
                </p>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Group-Level vs. Transaction-Level Illicit Purity (%)
                </CardTitle>
                <CardDescription>
                  Comparing labeled illicit purity across background, control regions, tx-level flags, and suspicious groups.
                </CardDescription>
              </CardHeader>
              <CardContent className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={enrichmentChartData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} unit="%" />
                    <Tooltip />
                    <Bar dataKey="value" name="Illicit Purity (%)" radius={[4, 4, 0, 0]}>
                      {enrichmentChartData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <ShieldCheck className="h-4 w-4 text-emerald-600" />
                  <span>Group-Level Evaluation Criteria</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2 text-xs text-muted-foreground">
                <ul className="list-disc pl-4 space-y-2">
                  {report.evaluation.evaluation_criteria.map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <Card className="lg:col-span-1">
              <CardHeader className="pb-3">
                <CardTitle className="text-base">
                  Extracted Connected Regions
                </CardTitle>
                <div className="grid grid-cols-3 gap-2 pt-2">
                  <select
                    value={groupType}
                    onChange={(e) =>
                      setGroupType(
                        e.target.value as "suspicious" | "control" | "all"
                      )
                    }
                    aria-label="Filter group type"
                    className="h-8 rounded border bg-background px-2 text-xs"
                  >
                    <option value="suspicious">Suspicious</option>
                    <option value="control">Control</option>
                    <option value="all">All</option>
                  </select>
                  <select
                    value={splitFilter}
                    onChange={(e) => setSplitFilter(e.target.value)}
                    aria-label="Filter group split"
                    className="h-8 rounded border bg-background px-2 text-xs"
                  >
                    <option value="">All splits</option>
                    <option value="train">train</option>
                    <option value="val">val</option>
                    <option value="test">test</option>
                  </select>
                  <select
                    value={tierFilter}
                    onChange={(e) => setTierFilter(e.target.value)}
                    aria-label="Filter risk tier"
                    className="h-8 rounded border bg-background px-2 text-xs"
                  >
                    <option value="">All tiers</option>
                    <option value="high">high</option>
                    <option value="medium">medium</option>
                    <option value="low">low</option>
                  </select>
                </div>
              </CardHeader>
              <CardContent className="max-h-[540px] space-y-2 overflow-y-auto">
                {(listQuery.data?.items ?? []).map((g) => (
                  <button
                    key={g.group_id}
                    type="button"
                    onClick={() => {
                      setSelectedGroupId(g.group_id);
                      setSelectedMember(null);
                    }}
                    className={`w-full rounded-md border p-3 text-left text-xs transition-colors ${
                      selectedGroupId === g.group_id
                        ? "border-primary bg-primary/5 ring-1 ring-primary"
                        : "bg-card hover:bg-muted/40"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold">
                        {g.group_id}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <Badge
                          variant={
                            g.risk_tier === "high"
                              ? "destructive"
                              : g.risk_tier === "medium"
                                ? "warning"
                                : "secondary"
                          }
                        >
                          risk {g.group_risk_score.toFixed(2)}
                        </Badge>
                      </div>
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-muted-foreground">
                      <span>
                        {g.node_count} nodes • {g.edge_count} edges
                      </span>
                      <span>
                        {g.split} (t{g.timestep_min})
                      </span>
                    </div>
                    <div className="mt-1 text-[11px] text-muted-foreground">
                      HR pairs: {g.features.high_risk_pair_edges} • Longest path:{" "}
                      {g.features.longest_directed_path} • Cycles:{" "}
                      {g.features.cycle_count}
                    </div>
                  </button>
                ))}
                {listQuery.data && listQuery.data.items.length === 0 && (
                  <div className="py-8 text-center text-xs text-muted-foreground">
                    No groups matched the selected filters.
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="lg:col-span-2">
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2 text-base">
                  <Network className="h-4 w-4 text-primary" />
                  <span>
                    {detail
                      ? `Group ${detail.group_id} Subgraph & Structural Evidence`
                      : "Select a Group to Inspect"}
                  </span>
                </CardTitle>
                {detail && (
                  <CardDescription>
                    Type: {detail.group_type} • Risk Score:{" "}
                    {detail.group_risk_score.toFixed(4)} ({detail.risk_tier}) •
                    Known Illicit: {detail.posthoc_evaluation.known_illicit} /{" "}
                    {detail.posthoc_evaluation.known_illicit +
                      detail.posthoc_evaluation.known_licit}{" "}
                    labeled ({detail.posthoc_evaluation.unknown_count} unknown)
                  </CardDescription>
                )}
              </CardHeader>
              <CardContent className="space-y-4">
                {detail && (
                  <>
                    <GroupSubgraphCanvas
                      members={detail.members}
                      edges={detail.edges}
                      onSelectMember={setSelectedMember}
                    />

                    <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                      <div className="rounded border bg-muted/20 p-2">
                        HR Pair Edges:{" "}
                        <strong>
                          {detail.features.high_risk_pair_edges} (
                          {(detail.features.high_risk_pair_ratio * 100).toFixed(
                            0
                          )}
                          %)
                        </strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Longest Path:{" "}
                        <strong>{detail.features.longest_directed_path}</strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Diamond Motifs:{" "}
                        <strong>
                          {detail.features.diamond_parallel_pairs}
                        </strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Cycles:{" "}
                        <strong>
                          {detail.features.cycle_count}{" "}
                          {detail.features.is_dag ? "(DAG)" : "(Cyclic)"}
                        </strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Density:{" "}
                        <strong>{detail.features.subgraph_density}</strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Clustering:{" "}
                        <strong>{detail.features.avg_clustering}</strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Mean GNN Prob:{" "}
                        <strong>
                          {(detail.features.mean_gnn_prob * 100).toFixed(1)}%
                        </strong>
                      </div>
                      <div className="rounded border bg-muted/20 p-2">
                        Reliability:{" "}
                        <strong>Not assessed (Phase 6+)</strong>
                      </div>
                    </div>

                    {selectedMember && (
                      <div className="rounded border border-primary/40 bg-primary/5 p-3 text-xs">
                        <strong>Selected Member:</strong>{" "}
                        <span className="font-mono">
                          {selectedMember.tx_id}
                        </span>{" "}
                        • True Label: {selectedMember.true_label} • GAT:{" "}
                        {(selectedMember.prob_gat * 100).toFixed(1)}% • SAGE:{" "}
                        {(selectedMember.prob_graphsage * 100).toFixed(1)}%
                      </div>
                    )}

                    <div className="max-h-56 overflow-y-auto rounded border">
                      <table className="w-full text-left text-xs">
                        <thead className="sticky top-0 bg-muted/80">
                          <tr className="border-b uppercase text-muted-foreground">
                            <th className="px-3 py-2">tx_id</th>
                            <th className="px-3 py-2">True Label</th>
                            <th className="px-3 py-2">GAT Prob</th>
                            <th className="px-3 py-2">SAGE Prob</th>
                            <th className="px-3 py-2">Role</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y">
                          {detail.members.map((m) => (
                            <tr
                              key={m.tx_id}
                              onClick={() => setSelectedMember(m)}
                              className="cursor-pointer hover:bg-muted/40"
                            >
                              <td className="px-3 py-1.5 font-mono">
                                {m.tx_id}
                              </td>
                              <td className="px-3 py-1.5">
                                <Badge
                                  variant={
                                    m.true_label === "illicit"
                                      ? "destructive"
                                      : m.true_label === "licit"
                                        ? "default"
                                        : "secondary"
                                  }
                                >
                                  {m.true_label}
                                </Badge>
                              </td>
                              <td className="px-3 py-1.5 font-mono">
                                {(m.prob_gat * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-1.5 font-mono">
                                {(m.prob_graphsage * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-1.5">
                                {m.is_high_risk_node
                                  ? "High-Risk Flagged"
                                  : "Bridge / Member"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </>
                )}
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
