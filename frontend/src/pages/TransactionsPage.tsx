import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpDown,
  ClipboardList,
  Compass,
  ExternalLink,
  Loader2,
  Network,
  Search,
  ShieldAlert,
  Snowflake,
} from "lucide-react";
import { Link } from "react-router-dom";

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
import { useDatasetStatus, useTransactions } from "@/hooks/useDataset";
import { useTransactionDossier } from "@/hooks/useSystemHealth";

type TxSortField = "tx_id" | "timestep" | "split" | "label";

export function TransactionsPage() {
  const statusQuery = useDatasetStatus();
  const ready = Boolean(statusQuery.data?.processed_available);

  const [txIdInput, setTxIdInput] = useState("");
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [labelFilter, setLabelFilter] = useState<string>("");
  const [timestepInput, setTimestepInput] = useState("");
  const [sortField, setSortField] = useState<TxSortField>("timestep");
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [offset, setOffset] = useState(0);
  const [selectedTxId, setSelectedTxId] = useState<number | null>(null);
  const limit = 20;

  const parsedTxId =
    txIdInput.trim() !== "" && !Number.isNaN(Number(txIdInput))
      ? Number(txIdInput)
      : undefined;
  const parsedTimestep =
    timestepInput.trim() !== "" && !Number.isNaN(Number(timestepInput))
      ? Number(timestepInput)
      : undefined;

  const txQuery = useTransactions(
    {
      tx_id: parsedTxId,
      split: splitFilter || undefined,
      label: labelFilter || undefined,
      timestep: parsedTimestep,
      limit,
      offset,
    },
    ready
  );

  const activeTxId =
    selectedTxId ??
    (txQuery.data?.items?.length ? txQuery.data.items[0].tx_id : null);

  const dossierQuery = useTransactionDossier(activeTxId);
  const dossier = dossierQuery.data;

  const sortedItems = useMemo(() => {
    const items = [...(txQuery.data?.items ?? [])];
    items.sort((a, b) => {
      const av = a[sortField];
      const bv = b[sortField];
      if (typeof av === "number" && typeof bv === "number") {
        return sortAsc ? av - bv : bv - av;
      }
      return sortAsc
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
    return items;
  }, [txQuery.data, sortField, sortAsc]);

  const toggleSort = (field: TxSortField) => {
    if (sortField === field) {
      setSortAsc((prev) => !prev);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-2xl font-semibold tracking-tight">
              Transaction Investigation Workbench
            </h2>
            <DataOriginBadge kind="actual_dataset" />
          </div>
          <p className="text-sm text-muted-foreground">
            Search cleaned transactions and inspect a unified dossier combining actual Elliptic features with backend GNN scores, simulated evidence reliability, cold-start context, and investigation priority.
          </p>
        </div>

        <Link to="/dataset-management">
          <Button type="button" variant="outline">
            <span>Open Dataset Management</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </Button>
        </Link>
      </div>

      {statusQuery.isSuccess && !ready && (
        <Card className="border-amber-300 bg-amber-50">
          <CardContent className="flex items-center justify-between gap-3 pt-5 text-sm text-amber-900">
            <span className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>
                Processed dataset artifacts are not ready yet. Run ingestion on the Dataset Management page first.
              </span>
            </span>
            <Link to="/dataset-management">
              <Button size="sm" variant="outline">
                Go to Dataset Management
              </Button>
            </Link>
          </CardContent>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Search className="h-4 w-4 text-primary" />
              <span>Transaction Directory</span>
            </CardTitle>
            <CardDescription>
              Filter across chronological splits and click any row to inspect its cross-phase investigation dossier.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-2.5 sm:grid-cols-4">
              <input
                type="text"
                value={txIdInput}
                onChange={(e) => {
                  const val = e.target.value;
                  setTxIdInput(val);
                  setOffset(0);
                  const numeric = Number(val.trim());
                  if (val.trim() !== "" && !Number.isNaN(numeric) && numeric > 0) {
                    setSelectedTxId(numeric);
                  }
                }}
                placeholder="Exact tx_id..."
                aria-label="Filter by transaction ID"
                className="h-9 rounded-md border bg-background px-3 text-sm"
              />
              <select
                value={splitFilter}
                onChange={(e) => {
                  setSplitFilter(e.target.value);
                  setOffset(0);
                }}
                aria-label="Filter by split"
                className="h-9 rounded-md border bg-background px-3 text-sm"
              >
                <option value="">All splits</option>
                <option value="train">train</option>
                <option value="val">val</option>
                <option value="test">test</option>
              </select>
              <select
                value={labelFilter}
                onChange={(e) => {
                  setLabelFilter(e.target.value);
                  setOffset(0);
                }}
                aria-label="Filter by label"
                className="h-9 rounded-md border bg-background px-3 text-sm"
              >
                <option value="">All labels</option>
                <option value="illicit">illicit</option>
                <option value="licit">licit</option>
                <option value="unknown">unknown</option>
              </select>
              <input
                type="text"
                value={timestepInput}
                onChange={(e) => {
                  setTimestepInput(e.target.value);
                  setOffset(0);
                }}
                placeholder="Timestep (1-49)"
                aria-label="Filter by timestep"
                className="h-9 rounded-md border bg-background px-3 text-sm"
              />
            </div>

            {txQuery.isLoading ? (
              <div className="flex items-center gap-2 py-8 text-sm text-muted-foreground">
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Loading transactions from FastAPI...</span>
              </div>
            ) : txQuery.isError ? (
              <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
                Unable to query transactions from FastAPI backend.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b uppercase text-muted-foreground">
                      <th className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => toggleSort("tx_id")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          <span>tx_id</span>
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => toggleSort("timestep")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          <span>Timestep</span>
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => toggleSort("split")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          <span>Split</span>
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => toggleSort("label")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          <span>Label</span>
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="py-2">Sample Features</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {sortedItems.map((tx) => {
                      const isSelected = activeTxId === tx.tx_id;
                      return (
                        <tr
                          key={tx.tx_id}
                          onClick={() => setSelectedTxId(tx.tx_id)}
                          className={`cursor-pointer transition-colors hover:bg-muted/50 ${
                            isSelected ? "bg-blue-50/70" : ""
                          }`}
                        >
                          <td className="py-2 pr-3 font-mono font-medium">
                            {tx.tx_id}
                          </td>
                          <td className="py-2 pr-3">t{tx.timestep}</td>
                          <td className="py-2 pr-3">
                            <Badge variant="outline">{tx.split}</Badge>
                          </td>
                          <td className="py-2 pr-3">
                            <Badge
                              variant={
                                tx.label === "illicit"
                                  ? "destructive"
                                  : tx.label === "licit"
                                    ? "default"
                                    : "secondary"
                              }
                            >
                              {tx.label}
                            </Badge>
                          </td>
                          <td className="py-2 font-mono text-[11px] text-muted-foreground">
                            {Object.entries(tx.sample_features)
                              .slice(0, 2)
                              .map(([k, v]) => `${k}=${v}`)
                              .join("  ")}
                          </td>
                        </tr>
                      );
                    })}
                    {sortedItems.length === 0 && (
                      <tr>
                        <td
                          colSpan={5}
                          className="py-6 text-center text-muted-foreground"
                        >
                          No transactions matched the current filter criteria.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {txQuery.data && (
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>
                  Showing {txQuery.data.items.length} of{" "}
                  {txQuery.data.total_matching.toLocaleString()} matching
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
                    disabled={offset + limit >= txQuery.data.total_matching}
                    onClick={() => setOffset(offset + limit)}
                  >
                    Next
                  </Button>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle className="flex items-center justify-between gap-2 text-base">
              <span>Transaction Investigation Dossier</span>
              {activeTxId && (
                <Badge variant="outline" className="font-mono">
                  tx_id={activeTxId}
                </Badge>
              )}
            </CardTitle>
            <CardDescription>
              Backend-aggregated risk score, evidence reliability, cold-start tier, and priority guidance kept explicitly separated.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {dossierQuery.isLoading ? (
              <div className="flex items-center gap-2 py-8 text-sm text-muted-foreground">
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Aggregating cross-phase dossier...</span>
              </div>
            ) : dossierQuery.isError ? (
              <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
                {dossierQuery.error instanceof Error
                  ? dossierQuery.error.message
                  : "Transaction dossier lookup failed."}
              </div>
            ) : dossier?.record ? (
              <>
                <div className="rounded-md border bg-muted/20 p-3 text-xs">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="font-semibold text-foreground">
                      Dataset Attributes
                    </span>
                    <DataOriginBadge kind="actual_dataset" />
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <span className="text-muted-foreground">Timestep:</span>{" "}
                      <strong>t{dossier.record.timestep}</strong>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Split:</span>{" "}
                      <strong>{dossier.record.split}</strong>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Label:</span>{" "}
                      <strong>{dossier.record.label}</strong>
                    </div>
                  </div>
                </div>

                <div className="rounded-md border p-3 text-xs">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="flex items-center gap-1.5 font-semibold text-foreground">
                      <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />
                      <span>Model Fraud Risk (Separate from Reliability)</span>
                    </span>
                    <DataOriginBadge kind="model_prediction" />
                  </div>
                  {dossier.gnn_predictions.length > 0 ? (
                    <div className="space-y-1.5">
                      {dossier.gnn_predictions.map((pred) => (
                        <div
                          key={pred.model_key}
                          className="flex items-center justify-between rounded bg-muted/30 px-2.5 py-1.5"
                        >
                          <span className="font-medium">
                            {pred.display_name}
                          </span>
                          <span className="font-mono">
                            p={(pred.fraud_probability * 100).toFixed(2)}% (
                            {pred.predicted_label})
                          </span>
                        </div>
                      ))}
                      {dossier.baseline_predictions.slice(0, 2).map((pred) => (
                        <div
                          key={pred.model_key}
                          className="flex items-center justify-between rounded bg-muted/20 px-2.5 py-1 text-muted-foreground"
                        >
                          <span>{pred.display_name} (Tabular)</span>
                          <span className="font-mono">
                            p={(pred.fraud_probability * 100).toFixed(2)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-muted-foreground">
                      GNN predictions not yet generated.
                    </p>
                  )}
                </div>

                <div className="rounded-md border p-3 text-xs">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="flex items-center gap-1.5 font-semibold text-foreground">
                      <Compass className="h-3.5 w-3.5 text-amber-600" />
                      <span>Evidence Reliability &amp; Coverage</span>
                    </span>
                    <DataOriginBadge kind="simulated" />
                  </div>
                  {dossier.reliability ? (
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <span className="text-muted-foreground">
                          Reliability:
                        </span>{" "}
                        <strong>
                          {Number(
                            dossier.reliability.composite_reliability ?? 0
                          ).toFixed(4)}
                        </strong>{" "}
                        ({String(dossier.reliability.reliability_tier ?? "—")})
                      </div>
                      <div>
                        <span className="text-muted-foreground">Coverage:</span>{" "}
                        <strong>
                          {Number(
                            dossier.reliability.evidence_coverage ?? 0
                          ).toFixed(4)}
                        </strong>
                      </div>
                      <div>
                        <span className="text-muted-foreground">
                          Stability:
                        </span>{" "}
                        <strong>
                          {Number(
                            dossier.reliability.prediction_stability ?? 0
                          ).toFixed(4)}
                        </strong>
                      </div>
                      <div>
                        <span className="text-muted-foreground">Quadrant:</span>{" "}
                        <strong>
                          {String(dossier.reliability.quadrant ?? "—")}
                        </strong>
                      </div>
                    </div>
                  ) : (
                    <p className="text-muted-foreground">
                      Phase 7 reliability assessment not run yet.
                    </p>
                  )}
                </div>

                {dossier.cold_start_drift && (
                  <div className="rounded-md border p-3 text-xs">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="flex items-center gap-1.5 font-semibold text-foreground">
                        <Snowflake className="h-3.5 w-3.5 text-sky-600" />
                        <span>Cold-Start History Context</span>
                      </span>
                      <Badge variant="outline">
                        {String(dossier.cold_start_drift.history_tier ?? "—")}
                      </Badge>
                    </div>
                    <p className="text-muted-foreground">
                      Status:{" "}
                      <strong className="text-foreground">
                        {String(
                          dossier.cold_start_drift.assessment_status ?? "—"
                        )}
                      </strong>{" "}
                      • Observed degree:{" "}
                      {String(dossier.cold_start_drift.observed_degree ?? "—")}
                    </p>
                  </div>
                )}

                {dossier.investigation_case && (
                  <div className="rounded-md border border-blue-200 bg-blue-50/40 p-3 text-xs">
                    <div className="mb-1 flex items-center justify-between">
                      <span className="flex items-center gap-1.5 font-semibold text-blue-950">
                        <ClipboardList className="h-3.5 w-3.5 text-blue-700" />
                        <span>Investigation Priority Summary</span>
                      </span>
                      <Badge variant="outline">
                        Score{" "}
                        {Number(
                          dossier.investigation_case.priority_score ?? 0
                        ).toFixed(3)}
                      </Badge>
                    </div>
                    <p className="text-blue-900">
                      {String(dossier.investigation_case.priority_reason ?? "")}
                    </p>
                  </div>
                )}

                <div className="flex flex-wrap gap-2 pt-1">
                  <Link to="/graph-explorer">
                    <Button type="button" size="sm" variant="outline">
                      <Network className="h-3.5 w-3.5" />
                      <span>Graph Explorer</span>
                    </Button>
                  </Link>
                  <Link to="/fraud-detection">
                    <Button type="button" size="sm" variant="outline">
                      <ShieldAlert className="h-3.5 w-3.5" />
                      <span>Fraud Detection</span>
                    </Button>
                  </Link>
                  <Link to="/investigation-queue">
                    <Button type="button" size="sm" variant="outline">
                      <ClipboardList className="h-3.5 w-3.5" />
                      <span>Investigation Queue</span>
                    </Button>
                  </Link>
                </div>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">
                Select or enter a transaction ID to view its unified investigation dossier.
              </p>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
