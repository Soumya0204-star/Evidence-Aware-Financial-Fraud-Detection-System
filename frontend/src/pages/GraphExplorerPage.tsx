import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  GitFork,
  Layers,
  Network,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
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
  CytoscapeCanvas,
  type CytoscapeLayoutName,
} from "@/components/graph/CytoscapeCanvas";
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
  useBuildGraph,
  useGraphStatistics,
  useGraphStatus,
  useNeighborhood,
  useSampleSeedNodes,
  useTimestepSnapshot,
} from "@/hooks/useGraph";
import type { GraphEdgeData, GraphNodeData } from "@/types/graph";

export function GraphExplorerPage() {
  const statusQuery = useGraphStatus();
  const statsQuery = useGraphStatistics(Boolean(statusQuery.data?.graph_ready));
  const seedsQuery = useSampleSeedNodes(Boolean(statusQuery.data?.graph_ready));
  const buildMutation = useBuildGraph();

  const [mode, setMode] = useState<"neighborhood" | "snapshot">("neighborhood");
  const [txIdInput, setTxIdInput] = useState("");
  const [activeTxId, setActiveTxId] = useState<number | null>(null);
  const [hops, setHops] = useState(2);
  const [maxNodes, setMaxNodes] = useState(80);
  const [maxTimestepInput, setMaxTimestepInput] = useState("");
  const [snapshotTimestep, setSnapshotTimestep] = useState(1);
  const [layoutName, setLayoutName] = useState<CytoscapeLayoutName>("cose");

  const [selectedNode, setSelectedNode] = useState<GraphNodeData | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdgeData | null>(null);

  // Auto-select the first returned seed transaction once graph seeds load
  useEffect(() => {
    if (
      activeTxId === null &&
      seedsQuery.data?.available &&
      seedsQuery.data.seeds.length > 0
    ) {
      const firstSeed = seedsQuery.data.seeds[0].tx_id;
      setActiveTxId(firstSeed);
      setTxIdInput(String(firstSeed));
    }
  }, [activeTxId, seedsQuery.data]);

  const parsedMaxTimestep =
    maxTimestepInput.trim() !== "" && !Number.isNaN(Number(maxTimestepInput))
      ? Number(maxTimestepInput)
      : undefined;

  const neighborhoodQuery = useNeighborhood(
    mode === "neighborhood" && activeTxId !== null && statusQuery.data?.graph_ready
      ? {
          txId: activeTxId,
          hops,
          maxNodes,
          maxTimestep: parsedMaxTimestep,
        }
      : null
  );

  const snapshotQuery = useTimestepSnapshot(
    snapshotTimestep,
    maxNodes,
    mode === "snapshot" && Boolean(statusQuery.data?.graph_ready)
  );

  const activeSubgraph =
    mode === "neighborhood" ? neighborhoodQuery.data : snapshotQuery.data;
  const activeQueryError =
    mode === "neighborhood" ? neighborhoodQuery.error : snapshotQuery.error;
  const isFetchingSubgraph =
    mode === "neighborhood"
      ? neighborhoodQuery.isFetching
      : snapshotQuery.isFetching;

  const status = statusQuery.data;
  const stats = statsQuery.data?.statistics ?? null;
  const globalStats = stats?.global_statistics ?? null;

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = Number(txIdInput.trim());
    if (!Number.isNaN(parsed) && parsed > 0) {
      setSelectedNode(null);
      setSelectedEdge(null);
      setActiveTxId(parsed);
      setMode("neighborhood");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">
            Temporal Transaction Graph Explorer
          </h2>
          <p className="text-sm text-muted-foreground">
            NetworkX &amp; PyTorch Geometric temporal snapshots served via FastAPI and visualized with Cytoscape.js.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              statusQuery.refetch();
              statsQuery.refetch();
              seedsQuery.refetch();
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
            onClick={() => buildMutation.mutate()}
            disabled={!status?.phase1_ready || buildMutation.isPending}
          >
            <Play className="h-4 w-4" />
            <span>
              {buildMutation.isPending
                ? "Building Temporal Graphs..."
                : status?.graph_ready
                  ? "Rebuild Graphs"
                  : "Build Temporal Graphs"}
            </span>
          </Button>
        </div>
      </div>

      {buildMutation.isError && (
        <Card className="border-destructive/40 bg-destructive/5">
          <CardContent className="pt-5 text-sm text-destructive">
            {buildMutation.error instanceof Error
              ? buildMutation.error.message
              : "Graph build failed."}
          </CardContent>
        </Card>
      )}

      {buildMutation.isSuccess && (
        <Card className="border-emerald-300 bg-emerald-50/70">
          <CardContent className="flex items-center gap-2 pt-5 text-sm text-emerald-800">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>
              {buildMutation.data.message} ({buildMutation.data.snapshot_count}{" "}
              chronological PyG snapshots generated)
            </span>
          </CardContent>
        </Card>
      )}

      {status && !status.phase1_ready && (
        <Card className="border-amber-300 bg-amber-50">
          <CardContent className="flex items-start gap-3 pt-5 text-sm text-amber-900">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <strong>Phase 1 processed files required.</strong> Run Phase 1
              ingestion on the Transactions page (or via{" "}
              <code>scripts/run_phase1_pipeline.py</code>) before constructing
              temporal graphs.
            </div>
          </CardContent>
        </Card>
      )}

      {status && status.phase1_ready && !status.graph_ready && (
        <Card className="border-blue-200 bg-blue-50/60">
          <CardContent className="flex items-start gap-3 pt-5 text-sm text-blue-950">
            <Network className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
            <div>
              Phase 1 data is ready. Click{" "}
              <strong>Build Temporal Graphs</strong> above (or run{" "}
              <code>scripts/run_phase2_graph_builder.py</code>) to generate the
              NetworkX index, 49 PyTorch Geometric snapshots, and graph metrics.
            </div>
          </CardContent>
        </Card>
      )}

      {status?.graph_ready && globalStats && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Transaction Nodes
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {globalStats.node_count.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {stats?.temporal_growth.length ?? 0} chronological PyG snapshots
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Directed Payment Edges
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {globalStats.edge_count.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Density: {globalStats.density.toExponential(2)}
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Connected Components (WCC)
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {globalStats.connected_components.weakly_connected_count.toLocaleString()}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Largest WCC:{" "}
                  {globalStats.connected_components.largest_wcc_size.toLocaleString()}{" "}
                  nodes
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="text-xs font-medium uppercase text-muted-foreground">
                  Total Degree (Mean / Max)
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {globalStats.degree_distribution.total_degree.mean} /{" "}
                  {globalStats.degree_distribution.total_degree.max}
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  Isolated nodes: {globalStats.isolated_nodes.toLocaleString()}
                </p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <GitFork className="h-4 w-4 text-primary" />
                    <span>Interactive Cytoscape.js Subgraph Explorer</span>
                  </CardTitle>
                  <CardDescription>
                    Inspect transaction-to-transaction neighborhoods or chronological timestep snapshots from FastAPI.
                  </CardDescription>
                </div>

                <div className="flex items-center gap-2">
                  <Button
                    type="button"
                    size="sm"
                    variant={mode === "neighborhood" ? "default" : "outline"}
                    onClick={() => setMode("neighborhood")}
                  >
                    K-Hop Neighborhood
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant={mode === "snapshot" ? "default" : "outline"}
                    onClick={() => setMode("snapshot")}
                  >
                    Timestep Snapshot
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {mode === "neighborhood" ? (
                <div className="space-y-3">
                  <form
                    onSubmit={handleSearchSubmit}
                    className="grid gap-3 sm:grid-cols-6"
                  >
                    <input
                      type="text"
                      value={txIdInput}
                      onChange={(e) => setTxIdInput(e.target.value)}
                      placeholder="Transaction tx_id..."
                      className="h-9 rounded-md border bg-background px-3 text-sm sm:col-span-2"
                    />
                    <select
                      value={hops}
                      onChange={(e) => setHops(Number(e.target.value))}
                      aria-label="Hops"
                      className="h-9 rounded-md border bg-background px-3 text-sm"
                    >
                      <option value={1}>1-hop</option>
                      <option value={2}>2-hop</option>
                      <option value={3}>3-hop</option>
                    </select>
                    <select
                      value={maxNodes}
                      onChange={(e) => setMaxNodes(Number(e.target.value))}
                      aria-label="Max nodes"
                      className="h-9 rounded-md border bg-background px-3 text-sm"
                    >
                      <option value={40}>Max 40 nodes</option>
                      <option value={80}>Max 80 nodes</option>
                      <option value={150}>Max 150 nodes</option>
                    </select>
                    <input
                      type="text"
                      value={maxTimestepInput}
                      onChange={(e) => setMaxTimestepInput(e.target.value)}
                      placeholder="Cutoff t (optional)"
                      className="h-9 rounded-md border bg-background px-3 text-sm"
                    />
                    <Button type="submit" disabled={isFetchingSubgraph}>
                      <Search className="h-4 w-4" />
                      <span>Explore</span>
                    </Button>
                  </form>

                  {seedsQuery.data?.available &&
                    seedsQuery.data.seeds.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 text-xs">
                        <span className="font-medium text-muted-foreground">
                          Sample seeds:
                        </span>
                        {seedsQuery.data.seeds.slice(0, 9).map((seed) => (
                          <button
                            key={seed.tx_id}
                            type="button"
                            onClick={() => {
                              setSelectedNode(null);
                              setSelectedEdge(null);
                              setTxIdInput(String(seed.tx_id));
                              setActiveTxId(seed.tx_id);
                            }}
                            className="inline-flex items-center gap-1 rounded border bg-muted/40 px-2 py-0.5 font-mono hover:bg-accent"
                          >
                            <span
                              className={`h-2 w-2 rounded-full ${
                                seed.label === "illicit"
                                  ? "bg-red-600"
                                  : seed.label === "licit"
                                    ? "bg-blue-600"
                                    : "bg-slate-400"
                              }`}
                            />
                            <span>{seed.tx_id}</span>
                            <span className="text-muted-foreground">
                              (t{seed.timestep}, d={seed.total_degree})
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                </div>
              ) : (
                <div className="grid gap-3 sm:grid-cols-4">
                  <div className="sm:col-span-2 flex items-center gap-3">
                    <label
                      htmlFor="snapshot-ts"
                      className="text-xs font-medium text-muted-foreground whitespace-nowrap"
                    >
                      Timestep (1–49): <strong>t{snapshotTimestep}</strong>
                    </label>
                    <input
                      id="snapshot-ts"
                      type="range"
                      min={1}
                      max={49}
                      value={snapshotTimestep}
                      onChange={(e) => {
                        setSelectedNode(null);
                        setSelectedEdge(null);
                        setSnapshotTimestep(Number(e.target.value));
                      }}
                      className="w-full"
                    />
                  </div>
                  <select
                    value={maxNodes}
                    onChange={(e) => setMaxNodes(Number(e.target.value))}
                    aria-label="Max snapshot nodes"
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                  >
                    <option value={60}>Sample 60 nodes</option>
                    <option value={120}>Sample 120 nodes</option>
                    <option value={200}>Sample 200 nodes</option>
                  </select>
                  <select
                    value={layoutName}
                    onChange={(e) =>
                      setLayoutName(e.target.value as CytoscapeLayoutName)
                    }
                    aria-label="Graph layout"
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                  >
                    <option value="cose">Force-Directed (COSE)</option>
                    <option value="breadthfirst">Breadthfirst</option>
                    <option value="circle">Circle</option>
                    <option value="grid">Grid</option>
                  </select>
                </div>
              )}

              {mode === "neighborhood" && (
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                  <div className="flex items-center gap-2">
                    <span>Layout:</span>
                    <select
                      value={layoutName}
                      onChange={(e) =>
                        setLayoutName(e.target.value as CytoscapeLayoutName)
                      }
                      aria-label="Neighborhood layout"
                      className="h-7 rounded border bg-background px-2 text-xs text-foreground"
                    >
                      <option value="cose">Force-Directed (COSE)</option>
                      <option value="breadthfirst">Breadthfirst</option>
                      <option value="circle">Circle</option>
                      <option value="grid">Grid</option>
                    </select>
                  </div>

                  {activeSubgraph && (
                    <span>
                      Showing{" "}
                      <strong>{activeSubgraph.node_count}</strong> nodes and{" "}
                      <strong>{activeSubgraph.edge_count}</strong> edges
                      {activeSubgraph.truncated ? " (bounded by max_nodes)" : ""}
                    </span>
                  )}
                </div>
              )}

              {activeQueryError && (
                <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
                  {activeQueryError instanceof Error
                    ? activeQueryError.message
                    : "Failed to load subgraph from FastAPI."}
                </div>
              )}

              <div className="grid gap-4 lg:grid-cols-3">
                <div className="lg:col-span-2">
                  {activeSubgraph ? (
                    <CytoscapeCanvas
                      nodes={activeSubgraph.nodes}
                      edges={activeSubgraph.edges}
                      layoutName={layoutName}
                      onSelectNode={setSelectedNode}
                      onSelectEdge={setSelectedEdge}
                    />
                  ) : (
                    <div className="flex h-[460px] items-center justify-center rounded-md border bg-muted/20 text-sm text-muted-foreground">
                      {isFetchingSubgraph
                        ? "Loading subgraph from FastAPI..."
                        : "Enter a transaction ID or select a seed node to explore."}
                    </div>
                  )}
                </div>

                <Card className="h-fit">
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Node / Edge Inspector
                    </CardTitle>
                    <CardDescription className="text-xs">
                      Click any node or directed edge in the canvas.
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-3 text-xs">
                    {selectedNode ? (
                      <div className="space-y-2.5">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-sm font-semibold">
                            tx_id: {selectedNode.tx_id}
                          </span>
                          <Badge
                            variant={
                              selectedNode.label === "illicit"
                                ? "destructive"
                                : selectedNode.label === "licit"
                                  ? "default"
                                  : "secondary"
                            }
                          >
                            {selectedNode.label}
                          </Badge>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="rounded border bg-muted/20 p-2">
                            Timestep: <strong>{selectedNode.timestep}</strong>
                          </div>
                          <div className="rounded border bg-muted/20 p-2">
                            Split: <strong>{selectedNode.split}</strong>
                          </div>
                          <div className="rounded border bg-muted/20 p-2">
                            In-Degree: <strong>{selectedNode.in_degree}</strong>
                          </div>
                          <div className="rounded border bg-muted/20 p-2">
                            Out-Degree:{" "}
                            <strong>{selectedNode.out_degree}</strong>
                          </div>
                        </div>
                        <Button
                          type="button"
                          size="sm"
                          className="w-full"
                          onClick={() => {
                            setTxIdInput(String(selectedNode.tx_id));
                            setActiveTxId(selectedNode.tx_id);
                            setMode("neighborhood");
                          }}
                        >
                          Center Neighborhood Here
                        </Button>
                      </div>
                    ) : selectedEdge ? (
                      <div className="space-y-2">
                        <div className="font-mono text-sm font-semibold">
                          {selectedEdge.source} → {selectedEdge.target}
                        </div>
                        <div className="rounded border bg-muted/20 p-2">
                          Relationship: <strong>transaction_flow</strong>
                        </div>
                        <div className="rounded border bg-muted/20 p-2">
                          Effective Timestep:{" "}
                          <strong>{selectedEdge.effective_timestep}</strong>
                        </div>
                        <div className="rounded border bg-muted/20 p-2">
                          Cross-Timestep:{" "}
                          <strong>
                            {selectedEdge.is_cross_timestep ? "Yes" : "No"}
                          </strong>
                        </div>
                      </div>
                    ) : (
                      <p className="text-muted-foreground">
                        No element selected. Click a transaction node or payment
                        edge to inspect its provenance-free base attributes.
                      </p>
                    )}

                    {mode === "snapshot" &&
                      activeSubgraph?.snapshot_summary && (
                        <div className="mt-4 space-y-1.5 border-t pt-3">
                          <div className="font-semibold">
                            Snapshot t{activeSubgraph.snapshot_summary.timestep}{" "}
                            ({activeSubgraph.snapshot_summary.split})
                          </div>
                          <div className="text-muted-foreground">
                            Nodes:{" "}
                            {activeSubgraph.snapshot_summary.snapshot_nodes.toLocaleString()}{" "}
                            | Edges:{" "}
                            {activeSubgraph.snapshot_summary.snapshot_edges.toLocaleString()}
                          </div>
                          <div className="text-muted-foreground">
                            WCC:{" "}
                            {
                              activeSubgraph.snapshot_summary
                                .snapshot_wcc_count
                            }{" "}
                            | Density:{" "}
                            {activeSubgraph.snapshot_summary.snapshot_density}
                          </div>
                        </div>
                      )}
                  </CardContent>
                </Card>
              </div>
            </CardContent>
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Cumulative Temporal Graph Growth (t1–t49)
                </CardTitle>
                <CardDescription>
                  Nodes and directed edges accumulated across chronological
                  snapshots without future leakage.
                </CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={stats?.temporal_growth ?? []}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="timestep" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="cumulative_nodes"
                      name="Cumulative Nodes"
                      stroke="#2563eb"
                      dot={false}
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="cumulative_edges"
                      name="Cumulative Edges"
                      stroke="#059669"
                      dot={false}
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Transaction Total-Degree Distribution
                </CardTitle>
                <CardDescription>
                  In-degree + out-degree buckets across all{" "}
                  {globalStats.node_count.toLocaleString()} transactions.
                </CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={
                      globalStats.degree_distribution.total_degree_buckets
                    }
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.35} />
                    <XAxis dataKey="bucket" />
                    <YAxis />
                    <Tooltip />
                    <Bar
                      dataKey="count"
                      name="Nodes"
                      fill="#3b82f6"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <Layers className="h-4 w-4 text-primary" />
                  <span>Split-Bounded Graph Comparison</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b uppercase text-muted-foreground">
                      <th className="py-2 pr-3">Graph Partition</th>
                      <th className="py-2 pr-3">Nodes</th>
                      <th className="py-2 pr-3">Edges</th>
                      <th className="py-2 pr-3">WCCs</th>
                      <th className="py-2">Density</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {Object.entries(stats?.split_statistics ?? {}).map(
                      ([key, val]) => (
                        <tr key={key}>
                          <td className="py-2 pr-3 font-mono font-medium">
                            {key}
                          </td>
                          <td className="py-2 pr-3">
                            {val.node_count.toLocaleString()}
                          </td>
                          <td className="py-2 pr-3">
                            {val.edge_count.toLocaleString()}
                          </td>
                          <td className="py-2 pr-3">
                            {val.connected_components.weakly_connected_count.toLocaleString()}
                          </td>
                          <td className="py-2">{val.density.toExponential(2)}</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <ShieldCheck className="h-4 w-4 text-emerald-600" />
                  <span>Authoritative Elliptic Graph Schema</span>
                </CardTitle>
                <CardDescription>
                  No account, merchant, or device nodes invented.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  <Badge variant="success">
                    Node Type: {status.schema.node_types.join(", ")}
                  </Badge>
                  <Badge variant="secondary">
                    Edge Type: {status.schema.edge_types.join(", ")}
                  </Badge>
                </div>
                <div className="space-y-2">
                  {status.schema.unsupported_entities.map((item) => (
                    <div
                      key={item.entity}
                      className="rounded border bg-muted/20 p-2"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">{item.entity}</span>
                        <Badge variant="outline">{item.status}</Badge>
                      </div>
                      <p className="mt-0.5 text-muted-foreground">
                        {item.reason}
                      </p>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
