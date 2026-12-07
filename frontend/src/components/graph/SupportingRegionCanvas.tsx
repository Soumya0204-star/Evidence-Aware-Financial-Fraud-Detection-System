import { useEffect, useRef } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";

import type {
  SupportingRegionEdge,
  SupportingRegionNode,
} from "@/types/reliability";

interface SupportingRegionCanvasProps {
  nodes: SupportingRegionNode[];
  edges: SupportingRegionEdge[];
}

export function SupportingRegionCanvas({
  nodes,
  edges,
}: SupportingRegionCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const elements = [
      ...nodes.map((n) => ({
        data: {
          id: String(n.tx_id),
          labelText: `${n.tx_id} | p=${(n.fraud_probability * 100).toFixed(0)}% R=${(n.evidence_reliability_score * 100).toFixed(0)}%`,
          tier: n.reliability_tier,
          isCenter: n.is_center ? "yes" : "no",
        },
      })),
      ...edges.map((e) => ({
        data: {
          id: e.edge_id,
          source: String(e.src_tx_id),
          target: String(e.dst_tx_id),
          provState: e.provenance_state,
        },
      })),
    ];

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            "background-color": "#94a3b8",
            label: "data(labelText)",
            "font-size": "9px",
            color: "#0f172a",
            "text-valign": "bottom",
            "text-margin-y": 4,
            width: 24,
            height: 24,
            "border-width": 2,
            "border-color": "#ffffff",
          },
        },
        {
          selector: 'node[tier = "high"]',
          style: { "background-color": "#10b981" },
        },
        {
          selector: 'node[tier = "medium"]',
          style: { "background-color": "#f59e0b" },
        },
        {
          selector: 'node[tier = "low"]',
          style: { "background-color": "#e11d48" },
        },
        {
          selector: 'node[isCenter = "yes"]',
          style: {
            width: 34,
            height: 34,
            "border-width": 4,
            "border-color": "#312e81",
          },
        },
        {
          selector: "edge",
          style: {
            width: 2,
            "line-color": "#94a3b8",
            "target-arrow-color": "#94a3b8",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
          },
        },
        {
          selector: 'edge[provState = "observed"]',
          style: {
            "line-color": "#10b981",
            "target-arrow-color": "#10b981",
            "line-style": "solid",
          },
        },
        {
          selector: 'edge[provState = "missing"]',
          style: {
            "line-color": "#e11d48",
            "target-arrow-color": "#e11d48",
            "line-style": "dashed",
          },
        },
        {
          selector: 'edge[provState = "delayed"]',
          style: {
            "line-color": "#d97706",
            "target-arrow-color": "#d97706",
            "line-style": "dashed",
          },
        },
        {
          selector: 'edge[provState = "unverified"]',
          style: {
            "line-color": "#7c3aed",
            "target-arrow-color": "#7c3aed",
            "line-style": "dotted",
          },
        },
      ],
      layout: {
        name: "cose",
        animate: false,
        padding: 24,
      },
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [nodes, edges]);

  return (
    <div className="relative h-64 w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
      <div ref={containerRef} className="h-full w-full" />
      <div className="absolute right-2 top-2 flex gap-1 rounded-md border border-slate-200 bg-white/90 p-1 shadow-sm">
        <button
          type="button"
          onClick={() =>
            cyRef.current?.zoom((cyRef.current.zoom() || 1) * 1.2)
          }
          className="rounded p-1 text-slate-600 hover:bg-slate-100"
          title="Zoom in"
        >
          <ZoomIn className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={() =>
            cyRef.current?.zoom((cyRef.current.zoom() || 1) * 0.8)
          }
          className="rounded p-1 text-slate-600 hover:bg-slate-100"
          title="Zoom out"
        >
          <ZoomOut className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={() => cyRef.current?.fit(undefined, 20)}
          className="rounded p-1 text-slate-600 hover:bg-slate-100"
          title="Fit graph"
        >
          <Maximize2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
