import { useEffect, useRef } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { ExplanationEdge, ExplanationNode } from "@/types/gnn";

interface ExplanationGraphCanvasProps {
  nodes: ExplanationNode[];
  edges: ExplanationEdge[];
  onSelectNode?: (node: ExplanationNode | null) => void;
}

export function ExplanationGraphCanvas({
  nodes,
  edges,
  onSelectNode,
}: ExplanationGraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const elements = [
      ...nodes.map((node) => ({
        data: {
          id: String(node.tx_id),
          labelText: `${node.tx_id} (${(node.fraud_probability * 100).toFixed(0)}%)`,
          raw: node,
          txLabel: node.label,
          isCenter: node.is_center ? "yes" : "no",
          size: node.is_center ? 36 : Math.round(18 + node.importance_score * 18),
        },
      })),
      ...edges.map((edge) => ({
        data: {
          id: edge.id,
          source: String(edge.source),
          target: String(edge.target),
          raw: edge,
          edgeWidth: Math.max(1.2, Math.min(6, 1.2 + edge.importance_weight * 6)),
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
            width: "data(size)",
            height: "data(size)",
            "border-width": 1.5,
            "border-color": "#ffffff",
          },
        },
        {
          selector: 'node[txLabel = "illicit"]',
          style: { "background-color": "#dc2626" },
        },
        {
          selector: 'node[txLabel = "licit"]',
          style: { "background-color": "#2563eb" },
        },
        {
          selector: 'node[isCenter = "yes"]',
          style: {
            "border-width": 3.5,
            "border-color": "#0f172a",
            "font-weight": "bold",
          },
        },
        {
          selector: "edge",
          style: {
            width: "data(edgeWidth)",
            "line-color": "#7c3aed",
            "line-opacity": 0.65,
            "target-arrow-color": "#7c3aed",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 0.8,
          },
        },
      ],
      layout: {
        name: "cose",
        animate: false,
      } as cytoscape.LayoutOptions,
      minZoom: 0.2,
      maxZoom: 4,
    });

    cy.on("tap", "node", (evt) => {
      onSelectNode?.(evt.target.data("raw") as ExplanationNode);
    });
    cy.on("tap", (evt) => {
      if (evt.target === cy) onSelectNode?.(null);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [nodes, edges]);

  return (
    <div className="rounded-md border bg-slate-50">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-card px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-red-600" />
            <span>Illicit</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-600" />
            <span>Licit</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
            <span>Unknown</span>
          </span>
          <span className="text-muted-foreground">
            • Node size &amp; edge thickness reflect neighbor/attention weight
          </span>
        </div>

        <div className="flex items-center gap-1">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => {
              const cy = cyRef.current;
              if (cy) cy.zoom({ level: cy.zoom() * 1.25, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
            }}
            aria-label="Zoom in explanation graph"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => {
              const cy = cyRef.current;
              if (cy) cy.zoom({ level: cy.zoom() * 0.8, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
            }}
            aria-label="Zoom out explanation graph"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => cyRef.current?.fit(undefined, 24)}
            aria-label="Fit explanation graph"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      <div
        ref={containerRef}
        className="h-[380px] w-full"
        aria-label="GNN neighborhood explanation canvas"
      />
    </div>
  );
}
