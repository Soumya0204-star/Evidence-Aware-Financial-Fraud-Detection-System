import { useEffect, useRef } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { GraphEdgeData, GraphNodeData } from "@/types/graph";

export type CytoscapeLayoutName = "cose" | "breadthfirst" | "circle" | "grid";

interface CytoscapeCanvasProps {
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  layoutName: CytoscapeLayoutName;
  onSelectNode?: (node: GraphNodeData | null) => void;
  onSelectEdge?: (edge: GraphEdgeData | null) => void;
}

export function CytoscapeCanvas({
  nodes,
  edges,
  layoutName,
  onSelectNode,
  onSelectEdge,
}: CytoscapeCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const elements = [
      ...nodes.map((node) => ({
        data: {
          id: String(node.tx_id),
          labelText: String(node.tx_id),
          raw: node,
          txLabel: node.label,
          isCenter: node.is_center ? "yes" : "no",
        },
      })),
      ...edges.map((edge) => ({
        data: {
          id: edge.id,
          source: String(edge.source),
          target: String(edge.target),
          raw: edge,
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
            "background-color": "#64748b",
            label: "data(labelText)",
            "font-size": "9px",
            color: "#0f172a",
            "text-valign": "bottom",
            "text-margin-y": 4,
            width: 22,
            height: 22,
            "border-width": 1.5,
            "border-color": "#ffffff",
          },
        },
        {
          selector: 'node[txLabel = "illicit"]',
          style: {
            "background-color": "#dc2626",
          },
        },
        {
          selector: 'node[txLabel = "licit"]',
          style: {
            "background-color": "#2563eb",
          },
        },
        {
          selector: 'node[txLabel = "unknown"]',
          style: {
            "background-color": "#94a3b8",
          },
        },
        {
          selector: 'node[isCenter = "yes"]',
          style: {
            width: 32,
            height: 32,
            "border-width": 3,
            "border-color": "#0f172a",
            "font-weight": "bold",
          },
        },
        {
          selector: "node:selected",
          style: {
            "border-width": 3,
            "border-color": "#f59e0b",
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.5,
            "line-color": "#94a3b8",
            "target-arrow-color": "#64748b",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 0.8,
          },
        },
        {
          selector: "edge:selected",
          style: {
            width: 2.5,
            "line-color": "#f59e0b",
            "target-arrow-color": "#f59e0b",
          },
        },
      ],
      layout: {
        name: layoutName,
        animate: false,
      } as cytoscape.LayoutOptions,
      minZoom: 0.15,
      maxZoom: 4,
    });

    cy.on("tap", "node", (evt) => {
      const rawNode = evt.target.data("raw") as GraphNodeData;
      onSelectEdge?.(null);
      onSelectNode?.(rawNode);
    });

    cy.on("tap", "edge", (evt) => {
      const rawEdge = evt.target.data("raw") as GraphEdgeData;
      onSelectNode?.(null);
      onSelectEdge?.(rawEdge);
    });

    cy.on("tap", (evt) => {
      if (evt.target === cy) {
        onSelectNode?.(null);
        onSelectEdge?.(null);
      }
    });

    cyRef.current = cy;

    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [nodes, edges, layoutName]);

  const handleZoom = (factor: number) => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.zoom({
      level: cy.zoom() * factor,
      renderedPosition: {
        x: cy.width() / 2,
        y: cy.height() / 2,
      },
    });
  };

  const handleFit = () => {
    cyRef.current?.fit(undefined, 28);
  };

  return (
    <div className="relative flex flex-col rounded-md border bg-slate-50">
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
            <span>Unknown (Separate)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-slate-900 bg-white" />
            <span>Seed / Center</span>
          </span>
        </div>

        <div className="flex items-center gap-1">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => handleZoom(1.25)}
            aria-label="Zoom in graph"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => handleZoom(0.8)}
            aria-label="Zoom out graph"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={handleFit}
            aria-label="Fit graph to view"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      <div
        ref={containerRef}
        className="h-[460px] w-full"
        aria-label="Interactive transaction graph canvas"
      />
    </div>
  );
}
