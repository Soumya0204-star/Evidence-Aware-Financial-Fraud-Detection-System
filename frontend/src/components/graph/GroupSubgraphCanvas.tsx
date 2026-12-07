import { useEffect, useRef } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { GroupEdge, GroupMember } from "@/types/groups";

interface GroupSubgraphCanvasProps {
  members: GroupMember[];
  edges: GroupEdge[];
  onSelectMember?: (member: GroupMember | null) => void;
}

export function GroupSubgraphCanvas({
  members,
  edges,
  onSelectMember,
}: GroupSubgraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const elements = [
      ...members.map((m) => ({
        data: {
          id: String(m.tx_id),
          labelText: `${m.tx_id} (${(m.prob_combined * 100).toFixed(0)}%)`,
          raw: m,
          trueLabel: m.true_label,
          highRisk: m.is_high_risk_node ? "yes" : "no",
        },
      })),
      ...edges.map((e) => ({
        data: {
          id: e.id,
          source: String(e.source),
          target: String(e.target),
          hrPair: e.is_high_risk_pair ? "yes" : "no",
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
          selector: 'node[trueLabel = "illicit"]',
          style: { "background-color": "#dc2626" },
        },
        {
          selector: 'node[trueLabel = "licit"]',
          style: { "background-color": "#2563eb" },
        },
        {
          selector: 'node[highRisk = "yes"]',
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
            "arrow-scale": 0.85,
          },
        },
        {
          selector: 'edge[hrPair = "yes"]',
          style: {
            width: 2.8,
            "line-color": "#dc2626",
            "target-arrow-color": "#dc2626",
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
      onSelectMember?.(evt.target.data("raw") as GroupMember);
    });
    cy.on("tap", (evt) => {
      if (evt.target === cy) onSelectMember?.(null);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [members, edges]);

  return (
    <div className="rounded-md border bg-slate-50">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-card px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-red-600" />
            <span>True Illicit</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-600" />
            <span>True Licit</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
            <span>Unknown</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-amber-500 bg-white" />
            <span>Flagged High-Risk</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-red-600" />
            <span>HR→HR Edge</span>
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
            aria-label="Zoom in group graph"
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
            aria-label="Zoom out group graph"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 px-2"
            onClick={() => cyRef.current?.fit(undefined, 24)}
            aria-label="Fit group graph"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      <div
        ref={containerRef}
        className="h-[380px] w-full"
        aria-label="Selected suspicious group subgraph canvas"
      />
    </div>
  );
}
