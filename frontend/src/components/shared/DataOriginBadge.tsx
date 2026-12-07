import { Badge } from "@/components/ui/badge";

export type DataOriginKind =
  | "actual_dataset"
  | "simulated"
  | "model_prediction"
  | "persisted_db";

const ORIGIN_META: Record<
  DataOriginKind,
  { label: string; className: string }
> = {
  actual_dataset: {
    label: "Actual Elliptic Data",
    className: "border-emerald-300 bg-emerald-50 text-emerald-800",
  },
  simulated: {
    label: "Controlled Simulation",
    className: "border-amber-300 bg-amber-50 text-amber-900",
  },
  model_prediction: {
    label: "Model Inference",
    className: "border-blue-300 bg-blue-50 text-blue-800",
  },
  persisted_db: {
    label: "PostgreSQL Audit Log",
    className: "border-slate-300 bg-slate-100 text-slate-800",
  },
};

export function DataOriginBadge({ kind }: { kind: DataOriginKind }) {
  const meta = ORIGIN_META[kind];
  return (
    <Badge variant="outline" className={meta.className}>
      {meta.label}
    </Badge>
  );
}
