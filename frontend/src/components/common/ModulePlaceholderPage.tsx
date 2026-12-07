import { AlertCircle, ArrowRight, CheckCircle2, Clock } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { useSystemOverview } from "@/hooks/useSystemHealth";

interface ModulePlaceholderPageProps {
  moduleKey: string;
  title: string;
  summary: string;
  plannedCapabilities: string[];
  backendEndpointPlan: string;
}

export function ModulePlaceholderPage({
  moduleKey,
  title,
  summary,
  plannedCapabilities,
  backendEndpointPlan,
}: ModulePlaceholderPageProps) {
  const { data, isLoading, isError, error } = useSystemOverview();

  const moduleMeta = data?.modules.find((m) => m.key === moduleKey);

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <CardTitle className="text-xl">{title}</CardTitle>
              <Badge variant="secondary">
                {moduleMeta?.target_phase ?? "Planned Phase"}
              </Badge>
              <Badge variant="outline">
                {moduleMeta?.status ?? "pending"}
              </Badge>
            </div>
            <CardDescription className="max-w-3xl text-sm">
              {moduleMeta?.description ?? summary}
            </CardDescription>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {isLoading ? (
              <Badge variant="secondary">Syncing backend registry...</Badge>
            ) : isError ? (
              <Badge variant="destructive" className="gap-1">
                <AlertCircle className="h-3.5 w-3.5" />
                <span>Backend unreachable</span>
              </Badge>
            ) : (
              <Badge variant="success" className="gap-1">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>Registered on FastAPI</span>
              </Badge>
            )}
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          {isError && (
            <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
              {error instanceof Error
                ? error.message
                : "Could not load module status from FastAPI."}
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-md border bg-muted/30 p-4">
              <div className="mb-2 flex items-center gap-2 text-sm font-semibold">
                <Clock className="h-4 w-4 text-primary" />
                <span>Planned Module Capabilities</span>
              </div>
              <ul className="space-y-2 text-sm text-muted-foreground">
                {plannedCapabilities.map((item) => (
                  <li key={item} className="flex items-start gap-2">
                    <ArrowRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-md border bg-muted/30 p-4 space-y-3">
              <div className="text-sm font-semibold">
                Phase 0 Integration Boundary
              </div>
              <p className="text-sm text-muted-foreground">
                This module intentionally displays no fabricated fraud scores or
                mock transaction tables. Data will populate from PostgreSQL and{" "}
                <code className="rounded bg-muted px-1 py-0.5 text-xs">
                  ml_engine
                </code>{" "}
                once the corresponding backend phase is implemented.
              </p>
              <div className="rounded border bg-background px-3 py-2 text-xs">
                <span className="font-medium text-muted-foreground">
                  Planned API route group:{" "}
                </span>
                <code className="font-mono text-foreground">
                  {backendEndpointPlan}
                </code>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

