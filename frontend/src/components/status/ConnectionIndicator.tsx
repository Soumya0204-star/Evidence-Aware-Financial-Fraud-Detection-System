import { CheckCircle2, Database, Loader2, RefreshCw, XCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useSystemHealth } from "@/hooks/useSystemHealth";

export function ConnectionIndicator() {
  const { data, isLoading, isError, isFetching, refetch } = useSystemHealth();

  const apiConnected = !isError && Boolean(data);
  const dbConnected = Boolean(data?.database.connected);

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Badge
        variant={
          isLoading
            ? "secondary"
            : apiConnected && dbConnected
              ? "success"
              : apiConnected
                ? "warning"
                : "destructive"
        }
        className="gap-1.5 px-2.5 py-1 text-xs font-medium"
        title={
          apiConnected
            ? `FastAPI ${data?.version} | DB: ${data?.database.dialect} (${data?.database.latency_ms ?? "-"} ms)`
            : "FastAPI backend unreachable"
        }
      >
        {isLoading ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : apiConnected && dbConnected ? (
          <CheckCircle2 className="h-3.5 w-3.5" />
        ) : (
          <XCircle className="h-3.5 w-3.5" />
        )}
        <span>
          {isLoading
            ? "Checking API..."
            : apiConnected
              ? "FastAPI Connected"
              : "Backend Offline"}
        </span>
      </Badge>

      <Badge
        variant={
          isLoading
            ? "secondary"
            : dbConnected
              ? "outline"
              : "destructive"
        }
        className="gap-1.5 px-2.5 py-1 text-xs font-normal"
      >
        <Database className="h-3.5 w-3.5" />
        <span>
          {isLoading
            ? "DB..."
            : dbConnected
              ? `PostgreSQL OK (${data?.database.latency_ms ?? 0} ms)`
              : apiConnected
                ? "DB Disconnected"
                : "DB Unknown"}
        </span>
      </Badge>

      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={() => refetch()}
        disabled={isFetching}
        aria-label="Refresh backend connection status"
        className="h-7 px-2.5 text-xs"
      >
        <RefreshCw
          className={`h-3.5 w-3.5 ${isFetching ? "animate-spin" : ""}`}
        />
        <span className="hidden sm:inline">Check</span>
      </Button>
    </div>
  );
}

