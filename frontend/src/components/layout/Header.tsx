import { Activity, ExternalLink, Menu } from "lucide-react";
import { Link, useLocation } from "react-router-dom";

import { NAVIGATION_ITEMS } from "@/components/layout/navigation";
import { ConnectionIndicator } from "@/components/status/ConnectionIndicator";
import { Badge } from "@/components/ui/badge";
import { useBackgroundJobs } from "@/hooks/useSystemHealth";
import { API_BASE_URL } from "@/lib/api/client";

interface HeaderProps {
  onOpenMobile: () => void;
}

export function Header({ onOpenMobile }: HeaderProps) {
  const location = useLocation();
  const activeNav =
    NAVIGATION_ITEMS.find((item) => item.path === location.pathname) ??
    NAVIGATION_ITEMS[0];
  const jobsQuery = useBackgroundJobs(8000);
  const activeCount = jobsQuery.data?.active_count ?? 0;

  const apiRootUrl = API_BASE_URL.replace(/\/api\/v1\/?$/, "");

  return (
    <header className="sticky top-0 z-30 flex min-h-16 flex-wrap items-center justify-between gap-3 border-b bg-card px-4 py-2.5 sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobile}
          className="rounded-md border p-2 text-muted-foreground hover:bg-accent hover:text-foreground lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div>
          <h1 className="text-base font-semibold tracking-tight text-foreground sm:text-lg">
            {activeNav.label}
          </h1>
          <p className="text-xs text-muted-foreground">
            Provenance-Aware Selective Evidence Acquisition &amp; Reliability-Bounded Graph Analysis
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        {activeCount > 0 && (
          <Link to="/system-settings">
            <Badge variant="warning" className="gap-1">
              <Activity className="h-3 w-3 animate-pulse" />
              <span>{activeCount} running job(s)</span>
            </Badge>
          </Link>
        )}
        <ConnectionIndicator />
        <a
          href={`${apiRootUrl}/docs`}
          target="_blank"
          rel="noreferrer"
          className="hidden items-center gap-1 text-xs font-medium text-muted-foreground hover:text-primary md:inline-flex"
        >
          <span>API Docs</span>
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
    </header>
  );
}
