import { Suspense, lazy } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { AppLayout } from "@/components/layout/AppLayout";

const OverviewPage = lazy(() =>
  import("@/pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const DatasetManagementPage = lazy(() =>
  import("@/pages/DatasetManagementPage").then((m) => ({
    default: m.DatasetManagementPage,
  }))
);
const TransactionsPage = lazy(() =>
  import("@/pages/TransactionsPage").then((m) => ({
    default: m.TransactionsPage,
  }))
);
const GraphExplorerPage = lazy(() =>
  import("@/pages/GraphExplorerPage").then((m) => ({
    default: m.GraphExplorerPage,
  }))
);
const FraudDetectionPage = lazy(() =>
  import("@/pages/FraudDetectionPage").then((m) => ({
    default: m.FraudDetectionPage,
  }))
);
const SuspiciousGroupsPage = lazy(() =>
  import("@/pages/SuspiciousGroupsPage").then((m) => ({
    default: m.SuspiciousGroupsPage,
  }))
);
const ProvenancePage = lazy(() =>
  import("@/pages/ProvenancePage").then((m) => ({ default: m.ProvenancePage }))
);
const EvidenceReliabilityPage = lazy(() =>
  import("@/pages/EvidenceReliabilityPage").then((m) => ({
    default: m.EvidenceReliabilityPage,
  }))
);
const EvidenceAcquisitionPage = lazy(() =>
  import("@/pages/EvidenceAcquisitionPage").then((m) => ({
    default: m.EvidenceAcquisitionPage,
  }))
);
const GraphUpdatesPage = lazy(() =>
  import("@/pages/GraphUpdatesPage").then((m) => ({
    default: m.GraphUpdatesPage,
  }))
);
const DriftMonitoringPage = lazy(() =>
  import("@/pages/DriftMonitoringPage").then((m) => ({
    default: m.DriftMonitoringPage,
  }))
);
const InvestigationQueuePage = lazy(() =>
  import("@/pages/InvestigationQueuePage").then((m) => ({
    default: m.InvestigationQueuePage,
  }))
);
const ModelEvaluationPage = lazy(() =>
  import("@/pages/ModelEvaluationPage").then((m) => ({
    default: m.ModelEvaluationPage,
  }))
);
const SystemSettingsPage = lazy(() =>
  import("@/pages/SystemSettingsPage").then((m) => ({
    default: m.SystemSettingsPage,
  }))
);
const NotFoundPage = lazy(() =>
  import("@/pages/NotFoundPage").then((m) => ({ default: m.NotFoundPage }))
);

function RouteLoadingFallback() {
  return (
    <div className="flex min-h-[240px] items-center justify-center gap-2 text-sm text-muted-foreground">
      <Loader2 className="h-4 w-4 animate-spin text-primary" />
      <span>Loading analytical view...</span>
    </div>
  );
}

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10000,
      refetchOnWindowFocus: false,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Suspense fallback={<RouteLoadingFallback />}>
          <Routes>
            <Route element={<AppLayout />}>
              <Route path="/" element={<OverviewPage />} />
              <Route
                path="/dataset-management"
                element={<DatasetManagementPage />}
              />
              <Route path="/transactions" element={<TransactionsPage />} />
              <Route path="/graph-explorer" element={<GraphExplorerPage />} />
              <Route path="/fraud-detection" element={<FraudDetectionPage />} />
              <Route
                path="/suspicious-groups"
                element={<SuspiciousGroupsPage />}
              />
              <Route path="/provenance" element={<ProvenancePage />} />
              <Route
                path="/evidence-reliability"
                element={<EvidenceReliabilityPage />}
              />
              <Route
                path="/evidence-acquisition"
                element={<EvidenceAcquisitionPage />}
              />
              <Route path="/graph-updates" element={<GraphUpdatesPage />} />
              <Route
                path="/drift-monitoring"
                element={<DriftMonitoringPage />}
              />
              <Route
                path="/investigation-queue"
                element={<InvestigationQueuePage />}
              />
              <Route
                path="/model-evaluation"
                element={<ModelEvaluationPage />}
              />
              <Route
                path="/system-settings"
                element={<SystemSettingsPage />}
              />
              <Route path="*" element={<NotFoundPage />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
