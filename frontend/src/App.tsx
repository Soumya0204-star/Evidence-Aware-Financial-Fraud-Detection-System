import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { AppLayout } from "@/components/layout/AppLayout";
import { DatasetManagementPage } from "@/pages/DatasetManagementPage";
import { DriftMonitoringPage } from "@/pages/DriftMonitoringPage";
import { EvidenceAcquisitionPage } from "@/pages/EvidenceAcquisitionPage";
import { EvidenceReliabilityPage } from "@/pages/EvidenceReliabilityPage";
import { FraudDetectionPage } from "@/pages/FraudDetectionPage";
import { GraphExplorerPage } from "@/pages/GraphExplorerPage";
import { GraphUpdatesPage } from "@/pages/GraphUpdatesPage";
import { InvestigationQueuePage } from "@/pages/InvestigationQueuePage";
import { ModelEvaluationPage } from "@/pages/ModelEvaluationPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { OverviewPage } from "@/pages/OverviewPage";
import { ProvenancePage } from "@/pages/ProvenancePage";
import { SuspiciousGroupsPage } from "@/pages/SuspiciousGroupsPage";
import { SystemSettingsPage } from "@/pages/SystemSettingsPage";
import { TransactionsPage } from "@/pages/TransactionsPage";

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
            <Route path="/drift-monitoring" element={<DriftMonitoringPage />} />
            <Route
              path="/investigation-queue"
              element={<InvestigationQueuePage />}
            />
            <Route path="/model-evaluation" element={<ModelEvaluationPage />} />
            <Route path="/system-settings" element={<SystemSettingsPage />} />
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
