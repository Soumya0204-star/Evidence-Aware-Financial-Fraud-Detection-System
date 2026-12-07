import type { LucideIcon } from "lucide-react";
import {
  Activity,
  ArrowLeftRight,
  BarChart3,
  ClipboardList,
  Compass,
  Database,
  FileCheck2,
  GitBranch,
  LayoutDashboard,
  Network,
  RefreshCw,
  Settings,
  ShieldAlert,
  Users,
} from "lucide-react";

export interface NavItem {
  label: string;
  path: string;
  icon: LucideIcon;
  section: "Core Workspace" | "Evidence & Graph Engine" | "Operations & Evaluation";
  phase: string;
}

export const NAVIGATION_ITEMS: NavItem[] = [
  {
    label: "Overview",
    path: "/",
    icon: LayoutDashboard,
    section: "Core Workspace",
    phase: "Phase 0/12",
  },
  {
    label: "Dataset Management",
    path: "/dataset-management",
    icon: Database,
    section: "Core Workspace",
    phase: "Phase 1",
  },
  {
    label: "Transaction Investigation",
    path: "/transactions",
    icon: ArrowLeftRight,
    section: "Core Workspace",
    phase: "Phase 1/12",
  },
  {
    label: "Graph Explorer",
    path: "/graph-explorer",
    icon: Network,
    section: "Core Workspace",
    phase: "Phase 2",
  },
  {
    label: "Fraud Detection",
    path: "/fraud-detection",
    icon: ShieldAlert,
    section: "Core Workspace",
    phase: "Phase 4",
  },
  {
    label: "Suspicious Groups",
    path: "/suspicious-groups",
    icon: Users,
    section: "Core Workspace",
    phase: "Phase 5",
  },
  {
    label: "Provenance",
    path: "/provenance",
    icon: FileCheck2,
    section: "Evidence & Graph Engine",
    phase: "Phase 6",
  },
  {
    label: "Evidence Reliability",
    path: "/evidence-reliability",
    icon: Compass,
    section: "Evidence & Graph Engine",
    phase: "Phase 7",
  },
  {
    label: "Evidence Acquisition",
    path: "/evidence-acquisition",
    icon: GitBranch,
    section: "Evidence & Graph Engine",
    phase: "Phase 8",
  },
  {
    label: "Graph Updates",
    path: "/graph-updates",
    icon: RefreshCw,
    section: "Evidence & Graph Engine",
    phase: "Phase 9",
  },
  {
    label: "Drift & Cold-Start",
    path: "/drift-monitoring",
    icon: Activity,
    section: "Operations & Evaluation",
    phase: "Phase 10",
  },
  {
    label: "Investigation Queue",
    path: "/investigation-queue",
    icon: ClipboardList,
    section: "Operations & Evaluation",
    phase: "Phase 11",
  },
  {
    label: "Model Evaluation",
    path: "/model-evaluation",
    icon: BarChart3,
    section: "Operations & Evaluation",
    phase: "Phase 3/10",
  },
  {
    label: "Settings & Jobs",
    path: "/system-settings",
    icon: Settings,
    section: "Operations & Evaluation",
    phase: "Phase 12",
  },
];
