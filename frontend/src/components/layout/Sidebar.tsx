import { Shield, X } from "lucide-react";
import { NavLink } from "react-router-dom";

import { NAVIGATION_ITEMS, type NavItem } from "@/components/layout/navigation";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const SECTIONS: NavItem["section"][] = [
  "Core Workspace",
  "Evidence & Graph Engine",
  "Operations & Evaluation",
];

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/50 lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-50 flex w-68 flex-col border-r bg-slate-950 text-slate-100 transition-transform duration-200 lg:static lg:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        )}
      >
        <div className="flex h-16 items-center justify-between px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white shadow-sm">
              <Shield className="h-5 w-5" />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-semibold tracking-tight text-white">
                EvidenceFraud
              </div>
              <div className="text-[11px] text-slate-400">
                Temporal Graph Analytics
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <Separator className="bg-slate-800" />

        <nav
          aria-label="Main navigation"
          className="flex-1 space-y-5 overflow-y-auto px-3 py-4"
        >
          {SECTIONS.map((section) => {
            const items = NAVIGATION_ITEMS.filter((i) => i.section === section);
            return (
              <div key={section} className="space-y-1">
                <div className="px-2.5 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  {section}
                </div>
                {items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.path}
                      to={item.path}
                      end={item.path === "/"}
                      onClick={onCloseMobile}
                      className={({ isActive }) =>
                        cn(
                          "group flex items-center justify-between rounded-md px-2.5 py-2 text-sm font-medium transition-colors",
                          isActive
                            ? "bg-blue-600/20 text-blue-300 ring-1 ring-inset ring-blue-500/30"
                            : "text-slate-300 hover:bg-slate-900 hover:text-white"
                        )
                      }
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className="h-4 w-4 shrink-0" />
                        <span>{item.label}</span>
                      </span>
                      <span className="text-[10px] font-normal text-slate-500 group-hover:text-slate-400">
                        {item.phase}
                      </span>
                    </NavLink>
                  );
                })}
              </div>
            );
          })}
        </nav>

        <Separator className="bg-slate-800" />
        <div className="flex items-center justify-between px-4 py-3 text-xs text-slate-400">
          <span>Architecture</span>
          <Badge
            variant="outline"
            className="border-slate-700 bg-slate-900 text-slate-300"
          >
            Phase 12 Integrated
          </Badge>
        </div>
      </aside>
    </>
  );
}

