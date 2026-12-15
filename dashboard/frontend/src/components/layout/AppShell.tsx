import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileSpreadsheet,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Moon,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { dashboardApi } from "../../services/dashboardApi";
import { DEMO_ACCESS_STORAGE_KEY, DEMO_AUTH_EVENT } from "../../services/apiClient";
import { useTheme } from "../../context/ThemeContext";
import { DemoAccessModal } from "../common/DemoAccessModal";

export interface NavItem {
  to: string;
  label: string;
  icon: ReactNode;
  badge?: string;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Research Overview", icon: <LayoutDashboard className="h-4 w-4" /> },
  { to: "/sentiment", label: "Sentiment Analysis", icon: <MessageSquareText className="h-4 w-4" /> },
  { to: "/compare", label: "Model Comparison", icon: <GitCompare className="h-4 w-4" /> },
  { to: "/playground", label: "Live Noise Playground", icon: <FlaskConical className="h-4 w-4" />, badge: "Demo" },
  { to: "/robustness", label: "Noise Robustness", icon: <Activity className="h-4 w-4" /> },
  { to: "/performance", label: "Model Performance", icon: <BarChart3 className="h-4 w-4" /> },
  { to: "/tuning", label: "Hyperparameter Tuning", icon: <SlidersHorizontal className="h-4 w-4" /> },
  { to: "/evaluate", label: "Dataset Evaluation", icon: <FileSpreadsheet className="h-4 w-4" /> },
  { to: "/models", label: "Model Status", icon: <Cpu className="h-4 w-4" /> },
  { to: "/about", label: "About Research", icon: <BookOpen className="h-4 w-4" /> },
];

export function AppShell({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const { theme, toggleTheme } = useTheme();
  const queryClient = useQueryClient();

  useEffect(() => {
    const onAuthRequired = () => {
      sessionStorage.removeItem(DEMO_ACCESS_STORAGE_KEY);
      setAuthModalOpen(true);
    };
    window.addEventListener(DEMO_AUTH_EVENT, onAuthRequired);
    return () => window.removeEventListener(DEMO_AUTH_EVENT, onAuthRequired);
  }, []);

  // Lightweight health check on initial load + manual refresh (no expensive polling)
  const { data: health, isError: healthError, isFetching: healthFetching, refetch } = useQuery({
    queryKey: ["gateway-health"],
    queryFn: ({ signal }) => dashboardApi.getHealth(signal),
    staleTime: 60_000,
    retry: 1,
  });

  const needsInitialUnlock = Boolean(
    health?.gateway.demo_auth_required &&
      typeof window !== "undefined" &&
      !sessionStorage.getItem(DEMO_ACCESS_STORAGE_KEY)
  );

  const backendUp = Boolean(health && health.status === "ok");
  const modelReady = health?.model_server?.inference_readiness === "ready";
  const configuredCount = health?.model_server?.configured_models_count ?? 0;

  const sidebarContent = (isMobile = false) => (
    <div className="flex h-full flex-col">
      <div className="flex h-16 items-center justify-between border-b border-slate-200 px-4 dark:border-slate-800/80">
        {(!collapsed || isMobile) && (
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-600 text-xs font-bold text-white">
                NR
              </span>
              <span className="truncate text-sm font-semibold text-slate-900 dark:text-white">
                NLP Robustness
              </span>
            </div>
            <p className="mt-0.5 truncate text-[11px] text-slate-500 dark:text-slate-400">
              SentiMix Hinglish Lab
            </p>
          </div>
        )}
        {!isMobile ? (
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-navy-800 dark:hover:text-slate-200"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        ) : (
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-navy-800"
          >
            <X className="h-5 w-5" />
          </button>
        )}
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto p-2.5" aria-label="Primary Navigation">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === "/"}
            onClick={() => isMobile && setMobileOpen(false)}
            title={collapsed && !isMobile ? item.label : undefined}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                isActive
                  ? "bg-indigo-600/15 text-indigo-600 dark:bg-indigo-500/20 dark:text-indigo-300"
                  : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-navy-800/80 dark:hover:text-slate-100"
              }`
            }
          >
            <span className="shrink-0">{item.icon}</span>
            {(!collapsed || isMobile) && (
              <>
                <span className="truncate flex-1">{item.label}</span>
                {item.badge && (
                  <span className="rounded bg-violet-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-violet-600 dark:text-violet-300">
                    {item.badge}
                  </span>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {(!collapsed || isMobile) && (
        <div className="border-t border-slate-200 p-3 text-[11px] text-slate-500 dark:border-slate-800/80 dark:text-slate-400">
          <p className="font-medium text-slate-700 dark:text-slate-300">Evaluation Guardrail</p>
          <p className="mt-0.5">Benchmarks: Dev Split (3,000)</p>
          <p>Held-out Test Split: Untouched</p>
        </div>
      )}
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-navy-950 dark:text-slate-100">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-slate-200 bg-white transition-all duration-200 dark:border-slate-800/80 dark:bg-navy-900 lg:block ${
          collapsed ? "w-16" : "w-64"
        }`}
      >
        <div className="sticky top-0 h-screen">{sidebarContent(false)}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] bg-white dark:bg-navy-900 shadow-xl">
            {sidebarContent(true)}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-4 backdrop-blur dark:border-slate-800/80 dark:bg-navy-900/90 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-navy-800 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-slate-900 dark:text-white">
                Hindi-English Code-Mixed Sentiment Robustness
              </p>
              <p className="hidden truncate text-xs text-slate-500 dark:text-slate-400 sm:block">
                Classical TF-IDF + LinearSVC vs Multilingual Transformers (MuRIL, XLM-RoBERTa, mBERT)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {/* Backend Health Indicator */}
            <button
              type="button"
              onClick={() => refetch()}
              title="Click to refresh backend connection status"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                healthError
                  ? "border-rose-500/30 bg-rose-500/10 text-rose-600 dark:text-rose-400"
                  : backendUp
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-600 dark:text-amber-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  healthFetching
                    ? "animate-ping bg-cyan-400"
                    : healthError
                    ? "bg-rose-500"
                    : backendUp
                    ? "bg-emerald-500"
                    : "bg-amber-500"
                }`}
              />
              <span className="hidden sm:inline">
                {healthError ? "Gateway Offline" : backendUp ? "Gateway Online" : "Checking..."}
              </span>
            </button>

            {/* Model Readiness Indicator */}
            <NavLink
              to="/models"
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium md:inline-flex ${
                modelReady
                  ? "border-cyan-500/30 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300"
                  : "border-slate-300 bg-slate-100 text-slate-600 dark:border-slate-700 dark:bg-navy-800 dark:text-slate-300"
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              <span>
                {modelReady ? `${configuredCount}/5 Models Ready` : "Check Model Status"}
              </span>
            </NavLink>

            {/* Theme Toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-navy-850 dark:text-slate-300 dark:hover:bg-navy-800"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-8">{children}</main>
      </div>

      <DemoAccessModal
        open={authModalOpen || needsInitialUnlock}
        onUnlocked={() => {
          setAuthModalOpen(false);
          void queryClient.invalidateQueries();
        }}
      />
    </div>
  );
}
