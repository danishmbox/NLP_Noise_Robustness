import type { ReactNode } from "react";
import { AlertCircle, AlertTriangle, Info, RefreshCw } from "lucide-react";
import type { InferenceStatus, SentimentLabel } from "../../types/api";
import { getSentimentBadgeClass } from "../../utils/formatters";

export function PageHeader({
  title,
  description,
  badge,
  actions,
}: {
  title: string;
  description: string;
  badge?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800/80 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2.5">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-white sm:text-2xl">
            {title}
          </h1>
          {badge}
        </div>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{description}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2 shrink-0">{actions}</div>}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  sublabel,
  icon,
  accent = "indigo",
}: {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: ReactNode;
  accent?: "indigo" | "cyan" | "emerald" | "amber" | "violet";
}) {
  const accentRing: Record<string, string> = {
    indigo: "text-indigo-500 bg-indigo-500/10",
    cyan: "text-cyan-500 bg-cyan-500/10",
    emerald: "text-emerald-500 bg-emerald-500/10",
    amber: "text-amber-500 bg-amber-500/10",
    violet: "text-violet-500 bg-violet-500/10",
  };

  return (
    <div className="card-surface p-4">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
          {label}
        </span>
        {icon && (
          <div className={`rounded-lg p-1.5 ${accentRing[accent]}`}>
            {icon}
          </div>
        )}
      </div>
      <div className="mt-2 text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">
        {value}
      </div>
      {sublabel && (
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{sublabel}</p>
      )}
    </div>
  );
}

export function SentimentBadge({
  sentiment,
  size = "sm",
}: {
  sentiment: SentimentLabel | null | undefined;
  size?: "sm" | "md";
}) {
  const sizeClass = size === "md" ? "px-3 py-1 text-sm" : "px-2.5 py-0.5 text-xs";
  return (
    <span
      className={`inline-flex items-center rounded-full border font-medium capitalize ${sizeClass} ${getSentimentBadgeClass(
        sentiment
      )}`}
    >
      {sentiment ?? "unavailable"}
    </span>
  );
}

export function StatusPill({ status }: { status: InferenceStatus | string }) {
  const styles: Record<string, string> = {
    success: "bg-emerald-500/15 text-emerald-600 border-emerald-500/30 dark:text-emerald-400",
    verified_artifact: "bg-emerald-500/15 text-emerald-600 border-emerald-500/30 dark:text-emerald-400",
    loaded: "bg-emerald-500/15 text-emerald-600 border-emerald-500/30 dark:text-emerald-400",
    available: "bg-emerald-500/15 text-emerald-600 border-emerald-500/30 dark:text-emerald-400",
    not_loaded: "bg-slate-500/15 text-slate-600 border-slate-500/30 dark:text-slate-300",
    unavailable_in_repo: "bg-amber-500/15 text-amber-600 border-amber-500/30 dark:text-amber-400",
    partial_artifacts_available: "bg-amber-500/15 text-amber-600 border-amber-500/30 dark:text-amber-400",
    not_configured: "bg-amber-500/15 text-amber-600 border-amber-500/30 dark:text-amber-400",
    unavailable: "bg-rose-500/15 text-rose-600 border-rose-500/30 dark:text-rose-400",
    loading_failed: "bg-rose-500/15 text-rose-600 border-rose-500/30 dark:text-rose-400",
    inference_failed: "bg-rose-500/15 text-rose-600 border-rose-500/30 dark:text-rose-400",
    timeout: "bg-rose-500/15 text-rose-600 border-rose-500/30 dark:text-rose-400",
  };
  const cls =
    styles[status] ||
    "bg-slate-500/15 text-slate-600 border-slate-500/30 dark:text-slate-300";

  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${cls}`}>
      {status.replace(/_/g, " ")}
    </span>
  );
}

export function SkeletonCard({ rows = 3 }: { rows?: number }) {
  return (
    <div className="card-surface animate-pulse p-5 space-y-3">
      <div className="h-4 w-1/3 rounded bg-slate-200 dark:bg-slate-800" />
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-3 w-full rounded bg-slate-200/80 dark:bg-slate-800/70" />
      ))}
    </div>
  );
}

export function ErrorBanner({
  title = "Request Failed",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-700 dark:text-rose-300 sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <p className="font-medium">{title}</p>
          <p className="mt-0.5 text-xs opacity-90">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-secondary shrink-0 text-xs">
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      )}
    </div>
  );
}

export function NoticeBanner({
  variant = "warning",
  title,
  items,
}: {
  variant?: "warning" | "info";
  title: string;
  items: string[];
}) {
  if (!items.length) return null;
  const isWarn = variant === "warning";
  return (
    <div
      className={`rounded-xl border p-4 text-xs ${
        isWarn
          ? "border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-200"
          : "border-cyan-500/30 bg-cyan-500/10 text-cyan-800 dark:text-cyan-200"
      }`}
    >
      <div className="flex items-center gap-2 font-semibold">
        {isWarn ? <AlertTriangle className="h-4 w-4 shrink-0" /> : <Info className="h-4 w-4 shrink-0" />}
        <span>{title}</span>
      </div>
      <ul className="mt-2 list-disc space-y-1 pl-5 opacity-90">
        {items.map((item, idx) => (
          <li key={idx}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  icon,
}: {
  title: string;
  description: string;
  icon?: ReactNode;
}) {
  return (
    <div className="card-surface flex flex-col items-center justify-center p-10 text-center">
      {icon && <div className="mb-3 rounded-full bg-indigo-500/10 p-3 text-indigo-500">{icon}</div>}
      <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">{description}</p>
    </div>
  );
}
