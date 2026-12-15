import { useQuery } from "@tanstack/react-query";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { dashboardApi } from "../services/dashboardApi";
import {
  EmptyState,
  ErrorBanner,
  NoticeBanner,
  PageHeader,
  SkeletonCard,
  StatusPill,
} from "../components/common/UiPrimitives";
import { SlidersHorizontal } from "lucide-react";

export function HyperparameterTuningPage() {
  const tuningQuery = useQuery({
    queryKey: ["research-tuning"],
    queryFn: ({ signal }) => dashboardApi.getTuning(signal),
    staleTime: 5 * 60_000,
  });

  const hpQuery = useQuery({
    queryKey: ["research-hyperparameters"],
    queryFn: ({ signal }) => dashboardApi.getHyperparameters(signal),
    staleTime: 5 * 60_000,
  });

  if (tuningQuery.isLoading || hpQuery.isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard rows={4} />
        <SkeletonCard rows={4} />
      </div>
    );
  }

  if (tuningQuery.isError) {
    return (
      <ErrorBanner
        title="Failed to load tuning metadata"
        message={tuningQuery.error.message}
        onRetry={() => tuningQuery.refetch()}
      />
    );
  }

  const tuning = tuningQuery.data;
  const classicalRows = tuning?.data.classical_tuning ?? null;
  const transformerRows = tuning?.data.transformer_tuning ?? null;
  const hist = tuning?.historical_reference;
  const transformerConfigs = (hpQuery.data?.data ?? []).filter((h) => h.model_id !== "classical_baseline" && h.model_id !== "classical_tuned");

  return (
    <div className="space-y-6">
      <PageHeader
        title="Hyperparameter Tuning"
        description="Classical LinearSVC regularization tuning and transformer baseline/tuning provenance."
        badge={<StatusPill status={tuning?.data_status || "unavailable_in_repo"} />}
      />

      <NoticeBanner
        variant="warning"
        title="Artifact Availability & Scientific Integrity"
        items={tuning?.warnings ?? []}
      />

      {/* Classical Tuning Section */}
      <div className="card-surface p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Classical TF-IDF + LinearSVC Hyperparameter Tuning
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              C grid search and class_weight configurations.
            </p>
          </div>
          <StatusPill status={classicalRows ? "verified_artifact" : "unavailable_in_repo"} />
        </div>

        {classicalRows && classicalRows.length > 0 ? (
          <div className="space-y-4">
            <div className="h-64 w-full">
              <ResponsiveContainer>
                <LineChart data={classicalRows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="svm_c" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="macro_f1" name="Macro-F1" stroke="#8b5cf6" />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800">
                    {Object.keys(classicalRows[0]).map((col) => (
                      <th key={col} className="py-2 pr-4">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {classicalRows.map((row, idx) => (
                    <tr key={idx} className="border-b border-slate-200/50 dark:border-slate-800/50">
                      {Object.values(row).map((val, cIdx) => (
                        <td key={cIdx} className="py-2 pr-4 font-mono">
                          {val === null || val === undefined ? "None" : String(val)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            <EmptyState
              icon={<SlidersHorizontal className="h-6 w-6" />}
              title="results/tuning/classical_tuning_results.csv Not Present in Repository"
              description="Per-trial classical tuning CSV rows are not stored on this Git branch, so no synthetic Macro-F1 vs C curve is generated."
            />
            {hist?.classical_tuning && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-amber-600 dark:text-amber-300">
                    Historical Reference Context (Unverified Artifact in Repo)
                  </span>
                  <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
                    verified_in_repo: false
                  </span>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-400">{hist.note}</p>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                  <div className="card-subtle p-3">
                    <p className="text-slate-500">C Grid Searched</p>
                    <p className="mt-0.5 font-mono font-semibold">
                      {hist.classical_tuning.c_values.join(", ")}
                    </p>
                  </div>
                  <div className="card-subtle p-3">
                    <p className="text-slate-500">class_weight Options</p>
                    <p className="mt-0.5 font-mono font-semibold">None, balanced (14 total trials)</p>
                  </div>
                  <div className="card-subtle p-3">
                    <p className="text-slate-500">Best Recorded Config</p>
                    <p className="mt-0.5 font-mono font-semibold">
                      C={hist.classical_tuning.best_recorded_c}, class_weight=
                      {String(hist.classical_tuning.best_recorded_class_weight)}
                    </p>
                  </div>
                  <div className="card-subtle p-3">
                    <p className="text-slate-500">Recorded Improvement</p>
                    <p className="mt-0.5 font-mono font-semibold text-emerald-500">
                      {hist.classical_tuning.baseline_macro_f1} → {hist.classical_tuning.tuned_macro_f1} (+
                      {hist.classical_tuning.percentage_point_improvement} pp)
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Transformer Baseline Configurations & Tuning Status */}
      <div className="card-surface p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Transformer Configurations, Epoch Histories & Tuning Status
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Verified baseline training configurations from configs/ and results/validation/, plus tuning status.
            </p>
          </div>
          <StatusPill status={transformerRows ? "verified_artifact" : "unavailable_in_repo"} />
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[740px] text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Learning Rate</th>
                <th className="py-2 pr-3">Batch Size</th>
                <th className="py-2 pr-3">Weight Decay</th>
                <th className="py-2 pr-3">Max Length</th>
                <th className="py-2 pr-3">Epochs</th>
                <th className="py-2">Baseline / Alternative Tuning Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              {transformerConfigs.map((item) => {
                const cfg = item.config || {};
                const isMbert = item.model_id === "mbert";
                return (
                  <tr key={item.model_id}>
                    <td className="py-2.5 pr-3 font-medium text-slate-900 dark:text-white">
                      {item.model_name}
                    </td>
                    <td className="py-2.5 pr-3 font-mono">{String(cfg.learning_rate ?? "—")}</td>
                    <td className="py-2.5 pr-3 font-mono">{String(cfg.batch_size ?? "—")}</td>
                    <td className="py-2.5 pr-3 font-mono">{String(cfg.weight_decay ?? "—")}</td>
                    <td className="py-2.5 pr-3 font-mono">{String(cfg.max_length ?? "—")}</td>
                    <td className="py-2.5 pr-3 font-mono">{String(cfg.num_epochs ?? "—")}</td>
                    <td className="py-2.5">
                      <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-600 dark:text-emerald-300">
                        Baseline Verified
                      </span>
                      <span className="ml-2 text-[11px] text-slate-500 dark:text-slate-400">
                        {isMbert
                          ? "LR 1e-5 & 3e-5 trials historically executed (outputs unavailable in repo)"
                          : "Planned tuning not saved in repo (no fabricated scores)"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
