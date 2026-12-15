import { useEffect, useState } from "react";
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
import type { ModelId } from "../types/api";
import { ALL_MODEL_IDS, MODEL_LABELS, formatScore } from "../utils/formatters";
import {
  ErrorBanner,
  NoticeBanner,
  PageHeader,
  SkeletonCard,
  StatusPill,
} from "../components/common/UiPrimitives";
import { ConfusionMatrixGrid } from "../components/research/ConfusionMatrixGrid";

export function ModelPerformancePage() {
  const [selectedModel, setSelectedModel] = useState<ModelId>("muril");
  const [showPngImage, setShowPngImage] = useState(false);
  const [pngUrl, setPngUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!showPngImage) {
      setPngUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }
    const controller = new AbortController();
    let active = true;
    dashboardApi
      .fetchConfusionMatrixImageBlob(selectedModel, controller.signal)
      .then((blobUrl) => {
        if (!active) {
          URL.revokeObjectURL(blobUrl);
          return;
        }
        setPngUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return blobUrl;
        });
      })
      .catch(() => {
        if (active) setPngUrl(null);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [selectedModel, showPngImage]);

  const cleanQuery = useQuery({
    queryKey: ["research-clean-results"],
    queryFn: ({ signal }) => dashboardApi.getCleanResults(signal),
    staleTime: 5 * 60_000,
  });

  const perClassQuery = useQuery({
    queryKey: ["research-per-class"],
    queryFn: ({ signal }) => dashboardApi.getPerClassMetrics(signal),
    staleTime: 5 * 60_000,
  });

  const cmQuery = useQuery({
    queryKey: ["research-confusion-matrices"],
    queryFn: ({ signal }) => dashboardApi.getConfusionMatrices(signal),
    staleTime: 5 * 60_000,
  });

  const hpQuery = useQuery({
    queryKey: ["research-hyperparameters"],
    queryFn: ({ signal }) => dashboardApi.getHyperparameters(signal),
    staleTime: 5 * 60_000,
  });

  if (cleanQuery.isLoading || perClassQuery.isLoading || cmQuery.isLoading || hpQuery.isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard rows={3} />
        <SkeletonCard rows={5} />
      </div>
    );
  }

  if (cleanQuery.isError) {
    return (
      <ErrorBanner
        title="Failed to load clean evaluation metrics"
        message={cleanQuery.error.message}
        onRetry={() => cleanQuery.refetch()}
      />
    );
  }

  const cleanRows = cleanQuery.data?.data ?? [];
  const perClassRows = (perClassQuery.data?.data ?? []).filter((r) => r.model_id === selectedModel);
  const cmRecord = (cmQuery.data?.data ?? []).find((c) => c.model_id === selectedModel);
  const hpRecord = (hpQuery.data?.data ?? []).find((h) => h.model_id === selectedModel);

  const epochHistory = hpRecord?.epoch_history ?? null;
  const bestEpoch = epochHistory
    ? epochHistory.reduce((best, cur) => (cur.dev_macro_f1 > best.dev_macro_f1 ? cur : best), epochHistory[0])
    : null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Performance Evaluation"
        description="Verified clean development-set metrics, per-class P/R/F1 breakdown, confusion matrices, and epoch curves."
        badge={
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-xs font-medium text-emerald-600 dark:text-emerald-300">
            Evaluation Split: Dev (3,000 samples)
          </span>
        }
      />

      {/* Aggregate Comparison Table */}
      <div className="card-surface p-5">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
          Clean Development-Set Comparison (Baseline vs Transformers)
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[600px] text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Macro-F1</th>
                <th className="py-2 pr-4">Accuracy</th>
                <th className="py-2 pr-4">Weighted-F1</th>
                <th className="py-2">Samples</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              {cleanRows.map((r) => (
                <tr
                  key={r.model_id}
                  onClick={() => setSelectedModel(r.model_id)}
                  className={`cursor-pointer transition-colors hover:bg-slate-50 dark:hover:bg-navy-850 ${
                    selectedModel === r.model_id ? "bg-indigo-500/5" : ""
                  }`}
                >
                  <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-white">
                    {r.model_name}
                  </td>
                  <td className="py-2.5 pr-4">
                    <StatusPill status={r.data_status} />
                  </td>
                  <td className="py-2.5 pr-4 font-mono font-semibold">{formatScore(r.macro_f1)}</td>
                  <td className="py-2.5 pr-4 font-mono">{formatScore(r.accuracy)}</td>
                  <td className="py-2.5 pr-4 font-mono">{formatScore(r.weighted_f1)}</td>
                  <td className="py-2.5 font-mono">{r.sample_count ?? "Unavailable"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Model Selector & Detailed Breakdown */}
      <div className="card-surface flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex items-center gap-3">
          <label htmlFor="perf-model" className="text-xs font-medium text-slate-700 dark:text-slate-300">
            Inspect Detailed Metrics For:
          </label>
          <select
            id="perf-model"
            value={selectedModel}
            onChange={(e) => {
              setSelectedModel(e.target.value as ModelId);
              setShowPngImage(false);
            }}
            className="input-control w-auto py-1.5 text-xs"
          >
            {ALL_MODEL_IDS.map((id) => (
              <option key={id} value={id}>
                {MODEL_LABELS[id]}
              </option>
            ))}
          </select>
        </div>
        {hpRecord && (
          <div className="flex flex-wrap gap-3 text-xs text-slate-500 dark:text-slate-400">
            <span>
              Training Duration:{" "}
              <strong className="text-slate-800 dark:text-slate-200">
                {hpRecord.training_duration_seconds !== null
                  ? `${hpRecord.training_duration_seconds}s`
                  : "Unavailable"}
              </strong>
            </span>
            {bestEpoch && (
              <span>
                Best Checkpoint Epoch:{" "}
                <strong className="text-emerald-500">
                  Epoch {bestEpoch.epoch} (Macro-F1 {bestEpoch.dev_macro_f1.toFixed(4)})
                </strong>
              </span>
            )}
          </div>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Per-Class Metrics */}
        <div className="card-surface p-5">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Per-Class Precision, Recall, F1 & Support ({MODEL_LABELS[selectedModel]})
          </h3>
          {perClassRows.length === 0 ? (
            <div className="mt-4 card-subtle p-6 text-center text-xs text-slate-500">
              Per-class validation artifact unavailable in repository for {MODEL_LABELS[selectedModel]}.
            </div>
          ) : (
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 pr-3">Precision</th>
                    <th className="py-2 pr-3">Recall</th>
                    <th className="py-2 pr-3">F1</th>
                    <th className="py-2">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                  {perClassRows.map((row) => (
                    <tr key={row.sentiment}>
                      <td className="py-2.5 pr-3 font-medium capitalize text-slate-900 dark:text-white">
                        {row.sentiment}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">{formatScore(row.precision)}</td>
                      <td className="py-2.5 pr-3 font-mono">{formatScore(row.recall)}</td>
                      <td className="py-2.5 pr-3 font-mono font-semibold">{formatScore(row.f1)}</td>
                      <td className="py-2.5 font-mono">{row.support ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Confusion Matrix */}
        <div className="card-surface p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Confusion Matrix ({MODEL_LABELS[selectedModel]})
            </h3>
            {cmRecord?.image_available && (
              <button
                type="button"
                onClick={() => setShowPngImage((s) => !s)}
                className="btn-secondary py-1 px-2.5 text-xs"
              >
                {showPngImage ? "Show Interactive Grid" : "View Saved Plot PNG"}
              </button>
            )}
          </div>
          {showPngImage && cmRecord?.image_available && pngUrl ? (
            <img
              src={pngUrl}
              alt={`${MODEL_LABELS[selectedModel]} Confusion Matrix`}
              className="mx-auto max-h-80 rounded-lg border border-slate-200 dark:border-slate-800"
            />
          ) : (
            <ConfusionMatrixGrid
              matrix={cmRecord?.confusion_matrix}
              labels={cmRecord?.labels_order}
            />
          )}
        </div>
      </div>

      {/* Epoch Curves & Config */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card-surface p-5">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Epoch-Wise Validation Curve
          </h3>
          {epochHistory && epochHistory.length > 0 ? (
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer>
                <LineChart data={epochHistory} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      color: "#f8fafc",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line type="monotone" dataKey="dev_macro_f1" name="Dev Macro-F1" stroke="#8b5cf6" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="dev_accuracy" name="Dev Accuracy" stroke="#06b6d4" strokeWidth={2} />
                  <Line type="monotone" dataKey="dev_loss" name="Dev Loss" stroke="#f59e0b" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="mt-4 card-subtle p-6 text-center text-xs text-slate-500">
              Epoch history is applicable to iterative transformer training (not available for closed-form LinearSVC or missing artifacts).
            </div>
          )}
        </div>

        <div className="card-surface p-5">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Saved Model Configuration ({MODEL_LABELS[selectedModel]})
          </h3>
          {hpRecord?.config ? (
            <pre className="mt-3 max-h-64 overflow-auto rounded-lg bg-slate-950 p-3 font-mono text-xs text-slate-200">
              {JSON.stringify(hpRecord.config, null, 2)}
            </pre>
          ) : (
            <div className="mt-4 card-subtle p-6 text-center text-xs text-slate-500">
              Configuration JSON unavailable in repository for {MODEL_LABELS[selectedModel]}.
            </div>
          )}
        </div>
      </div>

      <NoticeBanner
        variant="warning"
        title="Clean Validation Artifact Notices"
        items={cleanQuery.data?.warnings ?? []}
      />
    </div>
  );
}
