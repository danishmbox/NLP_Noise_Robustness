import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Cpu, Loader2, Play, RefreshCw } from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import type { ModelId, StandardPredictionResponse } from "../types/api";
import { MODEL_LABELS, formatMs } from "../utils/formatters";
import {
  ErrorBanner,
  KpiCard,
  PageHeader,
  SentimentBadge,
  SkeletonCard,
  StatusPill,
} from "../components/common/UiPrimitives";
import { useToast } from "../context/ToastContext";

const TEST_SENTENCE = "Ye movie bahut acchi hai";

export function ModelStatusPage() {
  const [testingModel, setTestingModel] = useState<ModelId | null>(null);
  const [testResults, setTestResults] = useState<
    Partial<Record<ModelId, StandardPredictionResponse>>
  >({});
  const { pushToast } = useToast();

  const healthQuery = useQuery({
    queryKey: ["gateway-health"],
    queryFn: ({ signal }) => dashboardApi.getHealth(signal),
    staleTime: 30_000,
  });

  const modelsQuery = useQuery({
    queryKey: ["models-registry"],
    queryFn: ({ signal }) => dashboardApi.listModels(signal),
    staleTime: 30_000,
  });

  const statusQuery = useQuery({
    queryKey: ["models-status"],
    queryFn: ({ signal }) => dashboardApi.getModelsStatus(signal),
    staleTime: 10_000,
  });

  const handleRefreshAll = async () => {
    await Promise.all([
      healthQuery.refetch(),
      modelsQuery.refetch(),
      statusQuery.refetch(),
    ]);
    pushToast({ type: "info", title: "Status Refreshed", message: "Updated model cache and gateway health" });
  };

  const handleTestPredict = async (modelId: ModelId) => {
    setTestingModel(modelId);
    try {
      const res = await dashboardApi.predictSingle({ model_id: modelId, text: TEST_SENTENCE });
      setTestResults((prev) => ({ ...prev, [modelId]: res }));
      await statusQuery.refetch();
      pushToast({
        type: "success",
        title: `${MODEL_LABELS[modelId]} verified`,
        message: `Example output: ${res.prediction.label} (${formatMs(res.timing.inference_ms)})`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Test prediction failed";
      pushToast({ type: "error", title: `${MODEL_LABELS[modelId]} Test Failed`, message: msg });
    } finally {
      setTestingModel(null);
    }
  };

  if (modelsQuery.isLoading || statusQuery.isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard rows={3} />
        <SkeletonCard rows={5} />
      </div>
    );
  }

  if (modelsQuery.isError) {
    return (
      <ErrorBanner
        title="Unable to query model status"
        message={modelsQuery.error.message}
        onRetry={() => void handleRefreshAll()}
      />
    );
  }

  const health = healthQuery.data;
  const models = modelsQuery.data?.models ?? [];
  const statusMap = new Map((statusQuery.data?.models ?? []).map((s) => [s.model_id, s]));
  const device = statusQuery.data?.device ?? health?.model_server?.device;
  const cache = statusQuery.data?.cache ?? health?.model_server?.cache;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Status & Infrastructure"
        description="Live registry configuration, RAM cache occupancy (MAX_CACHED_TRANSFORMERS), and lazy-loading verification."
        actions={
          <button
            type="button"
            onClick={() => void handleRefreshAll()}
            disabled={statusQuery.isFetching || healthQuery.isFetching}
            className="btn-secondary"
          >
            <RefreshCw
              className={`h-4 w-4 ${statusQuery.isFetching ? "animate-spin" : ""}`}
            />
            Refresh Status
          </button>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Gateway Health"
          value={health?.status === "ok" ? "Online" : "Degraded"}
          sublabel={`Env: ${health?.gateway.environment ?? "unknown"}`}
          accent={health?.status === "ok" ? "emerald" : "amber"}
        />
        <KpiCard
          label="Inference Readiness"
          value={health?.model_server?.inference_readiness ?? "Unknown"}
          sublabel={health?.model_server?.configured_inference_mode ?? "hf_hub_private"}
          accent="cyan"
        />
        <KpiCard
          label="Execution Device"
          value={(device?.resolved_device ?? "cpu").toUpperCase()}
          sublabel={`PyTorch ${device?.torch_version ?? "N/A"}`}
          accent="indigo"
        />
        <KpiCard
          label="Loaded Transformers in RAM"
          value={`${cache?.cached_transformers.length ?? 0} / ${cache?.max_cached_transformers ?? 1}`}
          sublabel={`Active: ${cache?.cached_transformers.join(", ") || "None (lazy)"}`}
          icon={<Cpu className="h-4 w-4" />}
          accent="violet"
        />
      </div>

      <div className="card-surface p-5 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Registered Trained Models ({models.length})
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            HF Repository: <code>{modelsQuery.data?.hf_repo_id}</code> · Test Prediction uses clearly identified example:{" "}
            <code>&quot;{TEST_SENTENCE}&quot;</code>
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[880px] text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <tr>
                <th className="py-2 pr-3">Model ID</th>
                <th className="py-2 pr-3">Architecture</th>
                <th className="py-2 pr-3">Config</th>
                <th className="py-2 pr-3">RAM Cache</th>
                <th className="py-2 pr-3">Availability</th>
                <th className="py-2 pr-3">Score Type</th>
                <th className="py-2 pr-3">Revision</th>
                <th className="py-2 pr-3">Last Error</th>
                <th className="py-2">Test Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              {models.map((m) => {
                const live = statusMap.get(m.model_id);
                const cacheStatus = live?.cache_status ?? m.cache_status;
                const avail = live?.last_known_availability ?? m.last_known_availability;
                const lastErr = live?.last_error ?? m.last_error;
                const testOut = testResults[m.model_id];

                return (
                  <tr key={m.model_id}>
                    <td className="py-3 pr-3">
                      <p className="font-semibold text-slate-900 dark:text-white">{m.model_name}</p>
                      <code className="text-[11px] text-slate-500">{m.model_id}</code>
                    </td>
                    <td className="py-3 pr-3 max-w-[220px] text-slate-600 dark:text-slate-300">
                      {m.architecture}
                    </td>
                    <td className="py-3 pr-3">
                      <StatusPill status={m.configuration_status} />
                    </td>
                    <td className="py-3 pr-3">
                      <StatusPill status={cacheStatus} />
                    </td>
                    <td className="py-3 pr-3">
                      <StatusPill status={avail} />
                    </td>
                    <td className="py-3 pr-3 font-mono">{m.score_type}</td>
                    <td className="py-3 pr-3 font-mono">{m.revision}</td>
                    <td className="py-3 pr-3 max-w-[160px] truncate text-rose-500" title={lastErr || ""}>
                      {lastErr || "None"}
                    </td>
                    <td className="py-3">
                      <div className="flex flex-col gap-1.5">
                        <button
                          type="button"
                          disabled={testingModel !== null}
                          onClick={() => void handleTestPredict(m.model_id)}
                          className="btn-secondary py-1 px-2.5 text-xs"
                        >
                          {testingModel === m.model_id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Play className="h-3.5 w-3.5" />
                          )}
                          Test Predict
                        </button>
                        {testOut && (
                          <div className="flex items-center gap-1.5">
                            <SentimentBadge sentiment={testOut.prediction.label} />
                            <span className="font-mono text-[10px] text-slate-500">
                              {formatMs(testOut.timing.inference_ms)}
                            </span>
                          </div>
                        )}
                      </div>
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
