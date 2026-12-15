import { useRef, useState } from "react";
import { Download, GitCompare, Loader2, StopCircle } from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import type { CompareResponse, ModelId } from "../types/api";
import { ALL_MODEL_IDS, EXAMPLE_PRESETS, MODEL_LABELS, formatMs } from "../utils/formatters";
import { downloadCsv, downloadJson } from "../utils/export";
import {
  ErrorBanner,
  NoticeBanner,
  PageHeader,
  SentimentBadge,
  StatusPill,
} from "../components/common/UiPrimitives";
import { ModelMultiSelect } from "../components/predictions/ModelSelector";
import { ScoreChart } from "../components/predictions/ScoreChart";
import { useToast } from "../context/ToastContext";

export function ModelComparisonPage() {
  const [text, setText] = useState("Ye movie bahut acchi hai");
  const [selectedModels, setSelectedModels] = useState<ModelId[]>([...ALL_MODEL_IDS]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<CompareResponse | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const { pushToast } = useToast();

  const handleCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Please enter text to compare.");
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const res = await dashboardApi.compareModels(
        { text: trimmed, model_ids: selectedModels },
        controller.signal
      );
      setData(res);
      pushToast({
        type: res.summary.failed_count > 0 ? "warning" : "success",
        title: `Compared ${res.summary.successful_count}/${res.summary.requested_count} models`,
        message: res.summary.majority_label
          ? `Majority prediction: ${res.summary.majority_label}`
          : "No strict majority (tie or failures)",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Comparison failed";
      setError(msg);
      pushToast({ type: "error", title: "Comparison Failed", message: msg });
    } finally {
      setLoading(false);
    }
  };

  const handleExportCsv = () => {
    if (!data) return;
    downloadCsv(
      "model_comparison_results.csv",
      [
        "model_id",
        "model_name",
        "status",
        "predicted_label",
        "label_id",
        "score_type",
        "neg_score",
        "neu_score",
        "pos_score",
        "loading_ms",
        "inference_ms",
        "total_ms",
      ],
      data.results.map((r) => [
        r.model_id,
        r.model_name,
        r.status,
        r.prediction.label,
        r.prediction.label_id,
        r.prediction.score_type,
        r.prediction.scores?.negative,
        r.prediction.scores?.neutral,
        r.prediction.scores?.positive,
        r.timing.model_loading_ms,
        r.timing.inference_ms,
        r.timing.total_ms,
      ])
    );
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Multi-Model Comparison"
        description="Compare predictions across all five trained architectures on one Hinglish sentence in a single request."
        actions={
          data && (
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => downloadJson("model_comparison_results.json", data)}
                className="btn-secondary text-xs"
              >
                <Download className="h-3.5 w-3.5" />
                JSON
              </button>
              <button type="button" onClick={handleExportCsv} className="btn-secondary text-xs">
                <Download className="h-3.5 w-3.5" />
                CSV
              </button>
            </div>
          )
        }
      />

      <form onSubmit={handleCompare} className="card-surface space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="compare-text" className="text-xs font-medium text-slate-700 dark:text-slate-300">
            Input Sentence ({text.length}/2000)
          </label>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => setText(p.text)}
                className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-navy-850 dark:text-slate-300"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="compare-text"
          rows={2}
          maxLength={2000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="input-control"
        />

        <ModelMultiSelect selected={selectedModels} onChange={setSelectedModels} disabled={loading} />

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button type="submit" disabled={loading || !text.trim()} className="btn-primary">
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Sequential Comparison...
              </>
            ) : (
              <>
                <GitCompare className="h-4 w-4" />
                Compare {selectedModels.length} Models
              </>
            )}
          </button>
          {loading && (
            <button type="button" onClick={() => abortRef.current?.abort()} className="btn-secondary">
              <StopCircle className="h-4 w-4" />
              Cancel
            </button>
          )}
          <span className="text-xs text-slate-500 dark:text-slate-400">
            5-model CPU comparison takes ~15–25 seconds when transformers are cached locally.
          </span>
        </div>
      </form>

      {error && <ErrorBanner title="Comparison Error" message={error} />}

      {data && (
        <div className="space-y-6">
          {/* Summary Strip */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Models Succeeded / Failed</p>
              <p className="mt-1 text-xl font-semibold">
                <span className="text-emerald-500">{data.summary.successful_count}</span>
                {" / "}
                <span className={data.summary.failed_count > 0 ? "text-rose-500" : "text-slate-400"}>
                  {data.summary.failed_count}
                </span>
                <span className="ml-1 text-xs font-normal text-slate-500">
                  (of {data.summary.requested_count})
                </span>
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Majority Prediction</p>
              <div className="mt-1.5">
                <SentimentBadge sentiment={data.summary.majority_label} size="md" />
              </div>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Model Agreement</p>
              <p className="mt-1 text-xl font-semibold">
                {data.summary.agreement_ratio !== null
                  ? `${(data.summary.agreement_ratio * 100).toFixed(0)}%`
                  : "N/A"}
                <span className="ml-2 text-xs font-normal text-slate-500">
                  {data.summary.unanimous_agreement ? "Unanimous" : "Split"}
                </span>
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Prediction Distribution</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5 text-xs">
                {Object.entries(data.summary.prediction_distribution).map(([lbl, cnt]) => (
                  <span
                    key={lbl}
                    className="rounded border border-slate-200 px-2 py-0.5 capitalize dark:border-slate-700"
                  >
                    {lbl}: <strong>{cnt}</strong>
                  </span>
                ))}
              </div>
            </div>
          </div>

          <NoticeBanner
            variant="info"
            title="Score Scale Comparability Warning"
            items={[data.summary.score_comparability_warning]}
          />

          {/* Comparison Table */}
          <div className="card-surface p-5">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Side-by-Side Model Results
            </h2>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[700px] text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <tr>
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 pr-4">Status</th>
                    <th className="py-2 pr-4">Prediction</th>
                    <th className="py-2 pr-4">Score Type</th>
                    <th className="py-2 pr-4">Neg / Neu / Pos</th>
                    <th className="py-2 pr-4">Load Time</th>
                    <th className="py-2">Inference Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                  {data.results.map((r) => (
                    <tr key={r.model_id}>
                      <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-white">
                        {MODEL_LABELS[r.model_id] || r.model_name}
                      </td>
                      <td className="py-2.5 pr-4">
                        <StatusPill status={r.status} />
                      </td>
                      <td className="py-2.5 pr-4">
                        {r.status === "success" ? (
                          <SentimentBadge sentiment={r.prediction.label} />
                        ) : (
                          <span className="text-rose-500">{r.error?.message || "Failed"}</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-4 font-mono">{r.prediction.score_type}</td>
                      <td className="py-2.5 pr-4 font-mono">
                        {r.prediction.scores
                          ? `${r.prediction.scores.negative.toFixed(3)} / ${r.prediction.scores.neutral.toFixed(3)} / ${r.prediction.scores.positive.toFixed(3)}`
                          : "—"}
                      </td>
                      <td className="py-2.5 pr-4 font-mono">{formatMs(r.timing.model_loading_ms)}</td>
                      <td className="py-2.5 font-mono">{formatMs(r.timing.inference_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Individual Model Cards & Charts */}
          <div className="grid gap-4 md:grid-cols-2">
            {data.results.map((r) => (
              <div key={r.model_id} className="card-surface p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                      {r.model_name}
                    </h3>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400">
                      Load: {formatMs(r.timing.model_loading_ms)} · Inf: {formatMs(r.timing.inference_ms)}
                    </p>
                  </div>
                  {r.status === "success" ? (
                    <SentimentBadge sentiment={r.prediction.label} size="md" />
                  ) : (
                    <StatusPill status={r.status} />
                  )}
                </div>
                {r.status === "success" ? (
                  <ScoreChart scores={r.prediction.scores} scoreType={r.prediction.score_type} height={155} />
                ) : (
                  <ErrorBanner title={r.error?.code || "Model Failed"} message={r.error?.message || "Unavailable"} />
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
