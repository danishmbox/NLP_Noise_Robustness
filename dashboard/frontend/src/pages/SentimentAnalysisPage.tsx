import { useRef, useState } from "react";
import { Loader2, RotateCcw, Send, StopCircle } from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import type { ModelId, SentimentLabel, StandardPredictionResponse } from "../types/api";
import {
  ALL_MODEL_IDS,
  EXAMPLE_PRESETS,
  MODEL_LABELS,
  formatMs,
} from "../utils/formatters";
import {
  ErrorBanner,
  PageHeader,
  SentimentBadge,
  StatusPill,
} from "../components/common/UiPrimitives";
import { ScoreChart } from "../components/predictions/ScoreChart";
import { useToast } from "../context/ToastContext";

export function SentimentAnalysisPage() {
  const [text, setText] = useState("Ye movie bahut acchi hai");
  const [modelId, setModelId] = useState<ModelId>("muril");
  const [expectedSentiment, setExpectedSentiment] = useState<SentimentLabel | "">("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<StandardPredictionResponse | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const { pushToast } = useToast();

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Please enter a Hinglish sentence to analyze.");
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const res = await dashboardApi.predictSingle(
        { model_id: modelId, text: trimmed },
        controller.signal
      );
      setResult(res);
      pushToast({
        type: "success",
        title: `${MODEL_LABELS[modelId]} prediction complete`,
        message: `Predicted ${res.prediction.label} in ${formatMs(res.timing.inference_ms)}`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Prediction failed";
      setError(msg);
      pushToast({ type: "error", title: "Inference Error", message: msg });
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    abortRef.current?.abort();
    setText("");
    setExpectedSentiment("");
    setResult(null);
    setError(null);
  };

  const matchesExpected =
    result && expectedSentiment && result.prediction.label
      ? result.prediction.label === expectedSentiment
      : null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Sentiment Analysis"
        description="Single-model live inference on Hindi-English code-mixed text using trained LinearSVC pipelines or fine-tuned transformers."
      />

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Input Form */}
        <form onSubmit={handleAnalyze} className="card-surface space-y-4 p-5 lg:col-span-5">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Example Presets
            </label>
            <div className="flex flex-wrap gap-1.5">
              {EXAMPLE_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    setText(preset.text);
                    setExpectedSentiment(preset.expectedSentiment);
                  }}
                  className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-navy-850 dark:text-slate-300 dark:hover:bg-navy-800"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label htmlFor="single-text" className="text-xs font-medium text-slate-700 dark:text-slate-300">
                Hinglish Sentence
              </label>
              <span
                className={`text-xs font-mono ${
                  text.length > 2000 ? "text-rose-500" : "text-slate-500 dark:text-slate-400"
                }`}
              >
                {text.length} / 2000
              </span>
            </div>
            <textarea
              id="single-text"
              rows={4}
              value={text}
              maxLength={2000}
              onChange={(e) => setText(e.target.value)}
              placeholder="Enter Romanized Hindi-English text (e.g., Ye movie bahut acchi hai)..."
              className="input-control resize-y"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="single-model" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                Trained Model
              </label>
              <select
                id="single-model"
                value={modelId}
                onChange={(e) => setModelId(e.target.value as ModelId)}
                className="input-control"
              >
                {ALL_MODEL_IDS.map((id) => (
                  <option key={id} value={id}>
                    {MODEL_LABELS[id]}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="single-expected" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
                Expected Sentiment (Optional)
              </label>
              <select
                id="single-expected"
                value={expectedSentiment}
                onChange={(e) => setExpectedSentiment(e.target.value as SentimentLabel | "")}
                className="input-control"
              >
                <option value="">None (Unlabelled)</option>
                <option value="positive">Positive (2)</option>
                <option value="neutral">Neutral (1)</option>
                <option value="negative">Negative (0)</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-2">
            <button type="submit" disabled={loading || !text.trim()} className="btn-primary flex-1">
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running Inference...
                </>
              ) : (
                <>
                  <Send className="h-4 w-4" />
                  Analyze Sentiment
                </>
              )}
            </button>
            {loading && (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="btn-secondary"
              >
                <StopCircle className="h-4 w-4" />
                Cancel
              </button>
            )}
            <button type="button" onClick={handleReset} className="btn-secondary">
              <RotateCcw className="h-4 w-4" />
              Reset
            </button>
          </div>

          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            First request for an uncached transformer loads the checkpoint lazily (~2–10s from local cache).
          </p>
        </form>

        {/* Output Panel */}
        <div className="space-y-4 lg:col-span-7">
          {error && <ErrorBanner title="Inference Failed" message={error} />}

          {!result && !loading && !error && (
            <div className="card-surface flex h-full min-h-[300px] flex-col items-center justify-center p-8 text-center">
              <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
                Ready for Live Single-Model Inference
              </p>
              <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">
                Select one of the five trained models and click Analyze Sentiment to view genuine model predictions, class scores, and execution timings.
              </p>
            </div>
          )}

          {loading && (
            <div className="card-surface flex min-h-[300px] flex-col items-center justify-center p-8 text-center">
              <Loader2 className="h-8 w-8 animate-spin text-indigo-500" />
              <p className="mt-3 text-sm font-medium text-slate-800 dark:text-slate-200">
                Executing live inference on {MODEL_LABELS[modelId]}...
              </p>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Express Gateway → FastAPI Model Server (CPU / Lazy Cache)
              </p>
            </div>
          )}

          {result && !loading && (
            <div className="card-surface space-y-5 p-5">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-4 dark:border-slate-800">
                <div>
                  <p className="text-xs text-slate-500 dark:text-slate-400">Selected Model</p>
                  <h2 className="text-lg font-semibold text-slate-900 dark:text-white">
                    {result.model_name}
                  </h2>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <StatusPill status={result.status} />
                  <SentimentBadge sentiment={result.prediction.label} size="md" />
                  {matchesExpected !== null && (
                    <span
                      className={`rounded-md px-2 py-1 text-xs font-medium ${
                        matchesExpected
                          ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                          : "bg-rose-500/15 text-rose-600 dark:text-rose-400"
                      }`}
                    >
                      {matchesExpected ? "Matches Expected" : `Expected ${expectedSentiment}`}
                    </span>
                  )}
                </div>
              </div>

              <ScoreChart
                scores={result.prediction.scores}
                scoreType={result.prediction.score_type}
                title="Class Score Breakdown"
              />

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Label ID</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {result.prediction.label_id ?? "—"}
                  </p>
                </div>
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Model Loading</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {formatMs(result.timing.model_loading_ms)}
                  </p>
                </div>
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Inference Time</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {formatMs(result.timing.inference_ms)}
                  </p>
                </div>
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Total Request</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {formatMs(result.timing.total_ms)}
                  </p>
                </div>
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Device / Cache</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {result.metadata.device || "—"} ({result.metadata.cache_hit ? "hit" : "cold"})
                  </p>
                </div>
                <div className="card-subtle p-3">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Revision / Tokens</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold">
                    {result.metadata.model_revision || "main"} /{" "}
                    {result.metadata.token_count ?? "N/A"}
                  </p>
                </div>
              </div>

              {result.prediction.score_note && (
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Note: {result.prediction.score_note}
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
