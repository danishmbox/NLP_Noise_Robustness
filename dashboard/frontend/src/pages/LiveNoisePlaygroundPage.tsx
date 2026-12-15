import { useRef, useState } from "react";
import {
  CheckCircle2,
  Download,
  FlaskConical,
  Loader2,
  RotateCcw,
  Sparkles,
  StopCircle,
  XCircle,
} from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import type {
  ModelId,
  NoiseGenerateResponse,
  NoiseMode,
  NoiseSeverity,
  SentimentLabel,
  WithNoiseResponse,
} from "../types/api";
import {
  ALL_MODEL_IDS,
  EXAMPLE_PRESETS,
  MODEL_LABELS,
  computeWordDiff,
  formatMs,
} from "../utils/formatters";
import { downloadJson } from "../utils/export";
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

const SEVERITIES: Array<{ value: NoiseSeverity; label: string }> = [
  { value: 0.05, label: "5% (0.05)" },
  { value: 0.1, label: "10% (0.10)" },
  { value: 0.15, label: "15% (0.15)" },
  { value: 0.2, label: "20% (0.20)" },
];

export function LiveNoisePlaygroundPage() {
  const [text, setText] = useState("Ye movie bahut acchi hai lekin climax thoda slow tha");
  const [noiseMode, setNoiseMode] = useState<NoiseMode>("typo");
  const [manualNoisyText, setManualNoisyText] = useState("Ye movi bht achi h lkn clmx thda slw tha");
  const [severity, setSeverity] = useState<NoiseSeverity>(0.15);
  const [seed, setSeed] = useState<number>(42);
  const [selectedModels, setSelectedModels] = useState<ModelId[]>([...ALL_MODEL_IDS]);
  const [expectedSentiment, setExpectedSentiment] = useState<SentimentLabel | "">("positive");

  const [generatingNoise, setGeneratingNoise] = useState(false);
  const [generatedPreview, setGeneratedPreview] = useState<NoiseGenerateResponse | null>(null);
  const [runningAnalysis, setRunningAnalysis] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<WithNoiseResponse | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const { pushToast } = useToast();

  const isAutomaticMode = noiseMode === "typo" || noiseMode === "transliteration";

  const handleGenerateNoise = async () => {
    if (!text.trim() || !isAutomaticMode) return;
    setGeneratingNoise(true);
    setError(null);
    try {
      const gen = await dashboardApi.generateNoise({
        text: text.trim(),
        noise_type: noiseMode,
        severity,
        seed,
      });
      setGeneratedPreview(gen);
      pushToast({
        type: gen.text_changed ? "success" : "info",
        title: "Noise Generated",
        message: gen.text_changed
          ? `Applied ${noiseMode} noise at ${(severity * 100).toFixed(0)}% (seed ${seed})`
          : "Generated text matched input at this severity/tokenization",
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to generate noise";
      setError(msg);
    } finally {
      setGeneratingNoise(false);
    }
  };

  const handleAnalyzeAll = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Original Hinglish sentence is required.");
      return;
    }
    if (noiseMode === "manual" && !manualNoisyText.trim()) {
      setError("Manual noisy sentence is required when Manual mode is selected.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setRunningAnalysis(true);
    setError(null);
    try {
      const res = await dashboardApi.predictWithNoise(
        {
          text: trimmed,
          noise_mode: noiseMode,
          noisy_text: noiseMode === "manual" ? manualNoisyText.trim() : null,
          severity: isAutomaticMode ? severity : null,
          seed,
          model_ids: selectedModels,
          expected_sentiment: expectedSentiment || null,
        },
        controller.signal
      );
      setResult(res);
      pushToast({
        type: res.summary.failed_models > 0 ? "warning" : "success",
        title: `Analyzed ${res.summary.comparable_models}/${res.summary.requested_models} models`,
        message: `Unchanged predictions: ${res.summary.unchanged_predictions_count}/${res.summary.comparable_models}`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Clean vs noisy comparison failed";
      setError(msg);
      pushToast({ type: "error", title: "Playground Error", message: msg });
    } finally {
      setRunningAnalysis(false);
    }
  };

  const handleReset = () => {
    abortRef.current?.abort();
    setResult(null);
    setGeneratedPreview(null);
    setError(null);
  };

  const displayedOriginal = result?.noise_info.original_text ?? text;
  const displayedNoisy =
    result?.noise_info.noisy_text ??
    (noiseMode === "manual"
      ? manualNoisyText
      : noiseMode === "clean"
      ? text
      : generatedPreview?.noisy_text ?? null);

  const diff =
    displayedNoisy !== null ? computeWordDiff(displayedOriginal, displayedNoisy) : null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Live Noise Robustness Playground"
        description="Test clean vs noisy Hinglish text across all five models simultaneously using identical inputs generated via src/noise/engine.py."
        badge={
          <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 text-xs font-medium text-violet-600 dark:text-violet-300">
            Live Research Demo
          </span>
        }
        actions={
          result && (
            <button
              type="button"
              onClick={() => downloadJson("clean_vs_noisy_comparison.json", result)}
              className="btn-secondary text-xs"
            >
              <Download className="h-3.5 w-3.5" />
              Download Response JSON
            </button>
          )
        }
      />

      {/* Input & Controls Panel */}
      <form onSubmit={handleAnalyzeAll} className="card-surface space-y-5 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
            Example Presets
          </span>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setText(p.text);
                  setManualNoisyText(p.manualNoisy);
                  setExpectedSentiment(p.expectedSentiment);
                  setGeneratedPreview(null);
                }}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-navy-850 dark:text-slate-300"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <div>
            <div className="mb-1.5 flex justify-between text-xs font-medium text-slate-700 dark:text-slate-300">
              <label htmlFor="pg-orig">Original Clean Hinglish Sentence</label>
              <span className="font-mono text-slate-500">{text.length}/2000</span>
            </div>
            <textarea
              id="pg-orig"
              rows={3}
              maxLength={2000}
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setGeneratedPreview(null);
              }}
              className="input-control"
            />
          </div>

          <div>
            <label htmlFor="pg-noisy" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              {noiseMode === "manual"
                ? "Manual Noisy Sentence"
                : isAutomaticMode
                ? "Automatic Noise Preview (Generated on Backend)"
                : "Clean-Only Comparison (No Perturbation)"}
            </label>
            {noiseMode === "manual" ? (
              <textarea
                id="pg-noisy"
                rows={3}
                maxLength={2000}
                value={manualNoisyText}
                onChange={(e) => setManualNoisyText(e.target.value)}
                placeholder="Type your own noisy Hinglish variant..."
                className="input-control"
              />
            ) : (
              <div className="card-subtle min-h-[78px] p-3 text-sm">
                {displayedNoisy ? (
                  <p className="font-mono text-xs text-slate-800 dark:text-slate-200">
                    {displayedNoisy}
                  </p>
                ) : (
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Click <strong>Generate Noise</strong> to preview, or click <strong>Analyze All Models</strong> to generate once and evaluate all selected models.
                  </p>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Mode, Severity, Seed, Expected */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label htmlFor="pg-mode" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Noise Mode
            </label>
            <select
              id="pg-mode"
              value={noiseMode}
              onChange={(e) => {
                setNoiseMode(e.target.value as NoiseMode);
                setGeneratedPreview(null);
              }}
              className="input-control"
            >
              <option value="typo">Typographical Noise (QWERTY)</option>
              <option value="transliteration">Transliteration Noise (Hinglish)</option>
              <option value="manual">Manual Noisy Text</option>
              <option value="clean">Clean Only (Baseline Check)</option>
            </select>
          </div>

          <div>
            <label htmlFor="pg-sev" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Severity Level
            </label>
            <select
              id="pg-sev"
              disabled={!isAutomaticMode}
              value={severity}
              onChange={(e) => {
                setSeverity(Number(e.target.value) as NoiseSeverity);
                setGeneratedPreview(null);
              }}
              className="input-control disabled:opacity-50"
            >
              {SEVERITIES.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="pg-seed" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Random Seed
            </label>
            <input
              id="pg-seed"
              type="number"
              min={0}
              value={seed}
              onChange={(e) => {
                setSeed(Number(e.target.value) || 42);
                setGeneratedPreview(null);
              }}
              className="input-control font-mono"
            />
          </div>

          <div>
            <label htmlFor="pg-exp" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Expected Sentiment (Optional)
            </label>
            <select
              id="pg-exp"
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

        <ModelMultiSelect selected={selectedModels} onChange={setSelectedModels} disabled={runningAnalysis} />

        <div className="flex flex-wrap items-center gap-2.5 pt-1">
          {isAutomaticMode && (
            <button
              type="button"
              disabled={generatingNoise || runningAnalysis || !text.trim()}
              onClick={handleGenerateNoise}
              className="btn-secondary"
            >
              {generatingNoise ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4 text-cyan-500" />
              )}
              Generate Noise
            </button>
          )}
          <button type="submit" disabled={runningAnalysis || !text.trim()} className="btn-primary">
            {runningAnalysis ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Evaluating {selectedModels.length} Models...
              </>
            ) : (
              <>
                <FlaskConical className="h-4 w-4" />
                Analyze All Selected Models
              </>
            )}
          </button>
          {runningAnalysis && (
            <button type="button" onClick={() => abortRef.current?.abort()} className="btn-secondary">
              <StopCircle className="h-4 w-4" />
              Cancel
            </button>
          )}
          <button type="button" onClick={handleReset} className="btn-secondary">
            <RotateCcw className="h-4 w-4" />
            Reset
          </button>
        </div>
      </form>

      {error && <ErrorBanner title="Playground Error" message={error} />}

      {/* Side-by-Side Token Difference Visualization */}
      {diff && (
        <div className="card-surface p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Shared Clean vs Noisy Input Pair (Identical Across All Models)
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              {result?.noise_info.text_changed || generatedPreview?.text_changed
                ? "Perturbations highlighted"
                : "No character/word change realized"}
            </span>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="card-subtle p-3.5">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Original Input
              </p>
              <div className="flex flex-wrap gap-1.5 text-sm">
                {diff.origTokens.map((tok, i) => (
                  <span
                    key={i}
                    className={`rounded px-1.5 py-0.5 font-mono text-xs ${
                      tok.changed
                        ? "bg-cyan-500/15 text-cyan-700 dark:text-cyan-300"
                        : "text-slate-800 dark:text-slate-200"
                    }`}
                  >
                    {tok.word}
                  </span>
                ))}
              </div>
            </div>
            <div className="card-subtle p-3.5">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Noisy Input ({noiseMode})
              </p>
              <div className="flex flex-wrap gap-1.5 text-sm">
                {diff.noisyTokens.map((tok, i) => (
                  <span
                    key={i}
                    className={`rounded px-1.5 py-0.5 font-mono text-xs ${
                      tok.changed
                        ? "bg-amber-500/20 text-amber-700 ring-1 ring-amber-500/30 dark:text-amber-300"
                        : "text-slate-800 dark:text-slate-200"
                    }`}
                  >
                    {tok.word}
                  </span>
                ))}
              </div>
            </div>
          </div>
          {(result?.noise_info.perturbation_stats || generatedPreview?.perturbation_stats) && (
            <div className="flex flex-wrap gap-4 text-xs text-slate-500 dark:text-slate-400">
              <span>
                Changed words:{" "}
                <strong className="text-slate-800 dark:text-slate-200">
                  {String(
                    (result?.noise_info.perturbation_stats ?? generatedPreview?.perturbation_stats)
                      ?.changed_word_count ?? "—"
                  )}
                </strong>
              </span>
              <span>
                Realized word mod ratio:{" "}
                <strong className="text-slate-800 dark:text-slate-200">
                  {String(
                    (result?.noise_info.perturbation_stats ?? generatedPreview?.perturbation_stats)
                      ?.realized_word_modification_ratio ?? "—"
                  )}
                </strong>
              </span>
              <span>
                Char diffs:{" "}
                <strong className="text-slate-800 dark:text-slate-200">
                  {String(
                    (result?.noise_info.perturbation_stats ?? generatedPreview?.perturbation_stats)
                      ?.realized_char_diff_count ?? "—"
                  )}
                </strong>
              </span>
            </div>
          )}
        </div>
      )}

      {/* Results Summary & Table */}
      {result && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Prediction Stability</p>
              <p className="mt-1 text-2xl font-semibold">
                {result.summary.prediction_stability_ratio !== null
                  ? `${(result.summary.prediction_stability_ratio * 100).toFixed(0)}%`
                  : "N/A"}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {result.summary.unchanged_predictions_count} unchanged /{" "}
                {result.summary.comparable_models} comparable
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Changed Under Noise</p>
              <p className="mt-1 text-2xl font-semibold text-amber-500">
                {result.summary.changed_predictions_count}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Successful models: {result.summary.successful_models}/
                {result.summary.requested_models}
              </p>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Clean Distribution</p>
              <div className="mt-2 flex flex-wrap gap-1.5 text-xs">
                {Object.entries(result.summary.original_prediction_distribution).map(([k, v]) => (
                  <span key={k} className="rounded border border-slate-200 px-2 py-0.5 capitalize dark:border-slate-700">
                    {k}: <strong>{v}</strong>
                  </span>
                ))}
              </div>
            </div>
            <div className="card-surface p-4">
              <p className="text-xs text-slate-500 dark:text-slate-400">Noisy Distribution</p>
              <div className="mt-2 flex flex-wrap gap-1.5 text-xs">
                {Object.entries(result.summary.noisy_prediction_distribution).map(([k, v]) => (
                  <span key={k} className="rounded border border-slate-200 px-2 py-0.5 capitalize dark:border-slate-700">
                    {k}: <strong>{v}</strong>
                  </span>
                ))}
              </div>
            </div>
          </div>

          <NoticeBanner
            variant="info"
            title="Scientific Interpretation Caveats"
            items={result.summary.caveats}
          />

          <div className="card-surface p-5">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Clean vs Noisy Model Comparison Table
            </h2>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[780px] text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Original</th>
                    <th className="py-2 pr-3">Noisy</th>
                    <th className="py-2 pr-3">Stability</th>
                    {result.summary.expected_sentiment && <th className="py-2 pr-3">Correctness</th>}
                    <th className="py-2 pr-3">Score Type</th>
                    <th className="py-2">Orig / Noisy Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                  {result.results.map((r) => (
                    <tr key={r.model_id}>
                      <td className="py-2.5 pr-3 font-medium text-slate-900 dark:text-white">
                        {MODEL_LABELS[r.model_id] || r.model_name}
                      </td>
                      <td className="py-2.5 pr-3">
                        <StatusPill status={r.status} />
                      </td>
                      <td className="py-2.5 pr-3">
                        <SentimentBadge sentiment={r.original.prediction.label} />
                      </td>
                      <td className="py-2.5 pr-3">
                        <SentimentBadge sentiment={r.noisy?.prediction.label} />
                      </td>
                      <td className="py-2.5 pr-3">
                        {r.prediction_changed === null ? (
                          "—"
                        ) : r.prediction_changed ? (
                          <span className="font-medium text-amber-500">Flipped</span>
                        ) : (
                          <span className="font-medium text-emerald-500">Unchanged</span>
                        )}
                      </td>
                      {result.summary.expected_sentiment && (
                        <td className="py-2.5 pr-3">
                          <div className="flex items-center gap-2">
                            {r.original_correct ? (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 text-rose-500" />
                            )}
                            <span>→</span>
                            {r.noisy_correct ? (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 text-rose-500" />
                            )}
                          </div>
                        </td>
                      )}
                      <td className="py-2.5 pr-3 font-mono">{r.original.prediction.score_type}</td>
                      <td className="py-2.5 font-mono">
                        {formatMs(r.original.timing.inference_ms)} /{" "}
                        {formatMs(r.noisy?.timing.inference_ms)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {result.results.map((r) => (
              <div key={r.model_id} className="card-surface p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    {r.model_name}
                  </h3>
                  <div className="flex items-center gap-1.5">
                    <SentimentBadge sentiment={r.original.prediction.label} />
                    <span className="text-xs text-slate-400">→</span>
                    <SentimentBadge sentiment={r.noisy?.prediction.label} />
                  </div>
                </div>
                {r.comparable && r.noisy ? (
                  <div className="grid gap-3 sm:grid-cols-2">
                    <ScoreChart
                      title="Clean"
                      scores={r.original.prediction.scores}
                      scoreType={r.original.prediction.score_type}
                      height={145}
                    />
                    <ScoreChart
                      title="Noisy"
                      scores={r.noisy.prediction.scores}
                      scoreType={r.noisy.prediction.score_type}
                      height={145}
                    />
                  </div>
                ) : (
                  <ErrorBanner
                    title={r.error?.code || "Model Failed"}
                    message={r.error?.message || "Prediction unavailable"}
                  />
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
