import { useRef, useState } from "react";
import {
  Download,
  FileSpreadsheet,
  Loader2,
  Play,
  StopCircle,
  Upload,
} from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import type {
  DatasetEvaluationResponse,
  DatasetNoiseMode,
  ModelId,
  NoiseSeverity,
} from "../types/api";
import {
  MODEL_LABELS,
  formatMs,
  formatPercent,
  formatScore,
} from "../utils/formatters";
import { downloadJson } from "../utils/export";
import {
  ErrorBanner,
  NoticeBanner,
  PageHeader,
  StatusPill,
} from "../components/common/UiPrimitives";
import { ModelMultiSelect } from "../components/predictions/ModelSelector";
import { ConfusionMatrixGrid } from "../components/research/ConfusionMatrixGrid";
import { useToast } from "../context/ToastContext";

const MAX_FILE_BYTES = 2 * 1024 * 1024;
const MAX_ROWS_ALLOWED = 100;

export function CustomDatasetEvaluationPage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewLines, setPreviewLines] = useState<string[]>([]);
  const [estimatedRows, setEstimatedRows] = useState<number>(0);
  const [dragOver, setDragOver] = useState(false);

  const [selectedModels, setSelectedModels] = useState<ModelId[]>([
    "classical_baseline",
    "muril",
  ]);
  const [noiseMode, setNoiseMode] = useState<DatasetNoiseMode>("clean");
  const [severity, setSeverity] = useState<NoiseSeverity>(0.1);
  const [seed, setSeed] = useState<number>(42);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DatasetEvaluationResponse | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const { pushToast } = useToast();

  const handleFileSelect = async (chosen: File | null) => {
    setError(null);
    setResult(null);
    if (!chosen) {
      setFile(null);
      setPreviewLines([]);
      setEstimatedRows(0);
      return;
    }

    if (!chosen.name.toLowerCase().endsWith(".csv")) {
      setError("Only .csv files are supported for dataset evaluation.");
      return;
    }
    if (chosen.size > MAX_FILE_BYTES) {
      setError("Uploaded CSV exceeds the 2 MB maximum limit.");
      return;
    }

    const text = await chosen.text();
    const nonEmptyLines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (nonEmptyLines.length < 2) {
      setError("CSV must contain a header row and at least 1 data row.");
      return;
    }
    const rowCount = nonEmptyLines.length - 1;
    if (rowCount > MAX_ROWS_ALLOWED) {
      setError(`CSV has ${rowCount} rows, exceeding the backend limit of ${MAX_ROWS_ALLOWED} rows.`);
      return;
    }

    setFile(chosen);
    setPreviewLines(nonEmptyLines.slice(0, 6));
    setEstimatedRows(rowCount);
  };

  const handleDownloadSampleCsv = () => {
    const sample =
      "text,sentiment\n" +
      "Ye movie bahut acchi hai,positive\n" +
      "Mujhe ye movie bilkul pasand nahi aayi,negative\n" +
      "Movie kal release hogi,neutral\n" +
      "Acting kamaal ki thi aur songs mast the,positive\n" +
      "Time waste bakwaas film thi,negative\n";
    const blob = new Blob([sample], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "sentimix_sample_eval.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleEvaluate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please upload a labelled .csv file first.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const res = await dashboardApi.evaluateDatasetCsv(
        {
          file,
          model_ids: selectedModels,
          noise_mode: noiseMode,
          severity,
          seed,
        },
        controller.signal
      );
      setResult(res);
      pushToast({
        type: "success",
        title: "Dataset Evaluation Complete",
        message: `Evaluated ${res.total_rows} samples across ${res.results.length} models`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Evaluation failed";
      setError(msg);
      pushToast({ type: "error", title: "Dataset Evaluation Error", message: msg });
    } finally {
      setLoading(false);
    }
  };

  const hasTransformer = selectedModels.some(
    (m) => m === "muril" || m === "xlm_roberta" || m === "mbert"
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Custom Dataset Evaluation"
        description="Evaluate your own labelled Hinglish CSV dataset in memory without retaining uploaded files or touching held-out test.csv."
        actions={
          <div className="flex gap-2">
            <button type="button" onClick={handleDownloadSampleCsv} className="btn-secondary text-xs">
              <Download className="h-3.5 w-3.5" />
              Sample CSV
            </button>
            {result && (
              <button
                type="button"
                onClick={() => downloadJson("custom_dataset_evaluation.json", result)}
                className="btn-secondary text-xs"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON
              </button>
            )}
          </div>
        }
      />

      <form onSubmit={handleEvaluate} className="card-surface space-y-5 p-5">
        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const dropped = e.dataTransfer.files?.[0] ?? null;
            void handleFileSelect(dropped);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
            dragOver
              ? "border-indigo-500 bg-indigo-500/10"
              : "border-slate-300 hover:border-indigo-400 dark:border-slate-700 dark:hover:border-indigo-500"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => void handleFileSelect(e.target.files?.[0] ?? null)}
          />
          <Upload className="h-7 w-7 text-indigo-500" />
          <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-200">
            {file ? `${file.name} (${estimatedRows} rows)` : "Drag & drop a labelled CSV, or click to browse"}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Required columns: <code>text,sentiment</code> (or <code>text,noisy_text,sentiment</code> for manual paired mode). Max 100 rows / 2 MB.
          </p>
        </div>

        {/* File Preview */}
        {previewLines.length > 0 && (
          <div className="card-subtle p-3.5">
            <p className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
              File Preview (first {previewLines.length - 1} data rows of {estimatedRows})
            </p>
            <pre className="overflow-x-auto font-mono text-[11px] text-slate-700 dark:text-slate-300">
              {previewLines.join("\n")}
            </pre>
          </div>
        )}

        {/* Evaluation Options */}
        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <label htmlFor="ev-mode" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Evaluation Noise Mode
            </label>
            <select
              id="ev-mode"
              value={noiseMode}
              onChange={(e) => setNoiseMode(e.target.value as DatasetNoiseMode)}
              className="input-control"
            >
              <option value="clean">Clean Dataset Only</option>
              <option value="manual_paired">Manual Paired (text, noisy_text, sentiment)</option>
              <option value="typo">Automatic Typographical Noise</option>
              <option value="transliteration">Automatic Transliteration Noise</option>
            </select>
          </div>

          <div>
            <label htmlFor="ev-sev" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Automatic Noise Severity
            </label>
            <select
              id="ev-sev"
              disabled={noiseMode !== "typo" && noiseMode !== "transliteration"}
              value={severity}
              onChange={(e) => setSeverity(Number(e.target.value) as NoiseSeverity)}
              className="input-control disabled:opacity-50"
            >
              <option value={0.05}>5% (0.05)</option>
              <option value={0.1}>10% (0.10)</option>
              <option value={0.15}>15% (0.15)</option>
              <option value={0.2}>20% (0.20)</option>
            </select>
          </div>

          <div>
            <label htmlFor="ev-seed" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
              Random Seed
            </label>
            <input
              id="ev-seed"
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 42)}
              className="input-control font-mono"
            />
          </div>
        </div>

        <ModelMultiSelect selected={selectedModels} onChange={setSelectedModels} disabled={loading} />

        {(estimatedRows >= 25 || hasTransformer) && (
          <NoticeBanner
            variant="info"
            title="CPU Inference Latency Advisory"
            items={[
              "Transformer evaluation runs on CPU with sequential lazy model loading. Evaluating 25–100 rows across multiple transformers may take 20–120 seconds.",
            ]}
          />
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button type="submit" disabled={loading || !file} className="btn-primary">
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Evaluating Dataset...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Run Dataset Evaluation
              </>
            )}
          </button>
          {loading && (
            <button type="button" onClick={() => abortRef.current?.abort()} className="btn-secondary">
              <StopCircle className="h-4 w-4" />
              Cancel
            </button>
          )}
        </div>
      </form>

      {error && <ErrorBanner title="Evaluation Failed" message={error} />}

      {result && (
        <div className="space-y-6">
          <NoticeBanner variant="warning" title="Evaluation Notices" items={result.warnings} />

          <div className="grid gap-6">
            {result.results.map((m) => (
              <div key={m.model_id} className="card-surface p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-slate-800">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                      {MODEL_LABELS[m.model_id] || m.model_name}
                    </h3>
                    <p className="text-xs text-slate-500">
                      Evaluated: {m.evaluated_sample_count}/{m.total_rows} · Failed:{" "}
                      {m.failed_sample_count} · Time: {formatMs(m.timing_ms)}
                    </p>
                  </div>
                  <StatusPill status={m.status} />
                </div>

                {m.error && <ErrorBanner title={m.error.code} message={m.error.message} />}

                {m.clean_metrics && (
                  <div className="grid gap-4 lg:grid-cols-3">
                    <div className="card-subtle p-4 space-y-2 text-xs">
                      <p className="font-semibold text-slate-800 dark:text-slate-200">
                        Clean Metrics
                      </p>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <span className="text-slate-500">Macro-F1</span>
                          <p className="font-mono text-sm font-semibold">
                            {formatScore(m.clean_metrics.macro_f1)}
                          </p>
                        </div>
                        <div>
                          <span className="text-slate-500">Accuracy</span>
                          <p className="font-mono text-sm font-semibold">
                            {formatScore(m.clean_metrics.accuracy)}
                          </p>
                        </div>
                        <div>
                          <span className="text-slate-500">Weighted-F1</span>
                          <p className="font-mono text-sm font-semibold">
                            {formatScore(m.clean_metrics.weighted_f1)}
                          </p>
                        </div>
                      </div>
                      {m.noisy_metrics && m.degradation && (
                        <div className="mt-3 border-t border-slate-200 pt-2 dark:border-slate-700 space-y-1">
                          <p className="font-semibold text-amber-500">
                            Noisy ({result.noise_mode}) & Degradation
                          </p>
                          <p className="font-mono">
                            Noisy F1: {formatScore(m.noisy_metrics.macro_f1)} · Retention:{" "}
                            {formatPercent(m.degradation.macro_f1_retention_pct)}
                          </p>
                          <p className="font-mono">
                            Noisy Acc: {formatScore(m.noisy_metrics.accuracy)} · Acc Retention:{" "}
                            {formatPercent(m.degradation.accuracy_retention_pct)}
                          </p>
                        </div>
                      )}
                    </div>

                    <div className="card-subtle p-4">
                      <p className="mb-2 text-xs font-semibold text-slate-800 dark:text-slate-200">
                        Per-Class Clean Metrics
                      </p>
                      <table className="w-full text-left text-xs">
                        <thead className="text-slate-500">
                          <tr>
                            <th className="py-1">Class</th>
                            <th className="py-1">Prec</th>
                            <th className="py-1">Rec</th>
                            <th className="py-1">F1</th>
                            <th className="py-1">Sup</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(m.clean_metrics.per_class).map(([cls, vals]) => (
                            <tr key={cls} className="border-t border-slate-200/60 dark:border-slate-800">
                              <td className="py-1 capitalize">{cls}</td>
                              <td className="py-1 font-mono">{vals.precision.toFixed(3)}</td>
                              <td className="py-1 font-mono">{vals.recall.toFixed(3)}</td>
                              <td className="py-1 font-mono font-semibold">{vals.f1.toFixed(3)}</td>
                              <td className="py-1 font-mono">{vals.support}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="card-subtle p-4">
                      <ConfusionMatrixGrid
                        title={m.noisy_metrics ? "Noisy Confusion Matrix" : "Clean Confusion Matrix"}
                        matrix={
                          m.noisy_metrics
                            ? m.noisy_metrics.confusion_matrix
                            : m.clean_metrics.confusion_matrix
                        }
                        labels={m.clean_metrics.labels_order}
                      />
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {!result && !file && (
        <div className="card-surface flex items-center gap-3 p-4 text-xs text-slate-500 dark:text-slate-400">
          <FileSpreadsheet className="h-4 w-4 text-indigo-500 shrink-0" />
          <span>
            Uploaded CSV datasets are parsed strictly in memory and never stored on disk or evaluated against the project&apos;s held-out test set.
          </span>
        </div>
      )}
    </div>
  );
}
