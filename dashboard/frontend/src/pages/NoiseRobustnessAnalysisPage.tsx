import { useMemo, useState } from "react";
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
import type { ModelId, RobustnessRecord } from "../types/api";
import {
  ALL_MODEL_IDS,
  MODEL_COLORS,
  MODEL_LABELS,
  formatPercent,
  formatScore,
} from "../utils/formatters";
import {
  ErrorBanner,
  NoticeBanner,
  PageHeader,
  SkeletonCard,
  StatusPill,
} from "../components/common/UiPrimitives";

type MetricChoice = "macro_f1" | "accuracy";

export function NoiseRobustnessAnalysisPage() {
  const [metric, setMetric] = useState<MetricChoice>("macro_f1");
  const [selectedModel, setSelectedModel] = useState<ModelId | "all">("all");
  const [selectedSeverity, setSelectedSeverity] = useState<string>("all");
  const [showHistoricalMbert, setShowHistoricalMbert] = useState(false);

  const robQuery = useQuery({
    queryKey: ["research-robustness"],
    queryFn: ({ signal }) => dashboardApi.getRobustness(undefined, signal),
    staleTime: 5 * 60_000,
  });

  const records = useMemo(
    () => robQuery.data?.data.records ?? [],
    [robQuery.data?.data.records]
  );
  const availability = robQuery.data?.data.model_availability;
  const historicalRef = robQuery.data?.historical_reference;

  const buildCurveData = useMemo(() => {
    return (noiseType: "typo" | "transliteration") => {
      const bySev = new Map<number, Record<string, string | number | null>>();
      const verifiedModels = records.filter(
        (r) =>
          (selectedModel === "all" || r.model_id === selectedModel) &&
          (r.noise_type === "clean" || r.noise_type === noiseType)
      );

      for (const rec of verifiedModels) {
        const sev = rec.noise_type === "clean" ? 0 : rec.severity ?? 0;
        if (!bySev.has(sev)) {
          bySev.set(sev, {
            severity: sev,
            severityLabel: sev === 0 ? "0% (Clean)" : rec.severity_pct,
          });
        }
        const entry = bySev.get(sev)!;
        const val =
          rec.noise_type === "clean"
            ? metric === "macro_f1"
              ? rec.clean_macro_f1
              : rec.clean_accuracy
            : metric === "macro_f1"
            ? rec.noisy_macro_f1
            : rec.noisy_accuracy;
        entry[rec.model_id] = val;
      }

      // Optionally overlay unverified historical mBERT Macro-F1 reference
      if (
        showHistoricalMbert &&
        metric === "macro_f1" &&
        (selectedModel === "all" || selectedModel === "mbert") &&
        historicalRef?.mbert
      ) {
        const cleanPt = bySev.get(0) ?? { severity: 0, severityLabel: "0% (Clean)" };
        cleanPt.mbert_historical = historicalRef.mbert.clean_macro_f1;
        bySev.set(0, cleanPt);

        const map = historicalRef.mbert[noiseType] || {};
        for (const [sevStr, val] of Object.entries(map)) {
          const sevNum = Number(sevStr);
          const pt = bySev.get(sevNum) ?? {
            severity: sevNum,
            severityLabel: `${Math.round(sevNum * 100)}%`,
          };
          pt.mbert_historical = val;
          bySev.set(sevNum, pt);
        }
      }

      return Array.from(bySev.values()).sort(
        (a, b) => Number(a.severity) - Number(b.severity)
      );
    };
  }, [records, metric, selectedModel, showHistoricalMbert, historicalRef]);

  const typoCurve = useMemo(() => buildCurveData("typo"), [buildCurveData]);
  const translitCurve = useMemo(() => buildCurveData("transliteration"), [buildCurveData]);

  const filteredTableRows = useMemo(() => {
    return records.filter((r: RobustnessRecord) => {
      if (selectedModel !== "all" && r.model_id !== selectedModel) return false;
      if (selectedSeverity !== "all" && r.severity_pct !== selectedSeverity) return false;
      return true;
    });
  }, [records, selectedModel, selectedSeverity]);

  if (robQuery.isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard rows={2} />
        <div className="grid gap-6 lg:grid-cols-2">
          <SkeletonCard rows={5} />
          <SkeletonCard rows={5} />
        </div>
      </div>
    );
  }

  if (robQuery.isError) {
    return (
      <ErrorBanner
        title="Failed to load robustness benchmarks"
        message={robQuery.error.message}
        onRetry={() => robQuery.refetch()}
      />
    );
  }

  const verifiedIds: ModelId[] = (["classical_baseline", "muril", "xlm_roberta"] as ModelId[]).filter(
    (id) => selectedModel === "all" || id === selectedModel
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Noise Robustness Analysis"
        description="Verified development-set degradation curves across controlled typographical and Hinglish transliteration perturbations."
        badge={
          <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-xs font-medium text-cyan-600 dark:text-cyan-300">
            Dev Set (3,000 samples)
          </span>
        }
      />

      {/* Controls */}
      <div className="card-surface flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <label htmlFor="rob-metric" className="mr-2 text-xs font-medium text-slate-600 dark:text-slate-400">
              Metric:
            </label>
            <select
              id="rob-metric"
              value={metric}
              onChange={(e) => setMetric(e.target.value as MetricChoice)}
              className="input-control inline-block w-auto py-1.5 text-xs"
            >
              <option value="macro_f1">Macro-F1</option>
              <option value="accuracy">Accuracy</option>
            </select>
          </div>

          <div>
            <label htmlFor="rob-model" className="mr-2 text-xs font-medium text-slate-600 dark:text-slate-400">
              Model:
            </label>
            <select
              id="rob-model"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value as ModelId | "all")}
              className="input-control inline-block w-auto py-1.5 text-xs"
            >
              <option value="all">All Available Models</option>
              {ALL_MODEL_IDS.map((id) => (
                <option key={id} value={id}>
                  {MODEL_LABELS[id]}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="rob-sev" className="mr-2 text-xs font-medium text-slate-600 dark:text-slate-400">
              Severity:
            </label>
            <select
              id="rob-sev"
              value={selectedSeverity}
              onChange={(e) => setSelectedSeverity(e.target.value)}
              className="input-control inline-block w-auto py-1.5 text-xs"
            >
              <option value="all">All (0% – 20%)</option>
              <option value="0%">0% (Clean)</option>
              <option value="5%">5%</option>
              <option value="10%">10%</option>
              <option value="15%">15%</option>
              <option value="20%">20%</option>
            </select>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={showHistoricalMbert}
            onChange={(e) => setShowHistoricalMbert(e.target.checked)}
            disabled={metric !== "macro_f1"}
            className="rounded border-slate-400 text-indigo-600 focus:ring-indigo-500"
          />
          <span>
            Overlay unverified historical mBERT Macro-F1 reference (dashed)
          </span>
        </label>
      </div>

      {/* Model Artifact Availability Pills */}
      {availability && (
        <div className="card-surface p-4">
          <p className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
            Robustness Artifact Availability by Configuration
          </p>
          <div className="flex flex-wrap gap-3 text-xs">
            {ALL_MODEL_IDS.map((id) => (
              <div
                key={id}
                className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-1.5 dark:border-slate-800"
              >
                <span className="font-medium">{MODEL_LABELS[id]}</span>
                <StatusPill status={availability[id]} />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Separate Charts: Typo vs Transliteration */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card-surface p-5">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            A. Typographical Noise (QWERTY) — {metric === "macro_f1" ? "Macro-F1" : "Accuracy"}
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Character-level substitution, deletion, insertion, and transposition.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer>
              <LineChart data={typoCurve} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="severityLabel" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <YAxis domain={[0.48, 0.66]} tick={{ fontSize: 11 }} stroke="#94a3b8" />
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
                {verifiedIds.map((id) => (
                  <Line
                    key={id}
                    type="monotone"
                    dataKey={id}
                    name={MODEL_LABELS[id]}
                    stroke={MODEL_COLORS[id]}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                ))}
                {showHistoricalMbert && metric === "macro_f1" && (
                  <Line
                    type="monotone"
                    dataKey="mbert_historical"
                    name="mBERT (Historical Ref — Unverified)"
                    stroke={MODEL_COLORS.mbert}
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    dot={{ r: 3 }}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card-surface p-5">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            B. Hinglish Transliteration Noise — {metric === "macro_f1" ? "Macro-F1" : "Accuracy"}
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Word-level orthographic & phonetic digraph variation (note: nominal severity ≠ character-level intensity).
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer>
              <LineChart data={translitCurve} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="severityLabel" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <YAxis domain={[0.48, 0.66]} tick={{ fontSize: 11 }} stroke="#94a3b8" />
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
                {verifiedIds.map((id) => (
                  <Line
                    key={id}
                    type="monotone"
                    dataKey={id}
                    name={MODEL_LABELS[id]}
                    stroke={MODEL_COLORS[id]}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                ))}
                {showHistoricalMbert && metric === "macro_f1" && (
                  <Line
                    type="monotone"
                    dataKey="mbert_historical"
                    name="mBERT (Historical Ref — Unverified)"
                    stroke={MODEL_COLORS.mbert}
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    dot={{ r: 3 }}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Clean vs Noisy Degradation & Retention Table */}
      <div className="card-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Verified Robustness Degradation & Retention Table
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Retention &gt; 100% (e.g., XLM-R transliteration 15% & 20%) is preserved honestly without clipping.
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Noise Type</th>
                <th className="py-2 pr-3">Severity</th>
                <th className="py-2 pr-3">Clean F1</th>
                <th className="py-2 pr-3">Noisy F1</th>
                <th className="py-2 pr-3">Abs Deg (Δ)</th>
                <th className="py-2 pr-3">Rel Deg (%)</th>
                <th className="py-2 pr-3">Retention (%)</th>
                <th className="py-2 pr-3">Noisy Acc</th>
                <th className="py-2">Acc Retention</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              {filteredTableRows.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-6 text-center text-slate-500">
                    No verified robustness artifacts match the selected filter (Classical Tuned and local mBERT CSVs are unavailable in this repo).
                  </td>
                </tr>
              ) : (
                filteredTableRows.map((row, i) => (
                  <tr key={`${row.model_id}-${row.noise_type}-${row.severity_pct}-${i}`}>
                    <td className="py-2 pr-3 font-medium text-slate-900 dark:text-white">
                      {MODEL_LABELS[row.model_id] || row.model_name}
                    </td>
                    <td className="py-2 pr-3 capitalize">{row.noise_type}</td>
                    <td className="py-2 pr-3 font-mono">{row.severity_pct}</td>
                    <td className="py-2 pr-3 font-mono">{formatScore(row.clean_macro_f1)}</td>
                    <td className="py-2 pr-3 font-mono">{formatScore(row.noisy_macro_f1)}</td>
                    <td className="py-2 pr-3 font-mono">{formatScore(row.absolute_degradation)}</td>
                    <td className="py-2 pr-3 font-mono">
                      {formatPercent(row.relative_degradation_pct)}
                    </td>
                    <td className="py-2 pr-3 font-mono font-semibold text-indigo-600 dark:text-indigo-300">
                      {formatPercent(row.retention_pct)}
                    </td>
                    <td className="py-2 pr-3 font-mono">{formatScore(row.noisy_accuracy)}</td>
                    <td className="py-2 font-mono">{formatPercent(row.accuracy_retention_pct)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <NoticeBanner
        variant="warning"
        title="Methodological Provenance & Missing Artifacts"
        items={robQuery.data?.warnings ?? []}
      />
    </div>
  );
}
