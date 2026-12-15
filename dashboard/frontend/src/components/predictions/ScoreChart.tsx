import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ScoreType, SentimentLabel } from "../../types/api";

const SENTIMENT_BAR_COLORS: Record<SentimentLabel, string> = {
  negative: "#f43f5e",
  neutral: "#f59e0b",
  positive: "#10b981",
};

const LABELS: SentimentLabel[] = ["negative", "neutral", "positive"];

export function ScoreChart({
  scores,
  scoreType,
  height = 190,
  title,
}: {
  scores: Record<SentimentLabel, number> | null | undefined;
  scoreType: ScoreType;
  height?: number;
  title?: string;
}) {
  if (!scores || scoreType === "unavailable") {
    return (
      <div className="card-subtle flex h-36 items-center justify-center p-4 text-xs text-slate-500 dark:text-slate-400">
        Class scores unavailable for this prediction.
      </div>
    );
  }

  const isProb = scoreType === "probability";
  const data = LABELS.map((label) => ({
    label: label.charAt(0).toUpperCase() + label.slice(1),
    key: label,
    value: Number((scores[label] ?? 0).toFixed(4)),
    pct: isProb ? Number(((scores[label] ?? 0) * 100).toFixed(2)) : undefined,
  }));

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        {title && (
          <span className="text-xs font-medium text-slate-700 dark:text-slate-300">{title}</span>
        )}
        <span
          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
            isProb
              ? "border-indigo-500/30 bg-indigo-500/10 text-indigo-600 dark:text-indigo-300"
              : "border-cyan-500/30 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300"
          }`}
        >
          {isProb
            ? "Softmax Probability (Uncalibrated)"
            : "LinearSVC Decision Margin (Not Probability)"}
        </span>
      </div>

      <div style={{ width: "100%", height }}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
            <XAxis dataKey="label" tick={{ fontSize: 12 }} stroke="#94a3b8" />
            <YAxis
              tick={{ fontSize: 11 }}
              stroke="#94a3b8"
              domain={isProb ? [0, 1] : ["auto", "auto"]}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                border: "1px solid #334155",
                borderRadius: "8px",
                color: "#f8fafc",
                fontSize: "12px",
              }}
              formatter={(val: number) =>
                isProb ? [`${val.toFixed(4)} (${(val * 100).toFixed(1)}%)`, "Softmax Prob"] : [val.toFixed(4), "SVM Margin"]
              }
            />
            {!isProb && <ReferenceLine y={0} stroke="#64748b" strokeDasharray="3 3" />}
            <Bar dataKey="value" radius={[6, 6, 0, 0]} maxBarSize={48}>
              {data.map((entry) => (
                <Cell key={entry.key} fill={SENTIMENT_BAR_COLORS[entry.key]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
