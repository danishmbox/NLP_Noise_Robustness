import type { ModelId, SentimentLabel } from "../types/api";

export const ALL_MODEL_IDS: ModelId[] = [
  "classical_baseline",
  "classical_tuned",
  "muril",
  "xlm_roberta",
  "mbert",
];

export const MODEL_LABELS: Record<ModelId, string> = {
  classical_baseline: "Classical Baseline",
  classical_tuned: "Classical Tuned",
  muril: "MuRIL",
  xlm_roberta: "XLM-RoBERTa",
  mbert: "mBERT",
};

export const MODEL_COLORS: Record<ModelId, string> = {
  classical_baseline: "#06b6d4",
  classical_tuned: "#14b8a6",
  muril: "#8b5cf6",
  xlm_roberta: "#3b82f6",
  mbert: "#f59e0b",
};

export const EXAMPLE_PRESETS = [
  {
    id: "pos",
    label: "Positive Hinglish",
    text: "Ye movie bahut acchi hai",
    manualNoisy: "Ye movi bohot achi h",
    expectedSentiment: "positive" as SentimentLabel,
  },
  {
    id: "neg",
    label: "Negative Hinglish",
    text: "Mujhe ye movie bilkul pasand nahi aayi",
    manualNoisy: "Mjhe y movi bilkl psnd nhi ayi",
    expectedSentiment: "negative" as SentimentLabel,
  },
  {
    id: "neu",
    label: "Neutral Hinglish",
    text: "Movie kal release hogi",
    manualNoisy: "Movi kl rls hgi",
    expectedSentiment: "neutral" as SentimentLabel,
  },
  {
    id: "mixed",
    label: "Mixed Review (Longer)",
    text: "Ye movie bahut acchi hai lekin climax thoda slow tha aur ending theek thaak thi",
    manualNoisy: "Ye movi bht achi h lkn clmx thda slw tha or endng thk thk thi",
    expectedSentiment: "positive" as SentimentLabel,
  },
];

export function formatScore(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "Unavailable";
  }
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "Unavailable";
  }
  return `${value.toFixed(digits)}%`;
}

export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  if (value >= 1000) {
    return `${(value / 1000).toFixed(2)} s`;
  }
  return `${value.toFixed(1)} ms`;
}

export function getSentimentBadgeClass(sentiment: SentimentLabel | null | undefined): string {
  switch (sentiment) {
    case "positive":
      return "bg-emerald-500/15 text-emerald-600 border-emerald-500/30 dark:text-emerald-400";
    case "neutral":
      return "bg-amber-500/15 text-amber-600 border-amber-500/30 dark:text-amber-400";
    case "negative":
      return "bg-rose-500/15 text-rose-600 border-rose-500/30 dark:text-rose-400";
    default:
      return "bg-slate-500/15 text-slate-500 border-slate-500/30 dark:text-slate-400";
  }
}

export interface DiffToken {
  word: string;
  changed: boolean;
}

export function computeWordDiff(original: string, noisy: string): {
  origTokens: DiffToken[];
  noisyTokens: DiffToken[];
} {
  const origWords = original ? original.split(" ") : [];
  const noisyWords = noisy ? noisy.split(" ") : [];
  const maxLen = Math.max(origWords.length, noisyWords.length);

  const origTokens: DiffToken[] = [];
  const noisyTokens: DiffToken[] = [];

  for (let i = 0; i < maxLen; i++) {
    const o = origWords[i];
    const n = noisyWords[i];
    const changed = o !== n;
    if (o !== undefined) origTokens.push({ word: o, changed });
    if (n !== undefined) noisyTokens.push({ word: n, changed });
  }
  return { origTokens, noisyTokens };
}
