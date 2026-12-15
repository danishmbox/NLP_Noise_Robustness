import { useQuery } from "@tanstack/react-query";
import { ExternalLink, Github, ShieldAlert } from "lucide-react";
import { dashboardApi } from "../services/dashboardApi";
import {
  ErrorBanner,
  PageHeader,
  SkeletonCard,
} from "../components/common/UiPrimitives";

export function AboutResearchPage() {
  const limQuery = useQuery({
    queryKey: ["research-limitations"],
    queryFn: ({ signal }) => dashboardApi.getLimitations(signal),
    staleTime: 5 * 60_000,
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title="About Research"
        description="Evaluating the Robustness of NLP Models to Linguistic Noise in Hindi-English Code-Mixed Text."
        actions={
          <a
            href="https://github.com/danishmbox/NLP_Noise_Robustness"
            target="_blank"
            rel="noreferrer"
            className="btn-secondary"
          >
            <Github className="h-4 w-4" />
            GitHub Repository
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        }
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card-surface p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Research Problem & Objectives
          </h2>
          <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            Real-world Romanized Hindi-English (Hinglish) social media text frequently contains orthographic instability, keyboard typos, and phonetic transliteration variants (e.g., <em>bahut / bohot / bht</em>, <em>nahi / nhi / nahin</em>). This project systematically benchmarks how classical subword TF-IDF models and multilingual pretrained transformers degrade under controlled linguistic noise.
          </p>
          <ul className="list-disc space-y-1.5 pl-5 text-xs text-slate-600 dark:text-slate-300">
            <li>Compare classical Word+Char TF-IDF + LinearSVC models against MuRIL, XLM-RoBERTa, and mBERT.</li>
            <li>Measure performance degradation and retention across 5%, 10%, 15%, and 20% perturbation severities.</li>
            <li>Provide an interactive demonstration platform connected directly to all five trained models.</li>
          </ul>
        </div>

        <div className="card-surface p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Dataset & Evaluation Protocol
          </h2>
          <ul className="list-disc space-y-1.5 pl-5 text-xs text-slate-600 dark:text-slate-300">
            <li>
              <strong>Benchmark:</strong> SemEval-2020 Task 9 SentiMix Hindi-English code-mixed tweets.
            </li>
            <li>
              <strong>Splits:</strong> 14,000 train / 3,000 development / 3,000 held-out test (random seed 42).
            </li>
            <li>
              <strong>Canonical Classes:</strong> <code>0 = negative</code>, <code>1 = neutral</code>, <code>2 = positive</code>.
            </li>
            <li>
              <strong>Test Split Guardrail:</strong> All reported research benchmarks come strictly from the 3,000-sample development set; held-out test data remains untouched.
            </li>
          </ul>
        </div>

        <div className="card-surface p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Model Architectures & Training Methodology
          </h2>
          <ul className="list-disc space-y-1.5 pl-5 text-xs text-slate-600 dark:text-slate-300">
            <li>
              <strong>Classical Baseline & Tuned:</strong> <code>FeatureUnion</code> of word n-grams (1,2) and <code>char_wb</code> n-grams (2,5) paired with <code>LinearSVC</code> (original C=1.0; tuned C=0.1).
            </li>
            <li>
              <strong>MuRIL (<code>google/muril-base-cased</code>):</strong> Pretrained on Indic languages including transliterated Romanized Indic text; fine-tuned with max length 128, LR 2e-5, batch size 16.
            </li>
            <li>
              <strong>XLM-RoBERTa (<code>xlm-roberta-base</code>) & mBERT (<code>bert-base-multilingual-cased</code>):</strong> Cross-lingual SentencePiece / WordPiece transformers fine-tuned with identical seed and max sequence length 128.
            </li>
          </ul>
        </div>

        <div className="card-surface p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Noise Generation & Future Scope
          </h2>
          <ul className="list-disc space-y-1.5 pl-5 text-xs text-slate-600 dark:text-slate-300">
            <li>
              <strong>Typographical Noise:</strong> Deterministic QWERTY adjacency substitution, deletion, insertion, and transposition while preserving URLs and @mentions.
            </li>
            <li>
              <strong>Transliteration Noise:</strong> Hinglish lexicon variants plus sub-word phonetic digraph rules with casing preservation.
            </li>
            <li>
              <strong>Future Scope:</strong> Completing classical-tuned and transformer hyperparameter robustness sweeps, noise-aware adversarial data augmentation, and formal statistical significance tests before final held-out test evaluation.
            </li>
          </ul>
        </div>
      </div>

      {/* Live Limitations from Backend */}
      <div className="card-surface p-5 space-y-4">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-amber-500" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Explicit Research Limitations (Served Live from Backend)
          </h2>
        </div>

        {limQuery.isLoading && <SkeletonCard rows={4} />}
        {limQuery.isError && (
          <ErrorBanner title="Failed to load limitations" message={limQuery.error.message} />
        )}
        {limQuery.data && (
          <div className="grid gap-3 md:grid-cols-2">
            {limQuery.data.data.map((lim) => (
              <div key={lim.id} className="card-subtle p-3.5 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold text-slate-900 dark:text-white">
                    {lim.title}
                  </h3>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                      lim.severity === "high"
                        ? "bg-rose-500/15 text-rose-500"
                        : lim.severity === "medium"
                        ? "bg-amber-500/15 text-amber-500"
                        : "bg-slate-500/15 text-slate-400"
                    }`}
                  >
                    {lim.severity}
                  </span>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-400">{lim.description}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
