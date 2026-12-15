import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  FlaskConical,
  Layers,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { dashboardApi } from "../services/dashboardApi";
import {
  ErrorBanner,
  KpiCard,
  NoticeBanner,
  PageHeader,
  SkeletonCard,
  StatusPill,
} from "../components/common/UiPrimitives";
import { MODEL_LABELS, formatScore } from "../utils/formatters";

export function ResearchOverviewPage() {
  const overviewQuery = useQuery({
    queryKey: ["research-overview"],
    queryFn: ({ signal }) => dashboardApi.getResearchOverview(signal),
    staleTime: 5 * 60_000,
  });

  const healthQuery = useQuery({
    queryKey: ["gateway-health"],
    queryFn: ({ signal }) => dashboardApi.getHealth(signal),
    staleTime: 60_000,
  });

  const tuningQuery = useQuery({
    queryKey: ["research-tuning"],
    queryFn: ({ signal }) => dashboardApi.getTuning(signal),
    staleTime: 5 * 60_000,
  });

  if (overviewQuery.isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard rows={2} />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <SkeletonCard rows={2} />
          <SkeletonCard rows={2} />
          <SkeletonCard rows={2} />
          <SkeletonCard rows={2} />
        </div>
      </div>
    );
  }

  if (overviewQuery.isError) {
    return (
      <ErrorBanner
        title="Unable to load research overview"
        message={overviewQuery.error.message}
        onRetry={() => overviewQuery.refetch()}
      />
    );
  }

  const overview = overviewQuery.data;
  if (!overview) return null;

  const verifiedModels = overview.models_summary.filter((m) => m.data_status === "verified_artifact");
  const bestModel = verifiedModels.reduce<(typeof verifiedModels)[number] | null>((best, cur) => {
    if (cur.macro_f1 === null) return best;
    if (!best || (best.macro_f1 ?? -1) < cur.macro_f1) return cur;
    return best;
  }, null);

  const chartData = overview.models_summary.map((m) => ({
    name: MODEL_LABELS[m.model_id] || m.model_name,
    macro_f1: m.macro_f1,
    accuracy: m.accuracy,
    weighted_f1: m.weighted_f1,
    status: m.data_status,
  }));

  const tuningVerified =
    tuningQuery.data?.data_status === "verified_artifact" &&
    tuningQuery.data.data?.classical_tuning !== null;

  const readiness = healthQuery.data?.model_server?.inference_readiness ?? "checking";

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Overview"
        description={overview.research_title}
        badge={
          <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 text-xs font-medium text-indigo-600 dark:text-indigo-300">
            Eval Split: {overview.dataset.evaluated_split.toUpperCase()} ({overview.dataset.splits.dev.toLocaleString()} samples)
          </span>
        }
        actions={
          <Link to="/playground" className="btn-primary">
            <FlaskConical className="h-4 w-4" />
            Open Live Noise Playground
          </Link>
        }
      />

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Model Configurations"
          value={overview.models_summary.length}
          sublabel="2 Classical (LinearSVC) + 3 Transformers"
          icon={<Layers className="h-4 w-4" />}
          accent="indigo"
        />
        <KpiCard
          label="Training Dataset Size"
          value={overview.dataset.splits.train.toLocaleString()}
          sublabel={`${overview.dataset.name} (Seed ${overview.dataset.random_seed})`}
          icon={<Database className="h-4 w-4" />}
          accent="cyan"
        />
        <KpiCard
          label="Development Split Size"
          value={overview.dataset.splits.dev.toLocaleString()}
          sublabel={`Test Split (${overview.dataset.splits.test.toLocaleString()}) untouched`}
          icon={<ShieldCheck className="h-4 w-4" />}
          accent="emerald"
        />
        <KpiCard
          label="Sentiment Classes"
          value={Object.keys(overview.canonical_label_mapping).length}
          sublabel="0=negative, 1=neutral, 2=positive"
          icon={<Sparkles className="h-4 w-4" />}
          accent="violet"
        />
        <KpiCard
          label="Best Verified Clean Macro-F1"
          value={bestModel ? formatScore(bestModel.macro_f1) : "Unavailable"}
          sublabel={bestModel ? `${MODEL_LABELS[bestModel.model_id]} (Dev Set)` : "No verified artifacts"}
          icon={<BarChart3 className="h-4 w-4" />}
          accent="emerald"
        />
        <KpiCard
          label="Classical Tuning Improvement"
          value={tuningVerified ? "Verified" : "Artifact Missing"}
          sublabel={
            tuningVerified
              ? "From results/tuning/"
              : "results/tuning/ CSV not in repo; see Tuning page"
          }
          icon={<Activity className="h-4 w-4" />}
          accent="amber"
        />
        <KpiCard
          label="Noise Categories"
          value={2}
          sublabel="Typographical (QWERTY) & Transliteration"
          icon={<FlaskConical className="h-4 w-4" />}
          accent="cyan"
        />
        <KpiCard
          label="Model Service Readiness"
          value={readiness === "ready" ? "Ready" : readiness}
          sublabel={
            healthQuery.data?.model_server?.configured_inference_mode || "Express → FastAPI"
          }
          icon={<Cpu className="h-4 w-4" />}
          accent="indigo"
        />
      </div>

      {/* Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card-surface p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Clean Development-Set Comparison (Macro-F1 vs Accuracy)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Loaded directly from verified artifacts in results/validation/ (Classical Tuned null = missing artifact).
              </p>
            </div>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer>
              <BarChart data={chartData} margin={{ top: 10, right: 16, left: -12, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <YAxis domain={[0.45, 0.7]} tick={{ fontSize: 11 }} stroke="#94a3b8" />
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
                <Bar dataKey="macro_f1" name="Macro-F1" fill="#8b5cf6" radius={[5, 5, 0, 0]} />
                <Bar dataKey="accuracy" name="Accuracy" fill="#06b6d4" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Pipeline & Quick Navigation */}
        <div className="card-surface flex flex-col justify-between p-5 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Experimental & Inference Pipeline
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              End-to-end architecture connecting SentiMix data, controlled noise engine, and live trained models.
            </p>
            <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
              {[
                { step: "1. SentiMix Corpus", desc: "14k train / 3k dev / 3k held-out test (untouched)" },
                { step: "2. 5 Trained Models", desc: "2 LinearSVC pipelines + MuRIL, XLM-R, mBERT" },
                { step: "3. Controlled Noise", desc: "QWERTY typo & Hinglish transliteration (5%–20%)" },
                { step: "4. Express → FastAPI", desc: "Lazy-loaded HF Hub weights & real-time comparison" },
              ].map((item) => (
                <div key={item.step} className="card-subtle p-3">
                  <p className="text-xs font-semibold text-indigo-600 dark:text-indigo-300">
                    {item.step}
                  </p>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">{item.desc}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-200 dark:border-slate-800">
            <Link to="/sentiment" className="btn-secondary text-xs">
              Single Model Analysis <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <Link to="/compare" className="btn-secondary text-xs">
              5-Model Comparison <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <Link to="/robustness" className="btn-secondary text-xs">
              Robustness Curves <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </div>

      {/* Model Availability Summary Table */}
      <div className="card-surface p-5">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
          Verified Clean Benchmark & Artifact Provenance
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[640px] text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <tr>
                <th className="py-2.5 pr-4">Model</th>
                <th className="py-2.5 pr-4">Split</th>
                <th className="py-2.5 pr-4">Macro-F1</th>
                <th className="py-2.5 pr-4">Accuracy</th>
                <th className="py-2.5 pr-4">Weighted-F1</th>
                <th className="py-2.5 pr-4">Robustness Artifact</th>
                <th className="py-2.5">Clean Artifact Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              {overview.models_summary.map((row) => (
                <tr key={row.model_id}>
                  <td className="py-2.5 pr-4 font-medium text-slate-900 dark:text-white">
                    {row.model_name}
                  </td>
                  <td className="py-2.5 pr-4 uppercase">{row.evaluation_split}</td>
                  <td className="py-2.5 pr-4 font-mono">{formatScore(row.macro_f1)}</td>
                  <td className="py-2.5 pr-4 font-mono">{formatScore(row.accuracy)}</td>
                  <td className="py-2.5 pr-4 font-mono">{formatScore(row.weighted_f1)}</td>
                  <td className="py-2.5 pr-4">
                    <StatusPill
                      status={overview.artifacts_inventory.robustness_model_availability[row.model_id]}
                    />
                  </td>
                  <td className="py-2.5">
                    <StatusPill status={row.data_status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Warnings */}
      <NoticeBanner
        variant="warning"
        title="Research Artifact Availability Notices"
        items={overview.warnings}
      />
    </div>
  );
}
