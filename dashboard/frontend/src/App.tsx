import { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "./context/ThemeContext";
import { ToastProvider } from "./context/ToastContext";
import { AppShell } from "./components/layout/AppShell";
import { ErrorBoundary } from "./components/common/ErrorBoundary";
import { SkeletonCard } from "./components/common/UiPrimitives";

const ResearchOverviewPage = lazy(() =>
  import("./pages/ResearchOverviewPage").then((m) => ({ default: m.ResearchOverviewPage }))
);
const SentimentAnalysisPage = lazy(() =>
  import("./pages/SentimentAnalysisPage").then((m) => ({ default: m.SentimentAnalysisPage }))
);
const ModelComparisonPage = lazy(() =>
  import("./pages/ModelComparisonPage").then((m) => ({ default: m.ModelComparisonPage }))
);
const LiveNoisePlaygroundPage = lazy(() =>
  import("./pages/LiveNoisePlaygroundPage").then((m) => ({ default: m.LiveNoisePlaygroundPage }))
);
const NoiseRobustnessAnalysisPage = lazy(() =>
  import("./pages/NoiseRobustnessAnalysisPage").then((m) => ({
    default: m.NoiseRobustnessAnalysisPage,
  }))
);
const ModelPerformancePage = lazy(() =>
  import("./pages/ModelPerformancePage").then((m) => ({ default: m.ModelPerformancePage }))
);
const HyperparameterTuningPage = lazy(() =>
  import("./pages/HyperparameterTuningPage").then((m) => ({
    default: m.HyperparameterTuningPage,
  }))
);
const CustomDatasetEvaluationPage = lazy(() =>
  import("./pages/CustomDatasetEvaluationPage").then((m) => ({
    default: m.CustomDatasetEvaluationPage,
  }))
);
const ModelStatusPage = lazy(() =>
  import("./pages/ModelStatusPage").then((m) => ({ default: m.ModelStatusPage }))
);
const AboutResearchPage = lazy(() =>
  import("./pages/AboutResearchPage").then((m) => ({ default: m.AboutResearchPage }))
);

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <ToastProvider>
          <BrowserRouter>
            <AppShell>
              <ErrorBoundary>
                <Suspense
                  fallback={
                    <div className="space-y-4">
                      <SkeletonCard rows={3} />
                      <SkeletonCard rows={4} />
                    </div>
                  }
                >
                  <Routes>
                    <Route path="/" element={<ResearchOverviewPage />} />
                    <Route path="/sentiment" element={<SentimentAnalysisPage />} />
                    <Route path="/compare" element={<ModelComparisonPage />} />
                    <Route path="/playground" element={<LiveNoisePlaygroundPage />} />
                    <Route path="/robustness" element={<NoiseRobustnessAnalysisPage />} />
                    <Route path="/performance" element={<ModelPerformancePage />} />
                    <Route path="/tuning" element={<HyperparameterTuningPage />} />
                    <Route path="/evaluate" element={<CustomDatasetEvaluationPage />} />
                    <Route path="/models" element={<ModelStatusPage />} />
                    <Route path="/about" element={<AboutResearchPage />} />
                    <Route path="*" element={<Navigate to="/" replace />} />
                  </Routes>
                </Suspense>
              </ErrorBoundary>
            </AppShell>
          </BrowserRouter>
        </ToastProvider>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

export default App;
