import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { ThemeProvider } from "../context/ThemeContext";
import { ToastProvider } from "../context/ToastContext";
import { SentimentAnalysisPage } from "../pages/SentimentAnalysisPage";
import { HyperparameterTuningPage } from "../pages/HyperparameterTuningPage";
import { ModelMultiSelect } from "../components/predictions/ModelSelector";
import { computeWordDiff, formatPercent, formatScore } from "../utils/formatters";
import { dashboardApi } from "../services/dashboardApi";
import type { StandardPredictionResponse } from "../types/api";

function renderWithProviders(ui: React.ReactElement) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <ThemeProvider>
        <ToastProvider>
          <MemoryRouter>{ui}</MemoryRouter>
        </ToastProvider>
      </ThemeProvider>
    </QueryClientProvider>
  );
}

describe("Formatters & Scientific Helpers", () => {
  it("formats null missing metrics as Unavailable rather than 0", () => {
    expect(formatScore(null)).toBe("Unavailable");
    expect(formatScore(0.6381)).toBe("0.6381");
    expect(formatPercent(100.36)).toBe("100.36%");
    expect(formatPercent(undefined)).toBe("Unavailable");
  });

  it("computes word-level clean vs noisy diff", () => {
    const diff = computeWordDiff("Ye movie bahut acchi hai", "Ye movi bohot achi h");
    expect(diff.origTokens[0].changed).toBe(false);
    expect(diff.origTokens[1].changed).toBe(true);
    expect(diff.noisyTokens[1].changed).toBe(true);
  });
});

describe("ModelMultiSelect", () => {
  it("toggles all models cleanly", () => {
    const onChange = vi.fn();
    render(<ModelMultiSelect selected={["muril"]} onChange={onChange} />);
    fireEvent.click(screen.getByText("Select All Models"));
    expect(onChange).toHaveBeenCalledWith([
      "classical_baseline",
      "classical_tuned",
      "muril",
      "xlm_roberta",
      "mbert",
    ]);
  });
});

describe("SentimentAnalysisPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("submits live prediction request and displays LinearSVC margin label without fake percentage", async () => {
    const mockResp: StandardPredictionResponse = {
      request_id: "req-1",
      model_id: "classical_tuned",
      model_name: "Classical Tuned (TF-IDF + LinearSVC)",
      status: "success",
      prediction: {
        label: "positive",
        label_id: 2,
        scores: { negative: -0.94, neutral: -0.11, positive: 0.06 },
        score_type: "decision_function",
        score_note: "Raw LinearSVC decision_function margins (not calibrated probabilities).",
      },
      timing: { model_loading_ms: 0, inference_ms: 12.4, total_ms: 14.1 },
      metadata: {
        model_revision: "main",
        device: "cpu",
        architecture: "LinearSVC",
        max_length: null,
        truncated: null,
        token_count: null,
        cache_hit: true,
      },
      error: null,
    };

    const spy = vi.spyOn(dashboardApi, "predictSingle").mockResolvedValue(mockResp);
    renderWithProviders(<SentimentAnalysisPage />);

    fireEvent.change(screen.getByLabelText("Trained Model"), {
      target: { value: "classical_tuned" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Sentiment/i }));

    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith(
        { model_id: "classical_tuned", text: "Ye movie bahut acchi hai" },
        expect.any(AbortSignal)
      );
    });

    expect(await screen.findByText(/LinearSVC Decision Margin \(Not Probability\)/i)).toBeInTheDocument();
  });
});

describe("HyperparameterTuningPage", () => {
  it("renders honest missing-artifact state when tuning CSVs are absent", async () => {
    vi.spyOn(dashboardApi, "getTuning").mockResolvedValue({
      request_id: "t-1",
      evaluation_split: "dev",
      is_final_test_evaluation: false,
      data_status: "unavailable_in_repo",
      source_artifacts: [],
      data: { classical_tuning: null, transformer_tuning: null },
      warnings: ["results/tuning/classical_tuning_results.csv is not present in this repository checkout."],
    });
    vi.spyOn(dashboardApi, "getHyperparameters").mockResolvedValue({
      request_id: "h-1",
      evaluation_split: "dev",
      is_final_test_evaluation: false,
      data_status: "verified_artifact",
      source_artifacts: [],
      data: [],
      warnings: [],
    });

    renderWithProviders(<HyperparameterTuningPage />);
    expect(
      await screen.findByText(/results\/tuning\/classical_tuning_results\.csv Not Present in Repository/i)
    ).toBeInTheDocument();
  });
});
