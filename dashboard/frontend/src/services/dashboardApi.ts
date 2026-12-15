import {
  API_BASE_URL,
  INFERENCE_TIMEOUT_MS,
  apiClient,
  normalizeApiError,
} from "./apiClient";
import type {
  AutomaticNoiseType,
  CleanHistoricalReference,
  CleanResultRecord,
  CompareResponse,
  ConfusionMatrixRecord,
  DatasetEvaluationResponse,
  DatasetNoiseMode,
  HealthResponse,
  HyperparameterRecord,
  ModelId,
  ModelsListResponse,
  ModelsStatusResponse,
  NoiseGenerateResponse,
  NoiseSeverity,
  PerClassMetricRecord,
  ResearchLimitation,
  ResearchOverviewResponse,
  ResearchResponse,
  RobustnessChartPoint,
  RobustnessHistoricalReference,
  RobustnessRecord,
  StandardPredictionResponse,
  TuningHistoricalReference,
  WithNoiseRequest,
  WithNoiseResponse,
} from "../types/api";

export const dashboardApi = {
  async getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    try {
      const res = await apiClient.get<HealthResponse>("/health", { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async listModels(signal?: AbortSignal): Promise<ModelsListResponse> {
    try {
      const res = await apiClient.get<ModelsListResponse>("/models", { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getModelsStatus(signal?: AbortSignal): Promise<ModelsStatusResponse> {
    try {
      const res = await apiClient.get<ModelsStatusResponse>("/models/status", { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async predictSingle(
    payload: { model_id: ModelId; text: string },
    signal?: AbortSignal
  ): Promise<StandardPredictionResponse> {
    try {
      const res = await apiClient.post<StandardPredictionResponse>("/sentiment/predict", payload, {
        timeout: INFERENCE_TIMEOUT_MS,
        signal,
      });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async compareModels(
    payload: { text: string; model_ids: ModelId[] },
    signal?: AbortSignal
  ): Promise<CompareResponse> {
    try {
      const res = await apiClient.post<CompareResponse>("/sentiment/compare", payload, {
        timeout: INFERENCE_TIMEOUT_MS,
        signal,
      });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async predictWithNoise(
    payload: WithNoiseRequest,
    signal?: AbortSignal
  ): Promise<WithNoiseResponse> {
    try {
      const res = await apiClient.post<WithNoiseResponse>("/sentiment/with-noise", payload, {
        timeout: INFERENCE_TIMEOUT_MS,
        signal,
      });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async generateNoise(
    payload: { text: string; noise_type: AutomaticNoiseType; severity: NoiseSeverity; seed: number },
    signal?: AbortSignal
  ): Promise<NoiseGenerateResponse> {
    try {
      const res = await apiClient.post<NoiseGenerateResponse>("/noise/generate", payload, { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getResearchOverview(signal?: AbortSignal): Promise<ResearchOverviewResponse> {
    try {
      const res = await apiClient.get<ResearchOverviewResponse>("/research/overview", { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getCleanResults(
    signal?: AbortSignal
  ): Promise<ResearchResponse<CleanResultRecord[], CleanHistoricalReference>> {
    try {
      const res = await apiClient.get<ResearchResponse<CleanResultRecord[], CleanHistoricalReference>>(
        "/research/clean-results",
        { signal }
      );
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getRobustness(
    params?: { model_id?: ModelId; noise_type?: "clean" | "typo" | "transliteration" },
    signal?: AbortSignal
  ): Promise<
    ResearchResponse<
      {
        records: RobustnessRecord[];
        chart_series: {
          typo: RobustnessChartPoint[];
          transliteration: RobustnessChartPoint[];
        };
        model_availability: Record<ModelId, string>;
      },
      RobustnessHistoricalReference
    >
  > {
    try {
      const res = await apiClient.get("/research/robustness", { params, signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getPerClassMetrics(
    signal?: AbortSignal
  ): Promise<ResearchResponse<PerClassMetricRecord[]>> {
    try {
      const res = await apiClient.get<ResearchResponse<PerClassMetricRecord[]>>(
        "/research/per-class-metrics",
        { signal }
      );
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getConfusionMatrices(
    signal?: AbortSignal
  ): Promise<ResearchResponse<ConfusionMatrixRecord[]>> {
    try {
      const res = await apiClient.get<ResearchResponse<ConfusionMatrixRecord[]>>(
        "/research/confusion-matrices",
        { signal }
      );
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  getConfusionMatrixImageUrl(modelId: ModelId): string {
    return `${API_BASE_URL}/research/confusion-matrices/${encodeURIComponent(modelId)}/image`;
  },

  async fetchConfusionMatrixImageBlob(modelId: ModelId, signal?: AbortSignal): Promise<string> {
    try {
      const res = await apiClient.get<Blob>(
        `/research/confusion-matrices/${encodeURIComponent(modelId)}/image`,
        { responseType: "blob", signal }
      );
      return URL.createObjectURL(res.data);
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getHyperparameters(
    signal?: AbortSignal
  ): Promise<ResearchResponse<HyperparameterRecord[]>> {
    try {
      const res = await apiClient.get<ResearchResponse<HyperparameterRecord[]>>(
        "/research/hyperparameters",
        { signal }
      );
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getTuning(
    signal?: AbortSignal
  ): Promise<
    ResearchResponse<
      {
        classical_tuning: Array<Record<string, unknown>> | null;
        transformer_tuning: Array<Record<string, unknown>> | null;
      },
      TuningHistoricalReference
    >
  > {
    try {
      const res = await apiClient.get("/research/tuning", { signal });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async getLimitations(
    signal?: AbortSignal
  ): Promise<ResearchResponse<ResearchLimitation[]>> {
    try {
      const res = await apiClient.get<ResearchResponse<ResearchLimitation[]>>(
        "/research/limitations",
        { signal }
      );
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },

  async evaluateDatasetCsv(
    params: {
      file: File;
      model_ids: ModelId[];
      noise_mode: DatasetNoiseMode;
      severity: NoiseSeverity;
      seed: number;
    },
    signal?: AbortSignal
  ): Promise<DatasetEvaluationResponse> {
    const form = new FormData();
    form.append("file", params.file);
    form.append("model_ids", params.model_ids.join(","));
    form.append("noise_mode", params.noise_mode);
    form.append("severity", String(params.severity));
    form.append("seed", String(params.seed));

    try {
      const res = await apiClient.post<DatasetEvaluationResponse>("/evaluation/dataset", form, {
        timeout: INFERENCE_TIMEOUT_MS,
        headers: { "Content-Type": "multipart/form-data" },
        signal,
      });
      return res.data;
    } catch (err) {
      throw normalizeApiError(err);
    }
  },
};
