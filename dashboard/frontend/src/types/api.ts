export type ModelId =
  | "classical_baseline"
  | "classical_tuned"
  | "muril"
  | "xlm_roberta"
  | "mbert";

export type SentimentLabel = "negative" | "neutral" | "positive";
export type SentimentLabelId = 0 | 1 | 2;
export type ScoreType = "probability" | "decision_function" | "unavailable";

export type InferenceStatus =
  | "success"
  | "not_configured"
  | "unavailable"
  | "loading_failed"
  | "inference_failed"
  | "timeout";

export type NoiseMode = "clean" | "manual" | "typo" | "transliteration";
export type AutomaticNoiseType = "typo" | "transliteration";
export type NoiseSeverity = 0.05 | 0.1 | 0.15 | 0.2;
export type DatasetNoiseMode = "clean" | "manual_paired" | "typo" | "transliteration";

export interface ApiErrorDetail {
  code: string;
  message: string;
  retryable?: boolean;
  details?: Array<{ field: string; message: string }>;
}

export interface HealthResponse {
  request_id: string;
  status: "ok" | "degraded";
  gateway: {
    status: string;
    environment: string;
    version: string;
    demo_auth_required?: boolean;
  };
  model_server: {
    status: string;
    process_status: string;
    inference_readiness: string;
    service_version: string;
    environment: string;
    device: {
      configured_device: string;
      resolved_device: string;
      cuda_available: boolean;
      device_name: string;
      torch_version: string | null;
    };
    model_registry_count: number;
    configured_models_count: number;
    configured_inference_mode: string;
    noise_engine_available: boolean;
    lazy_loading: boolean;
    cache: {
      cached_classical: string[];
      cached_transformers: string[];
      max_cached_transformers: number;
      currently_loading: string[];
    };
    hf_repo_id: string;
    hf_token_configured: boolean;
  } | null;
  error?: ApiErrorDetail;
}

export interface ModelRegistryEntry {
  model_id: ModelId;
  model_name: string;
  architecture: string;
  model_family: "classical" | "transformer";
  artifact_type: "joblib_pipeline" | "huggingface_checkpoint";
  hf_repo_id: string;
  artifact_subpath: string;
  revision: string;
  max_length: number | null;
  score_type: ScoreType;
  expected_label_mapping: Record<"0" | "1" | "2", SentimentLabel>;
  enabled: boolean;
  configured: boolean;
  configuration_status: "configured" | "not_configured";
  local_artifact_detected: boolean;
  hf_token_configured: boolean;
  cache_status: "loaded" | "loading" | "not_loaded";
  active_inferences: number;
  last_known_availability: string;
  last_error: string | null;
  notes: string;
}

export interface ModelsListResponse {
  request_id: string;
  count: number;
  hf_repo_id: string;
  canonical_label_mapping: Record<"0" | "1" | "2", SentimentLabel>;
  models: ModelRegistryEntry[];
}

export interface ModelsStatusResponse {
  request_id: string;
  cache: {
    cached_classical: string[];
    cached_transformers: string[];
    max_cached_transformers: number;
    currently_loading: string[];
  };
  device: {
    configured_device: string;
    resolved_device: string;
    cuda_available: boolean;
    device_name: string;
    torch_version: string | null;
  };
  models: Array<{
    model_id: ModelId;
    model_name: string;
    model_family: "classical" | "transformer";
    configured: boolean;
    local_artifact_detected: boolean;
    cache_status: "loaded" | "loading" | "not_loaded";
    active_inferences: number;
    last_known_availability: string;
    last_error: string | null;
  }>;
}

export interface PredictionPayload {
  label: SentimentLabel | null;
  label_id: SentimentLabelId | null;
  scores: Record<SentimentLabel, number> | null;
  score_type: ScoreType;
  score_note: string | null;
}

export interface TimingPayload {
  model_loading_ms: number | null;
  inference_ms: number | null;
  total_ms: number | null;
}

export interface PredictionMetadata {
  model_revision: string | null;
  device: string | null;
  architecture: string | null;
  max_length: number | null;
  truncated: boolean | null;
  token_count: number | null;
  cache_hit: boolean | null;
}

export interface StandardPredictionResponse {
  request_id: string;
  model_id: ModelId;
  model_name: string;
  status: InferenceStatus;
  prediction: PredictionPayload;
  timing: TimingPayload;
  metadata: PredictionMetadata;
  error: ApiErrorDetail | null;
}

export interface CompareResponse {
  request_id: string;
  text: string;
  results: StandardPredictionResponse[];
  summary: {
    requested_count: number;
    successful_count: number;
    failed_count: number;
    comparable_models_count: number;
    prediction_distribution: Partial<Record<SentimentLabel, number>>;
    majority_label: SentimentLabel | null;
    unanimous_agreement: boolean | null;
    agreement_ratio: number | null;
    score_comparability_warning: string;
  };
}

export interface WithNoiseRequest {
  text: string;
  noise_mode: NoiseMode;
  noisy_text?: string | null;
  severity?: NoiseSeverity | null;
  seed?: number;
  model_ids?: ModelId[];
  expected_sentiment?: SentimentLabel | null;
}

export interface PerturbationStats {
  text_changed?: boolean;
  original_char_count?: number;
  noisy_char_count?: number;
  original_word_count?: number;
  noisy_word_count?: number;
  changed_word_count?: number;
  realized_word_modification_ratio?: number;
  realized_char_diff_count?: number;
  realized_char_diff_ratio?: number;
}

export interface ModelCleanNoisyResult {
  model_id: ModelId;
  model_name: string;
  status: InferenceStatus;
  comparable: boolean;
  original: StandardPredictionResponse;
  noisy: StandardPredictionResponse | null;
  prediction_changed: boolean | null;
  original_correct: boolean | null;
  noisy_correct: boolean | null;
  total_model_ms: number | null;
  error: ApiErrorDetail | null;
}

export interface WithNoiseResponse {
  request_id: string;
  noise_info: {
    noise_mode: NoiseMode;
    original_text: string;
    noisy_text: string | null;
    requested_severity: number | null;
    seed: number | null;
    text_changed: boolean;
    perturbation_stats: PerturbationStats;
    status: string;
    note: string;
  };
  results: ModelCleanNoisyResult[];
  summary: {
    requested_models: number;
    successful_models: number;
    failed_models: number;
    comparable_models: number;
    original_prediction_distribution: Partial<Record<SentimentLabel, number>>;
    noisy_prediction_distribution: Partial<Record<SentimentLabel, number>>;
    unchanged_predictions_count: number;
    changed_predictions_count: number;
    prediction_stability_ratio: number | null;
    original_agreement: {
      comparable_count: number;
      majority_label: SentimentLabel | null;
      unanimous: boolean | null;
      agreement_ratio: number | null;
      distribution: Partial<Record<SentimentLabel, number>>;
    };
    noisy_agreement: {
      comparable_count: number;
      majority_label: SentimentLabel | null;
      unanimous: boolean | null;
      agreement_ratio: number | null;
      distribution: Partial<Record<SentimentLabel, number>>;
    };
    expected_sentiment: SentimentLabel | null;
    original_correct_count: number | null;
    noisy_correct_count: number | null;
    caveats: string[];
  };
}

export interface NoiseGenerateResponse {
  request_id: string;
  status: string;
  original_text: string;
  noisy_text: string;
  noise_type: AutomaticNoiseType;
  requested_severity: NoiseSeverity;
  seed: number;
  text_changed: boolean;
  perturbation_stats: PerturbationStats;
  note: string;
}

export interface CleanResultRecord {
  model_id: ModelId;
  model_name: string;
  evaluation_split: string;
  is_final_test_evaluation: boolean;
  macro_f1: number | null;
  accuracy: number | null;
  weighted_f1: number | null;
  sample_count: number | null;
  timestamp: string | null;
  data_status: "verified_artifact" | "unavailable_in_repo";
  source_artifact: string | null;
}

export interface RobustnessRecord {
  model_id: ModelId;
  model_name: string;
  noise_type: "clean" | "typo" | "transliteration";
  severity: number | null;
  severity_pct: string;
  clean_macro_f1: number | null;
  noisy_macro_f1: number | null;
  absolute_degradation: number | null;
  relative_degradation_pct: number | null;
  retention_pct: number | null;
  clean_accuracy: number | null;
  noisy_accuracy: number | null;
  accuracy_absolute_degradation: number | null;
  accuracy_retention_pct: number | null;
  weighted_f1: number | null;
  neg_f1: number | null;
  neu_f1: number | null;
  pos_f1: number | null;
  sample_count: number | null;
  seed: number | null;
  evaluation_split: string;
  experiment_status: "verified_artifact" | "unavailable_in_repo";
  source_artifact: string | null;
}

export interface RobustnessChartPoint {
  severity: number;
  severity_label: string;
  classical_baseline?: number | null;
  classical_tuned?: number | null;
  muril?: number | null;
  xlm_roberta?: number | null;
  mbert?: number | null;
}

export interface PerClassMetricRecord {
  model_id: ModelId;
  model_name: string;
  sentiment: SentimentLabel;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  support: number | null;
  evaluation_split: string;
  data_status: string;
  source_artifact: string | null;
}

export interface ConfusionMatrixRecord {
  model_id: ModelId;
  model_name: string;
  labels_order: SentimentLabel[];
  confusion_matrix: number[][] | null;
  sample_count: number | null;
  macro_f1: number | null;
  image_available: boolean;
  image_endpoint: string | null;
  evaluation_split: string;
  data_status: "verified_artifact" | "unavailable_in_repo";
  source_artifact: string | null;
}

export interface EpochHistoryEntry {
  epoch: number;
  train_loss: number;
  dev_loss: number;
  dev_macro_f1: number;
  dev_accuracy: number;
  dev_weighted_f1: number;
  epoch_duration_seconds: number;
}

export interface HyperparameterRecord {
  model_id: ModelId;
  model_name: string;
  config: Record<string, unknown> | null;
  truncation_analysis: Record<string, Record<string, number | string>> | null;
  epoch_history: EpochHistoryEntry[] | null;
  training_duration_seconds: number | null;
  data_status: "verified_artifact" | "unavailable_in_repo";
  source_artifacts: string[];
}

export interface ResearchLimitation {
  id: string;
  severity: "high" | "medium" | "low";
  title: string;
  description: string;
}

export interface ResearchOverviewResponse {
  request_id: string;
  project_title: string;
  research_title: string;
  dataset: {
    name: string;
    splits: { train: number; dev: number; test: number };
    evaluated_split: string;
    test_split_untouched: boolean;
    random_seed: number;
  };
  canonical_label_mapping: Record<string, SentimentLabel>;
  models_summary: CleanResultRecord[];
  artifacts_inventory: {
    clean_validation_status: string;
    robustness_status: string;
    robustness_model_availability: Record<ModelId, string>;
    tuning_status: string;
  };
  warnings: string[];
}

export interface TuningHistoricalReference {
  verified_in_repo: false;
  classical_tuning?: {
    c_values: number[];
    class_weights: Array<string | null>;
    total_configurations: number;
    original_c: number;
    best_recorded_c: number;
    best_recorded_class_weight: string | null;
    baseline_macro_f1: number;
    tuned_macro_f1: number;
    absolute_improvement: number;
    percentage_point_improvement: number;
  };
  mbert_trials_note?: string;
  note: string;
}

export interface RobustnessHistoricalReference {
  verified_in_repo: false;
  mbert?: {
    clean_macro_f1: number;
    typo: Record<string, number>;
    transliteration: Record<string, number>;
  };
  note: string;
}

export interface CleanHistoricalReference {
  verified_in_repo: false;
  classical_tuned?: {
    model_id: string;
    macro_f1: number;
    accuracy: number;
    weighted_f1: number;
    evaluation_split: string;
  };
  note: string;
}

export interface ResearchResponse<T = unknown, H = unknown> {
  request_id: string;
  evaluation_split: string;
  is_final_test_evaluation: boolean;
  data_status: string;
  source_artifacts: string[];
  data: T;
  warnings: string[];
  historical_reference?: H;
}

export interface DatasetMetricsBlock {
  evaluation_split: string;
  is_final_test_evaluation: boolean;
  model_name: string;
  primary_metric: string;
  macro_f1: number;
  accuracy: number;
  weighted_f1: number;
  per_class: Record<
    SentimentLabel,
    { precision: number; recall: number; f1: number; support: number }
  >;
  confusion_matrix: number[][];
  labels_order: SentimentLabel[];
  sample_count: number;
}

export interface ModelDatasetEvaluationResult {
  model_id: ModelId;
  model_name: string;
  status: string;
  evaluated_sample_count: number;
  failed_sample_count: number;
  total_rows: number;
  clean_metrics: DatasetMetricsBlock | null;
  noisy_metrics: DatasetMetricsBlock | null;
  degradation: {
    macro_f1_absolute_degradation: number | null;
    macro_f1_relative_degradation_pct: number | null;
    macro_f1_retention_pct: number | null;
    accuracy_absolute_degradation: number | null;
    accuracy_retention_pct: number | null;
  } | null;
  missing_classes_in_ground_truth: SentimentLabel[];
  missing_classes_in_predictions: SentimentLabel[];
  timing_ms: number | null;
  error: ApiErrorDetail | null;
}

export interface DatasetEvaluationResponse {
  request_id: string;
  noise_mode: DatasetNoiseMode;
  requested_severity: number | null;
  seed: number;
  total_rows: number;
  labels_order: SentimentLabel[];
  persisted: boolean;
  comparable_across_models: boolean;
  comparison_limitation_note: string | null;
  results: ModelDatasetEvaluationResult[];
  warnings: string[];
}
