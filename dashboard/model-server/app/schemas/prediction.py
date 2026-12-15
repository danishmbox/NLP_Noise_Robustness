"""Schemas for single-model prediction, multi-model comparison, and clean vs noisy comparison."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import get_settings
from app.schemas.common import (
    ALLOWED_MODEL_IDS,
    ALLOWED_NOISE_SEVERITIES,
    CANONICAL_LABEL2ID,
    ErrorDetail,
    InferenceStatus,
    ScoreType,
)


class NoiseMode(str, Enum):
    CLEAN = "clean"
    MANUAL = "manual"
    TYPO = "typo"
    TRANSLITERATION = "transliteration"


def _validate_non_empty_text(value: str, field_name: str = "text") -> str:
    if value is None:
        raise ValueError(f"{field_name} is required.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    from app.dependencies import get_container
    max_chars = get_container().settings.max_input_characters
    if len(cleaned) > max_chars:
        raise ValueError(
            f"{field_name} exceeds maximum allowed length of {max_chars} characters "
            f"(received {len(cleaned)})."
        )
    return cleaned


def _validate_model_id_value(model_id: str) -> str:
    val = model_id.strip()
    if val not in ALLOWED_MODEL_IDS:
        raise ValueError(
            f"Invalid model_id '{model_id}'. Allowed models: {ALLOWED_MODEL_IDS}"
        )
    return val


def _validate_model_ids_list(model_ids: Optional[List[str]]) -> List[str]:
    if not model_ids:
        return list(ALLOWED_MODEL_IDS)
    seen = set()
    validated: List[str] = []
    for mid in model_ids:
        v = _validate_model_id_value(mid)
        if v not in seen:
            seen.add(v)
            validated.append(v)
    return validated


class PredictRequest(BaseModel):
    model_id: str = Field(..., examples=["muril"])
    text: str = Field(..., examples=["Ye movie bahut acchi hai"])

    @field_validator("model_id")
    @classmethod
    def check_model_id(cls, v: str) -> str:
        return _validate_model_id_value(v)

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_non_empty_text(v, "text")


class PredictionPayload(BaseModel):
    label: Optional[str] = Field(default=None, description="Predicted sentiment: negative, neutral, or positive.")
    label_id: Optional[int] = Field(default=None, description="Canonical label ID: 0=negative, 1=neutral, 2=positive.")
    scores: Optional[Dict[str, float]] = Field(
        default=None,
        description="Per-class scores keyed by canonical label. Softmax probabilities for transformers; raw decision margins for LinearSVC."
    )
    score_type: ScoreType = Field(default=ScoreType.UNAVAILABLE)
    score_note: Optional[str] = Field(default=None)


class TimingPayload(BaseModel):
    model_loading_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    total_ms: Optional[float] = None


class PredictionMetadata(BaseModel):
    model_revision: Optional[str] = None
    device: Optional[str] = None
    architecture: Optional[str] = None
    max_length: Optional[int] = None
    truncated: Optional[bool] = None
    token_count: Optional[int] = None
    cache_hit: Optional[bool] = None


class StandardPredictionResponse(BaseModel):
    request_id: str
    model_id: str
    model_name: str
    status: InferenceStatus
    prediction: PredictionPayload
    timing: TimingPayload
    metadata: PredictionMetadata
    error: Optional[ErrorDetail] = None


class CompareRequest(BaseModel):
    text: str = Field(..., examples=["Ye movie bahut acchi hai"])
    model_ids: Optional[List[str]] = Field(
        default=None,
        examples=[["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"]],
    )

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_non_empty_text(v, "text")

    @field_validator("model_ids")
    @classmethod
    def check_model_ids(cls, v: Optional[List[str]]) -> List[str]:
        return _validate_model_ids_list(v)


class CompareSummary(BaseModel):
    requested_count: int
    successful_count: int
    failed_count: int
    comparable_models_count: int
    prediction_distribution: Dict[str, int]
    majority_label: Optional[str] = None
    unanimous_agreement: Optional[bool] = None
    agreement_ratio: Optional[float] = None
    score_comparability_warning: str = (
        "LinearSVC decision_function scores and transformer softmax probabilities are on different "
        "mathematical scales and must not be combined into a single confidence ranking."
    )


class CompareResponse(BaseModel):
    request_id: str
    text: str
    results: List[StandardPredictionResponse]
    summary: CompareSummary


class WithNoiseRequest(BaseModel):
    text: str = Field(..., examples=["Ye movie bahut acchi hai"])
    noise_mode: NoiseMode = Field(..., examples=["manual"])
    noisy_text: Optional[str] = Field(default=None, examples=["Ye movi bohot achi h"])
    severity: Optional[float] = Field(default=0.10, examples=[0.10])
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    model_ids: Optional[List[str]] = Field(
        default=None,
        examples=[["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"]],
    )
    expected_sentiment: Optional[str] = Field(default=None, examples=["positive"])

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_non_empty_text(v, "text")

    @field_validator("noisy_text")
    @classmethod
    def check_noisy_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_non_empty_text(v, "noisy_text")

    @field_validator("model_ids")
    @classmethod
    def check_model_ids(cls, v: Optional[List[str]]) -> List[str]:
        return _validate_model_ids_list(v)

    @field_validator("expected_sentiment")
    @classmethod
    def check_expected_sentiment(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if cleaned not in CANONICAL_LABEL2ID:
            raise ValueError(
                f"Invalid expected_sentiment '{v}'. Allowed: {list(CANONICAL_LABEL2ID.keys())}"
            )
        return cleaned

    @model_validator(mode="after")
    def validate_mode_specific_fields(self) -> "WithNoiseRequest":
        if self.noise_mode == NoiseMode.MANUAL:
            if not self.noisy_text:
                raise ValueError("noisy_text is required when noise_mode is 'manual'.")
        elif self.noise_mode in {NoiseMode.TYPO, NoiseMode.TRANSLITERATION}:
            if self.severity is None:
                self.severity = 0.10
            if round(float(self.severity), 4) not in ALLOWED_NOISE_SEVERITIES:
                raise ValueError(
                    f"Unsupported severity {self.severity}. Allowed research severities: {ALLOWED_NOISE_SEVERITIES}"
                )
            self.severity = round(float(self.severity), 4)
        elif self.noise_mode == NoiseMode.CLEAN:
            self.severity = 0.0
        return self


class NoiseDetails(BaseModel):
    noise_mode: NoiseMode
    original_text: str
    noisy_text: Optional[str] = None
    requested_severity: Optional[float] = None
    seed: Optional[int] = None
    text_changed: bool
    perturbation_stats: Dict[str, Any] = Field(default_factory=dict)
    status: str = "applied"
    note: str


class ModelCleanNoisyResult(BaseModel):
    model_id: str
    model_name: str
    status: InferenceStatus
    comparable: bool
    original: StandardPredictionResponse
    noisy: Optional[StandardPredictionResponse] = None
    prediction_changed: Optional[bool] = None
    original_correct: Optional[bool] = None
    noisy_correct: Optional[bool] = None
    total_model_ms: Optional[float] = None
    error: Optional[ErrorDetail] = None


class CleanNoisySummary(BaseModel):
    requested_models: int
    successful_models: int
    failed_models: int
    comparable_models: int
    original_prediction_distribution: Dict[str, int]
    noisy_prediction_distribution: Dict[str, int]
    unchanged_predictions_count: int
    changed_predictions_count: int
    prediction_stability_ratio: Optional[float] = None
    original_agreement: Dict[str, Any]
    noisy_agreement: Dict[str, Any]
    expected_sentiment: Optional[str] = None
    original_correct_count: Optional[int] = None
    noisy_correct_count: Optional[int] = None
    caveats: List[str]


class WithNoiseResponse(BaseModel):
    request_id: str
    noise_info: NoiseDetails
    results: List[ModelCleanNoisyResult]
    summary: CleanNoisySummary
