"""Schemas for labelled dataset evaluation endpoints."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.common import ALLOWED_NOISE_SEVERITIES, CANONICAL_LABEL2ID, ErrorDetail
from app.schemas.prediction import _validate_model_ids_list, _validate_non_empty_text


class DatasetEvaluationNoiseMode(str, Enum):
    CLEAN = "clean"
    MANUAL_PAIRED = "manual_paired"
    TYPO = "typo"
    TRANSLITERATION = "transliteration"


class DatasetSampleRow(BaseModel):
    text: str
    sentiment: str
    noisy_text: Optional[str] = None

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_non_empty_text(v, "text")

    @field_validator("noisy_text")
    @classmethod
    def check_noisy_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        return _validate_non_empty_text(v, "noisy_text")

    @field_validator("sentiment")
    @classmethod
    def check_sentiment(cls, v: str) -> str:
        cleaned = str(v).strip().lower()
        if cleaned not in CANONICAL_LABEL2ID:
            raise ValueError(
                f"Invalid sentiment label '{v}'. Allowed: {list(CANONICAL_LABEL2ID.keys())}"
            )
        return cleaned


class DatasetEvaluationJsonRequest(BaseModel):
    rows: List[DatasetSampleRow] = Field(..., min_length=1)
    model_ids: Optional[List[str]] = None
    noise_mode: DatasetEvaluationNoiseMode = DatasetEvaluationNoiseMode.CLEAN
    severity: Optional[float] = Field(default=0.10)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("model_ids")
    @classmethod
    def check_models(cls, v: Optional[List[str]]) -> List[str]:
        return _validate_model_ids_list(v)

    @model_validator(mode="after")
    def validate_noise_params(self) -> "DatasetEvaluationJsonRequest":
        if self.noise_mode in {DatasetEvaluationNoiseMode.TYPO, DatasetEvaluationNoiseMode.TRANSLITERATION}:
            if self.severity is None:
                self.severity = 0.10
            rounded = round(float(self.severity), 4)
            if rounded not in ALLOWED_NOISE_SEVERITIES:
                raise ValueError(f"Unsupported severity {self.severity}. Allowed: {ALLOWED_NOISE_SEVERITIES}")
            self.severity = rounded
        elif self.noise_mode == DatasetEvaluationNoiseMode.MANUAL_PAIRED:
            missing_noisy = [idx for idx, row in enumerate(self.rows) if not row.noisy_text]
            if missing_noisy:
                raise ValueError(
                    f"manual_paired mode requires 'noisy_text' on every row. Missing on row indices: {missing_noisy[:5]}"
                )
        else:
            self.severity = 0.0
        return self


class ModelDatasetEvaluationResult(BaseModel):
    model_id: str
    model_name: str
    status: str
    evaluated_sample_count: int
    failed_sample_count: int
    total_rows: int
    clean_metrics: Optional[Dict[str, Any]] = None
    noisy_metrics: Optional[Dict[str, Any]] = None
    degradation: Optional[Dict[str, Optional[float]]] = None
    missing_classes_in_ground_truth: List[str] = Field(default_factory=list)
    missing_classes_in_predictions: List[str] = Field(default_factory=list)
    timing_ms: Optional[float] = None
    error: Optional[ErrorDetail] = None


class DatasetEvaluationResponse(BaseModel):
    request_id: str
    noise_mode: DatasetEvaluationNoiseMode
    requested_severity: Optional[float] = None
    seed: int
    total_rows: int
    labels_order: List[str]
    persisted: bool = False
    comparable_across_models: bool
    comparison_limitation_note: Optional[str] = None
    results: List[ModelDatasetEvaluationResult]
    warnings: List[str] = Field(default_factory=list)
