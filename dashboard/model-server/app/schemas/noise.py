"""Schemas for standalone noise generation endpoint."""

from enum import Enum
from typing import Any, Dict
from pydantic import BaseModel, Field, field_validator

from app.schemas.common import ALLOWED_NOISE_SEVERITIES
from app.schemas.prediction import _validate_non_empty_text


class AutomaticNoiseType(str, Enum):
    TYPO = "typo"
    TRANSLITERATION = "transliteration"


class NoiseGenerateRequest(BaseModel):
    text: str = Field(..., examples=["Ye movie bahut acchi hai"])
    noise_type: AutomaticNoiseType = Field(..., examples=["typo"])
    severity: float = Field(default=0.10, examples=[0.10])
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_non_empty_text(v, "text")

    @field_validator("severity")
    @classmethod
    def check_severity(cls, v: float) -> float:
        rounded = round(float(v), 4)
        if rounded not in ALLOWED_NOISE_SEVERITIES:
            raise ValueError(
                f"Unsupported severity {v}. Allowed research severities: {ALLOWED_NOISE_SEVERITIES}"
            )
        return rounded


class NoiseGenerateResponse(BaseModel):
    request_id: str
    status: str
    original_text: str
    noisy_text: str
    noise_type: AutomaticNoiseType
    requested_severity: float
    seed: int
    text_changed: bool
    perturbation_stats: Dict[str, Any]
    note: str
