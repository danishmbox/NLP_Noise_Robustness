"""Shared schema constants, enums, and error contracts."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


ALLOWED_MODEL_IDS: List[str] = [
    "classical_baseline",
    "classical_tuned",
    "muril",
    "xlm_roberta",
    "mbert",
]

CANONICAL_ID2LABEL: Dict[int, str] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

CANONICAL_LABEL2ID: Dict[str, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

ORDERED_LABELS: List[str] = ["negative", "neutral", "positive"]
ALLOWED_NOISE_SEVERITIES: List[float] = [0.05, 0.10, 0.15, 0.20]


class ScoreType(str, Enum):
    PROBABILITY = "probability"
    DECISION_FUNCTION = "decision_function"
    UNAVAILABLE = "unavailable"


class InferenceStatus(str, Enum):
    SUCCESS = "success"
    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"
    LOADING_FAILED = "loading_failed"
    INFERENCE_FAILED = "inference_failed"
    TIMEOUT = "timeout"


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Safe human-readable error description.")
    retryable: bool = Field(default=False)
