"""
Classical TF-IDF + LinearSVC inference service.

Loads serialized scikit-learn pipelines via joblib, verifies their fitted
`classes_` attribute against the canonical sentiment mapping (0=Negative,
1=Neutral, 2=Positive), and returns predictions paired with raw LinearSVC
decision-function margins (explicitly not probabilities).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from src.app_core.config import (
    CANONICAL_LOWER_TO_ID,
    CLASSICAL_MODELS,
    ID2LABEL,
)


class ClassicalModelError(RuntimeError):
    """Raised when a classical pipeline cannot be loaded or validated."""


@dataclass(frozen=True)
class LoadedClassicalModel:
    """Container for a validated scikit-learn pipeline and its class mapping."""

    key: str
    display_name: str
    artifact_path: Path
    artifact_size_mb: float
    pipeline: Any
    raw_classes: List[Any]
    raw_to_canonical_id: Dict[Any, int]
    ordered_display_classes: List[str]


@dataclass(frozen=True)
class PredictionResult:
    """Structured single-text prediction output."""

    model_key: str
    model_name: str
    input_text: str
    predicted_id: int
    predicted_label: str
    decision_scores: Optional[Dict[str, float]]
    winning_margin: Optional[float]
    verified_classes: List[str]
    score_type_label: str


def verify_pipeline_classes(pipeline: Any) -> Tuple[List[Any], Dict[Any, int], List[str]]:
    """
    Validates that a loaded scikit-learn pipeline exposes `predict` and `classes_`
    and aligns cleanly with 0=Negative, 1=Neutral, 2=Positive.
    """
    if not hasattr(pipeline, "predict"):
        raise ClassicalModelError("Loaded object does not implement .predict().")
    if not hasattr(pipeline, "classes_"):
        raise ClassicalModelError("Loaded pipeline has no fitted .classes_ attribute.")

    raw_classes = list(pipeline.classes_)
    if len(raw_classes) != 3:
        raise ClassicalModelError(
            f"Expected 3 sentiment classes, found {len(raw_classes)}: {raw_classes}"
        )

    raw_to_id: Dict[Any, int] = {}
    display_classes: List[str] = []

    for cls_val in raw_classes:
        if isinstance(cls_val, (int, np.integer)):
            cls_id = int(cls_val)
            if cls_id not in ID2LABEL:
                raise ClassicalModelError(
                    f"Unexpected integer class ID {cls_id} in pipeline.classes_: {raw_classes}"
                )
        else:
            normalized = str(cls_val).strip().lower()
            if normalized not in CANONICAL_LOWER_TO_ID:
                raise ClassicalModelError(
                    f"Unexpected string class '{cls_val}' in pipeline.classes_: {raw_classes}"
                )
            cls_id = CANONICAL_LOWER_TO_ID[normalized]

        raw_to_id[cls_val] = cls_id
        display_classes.append(ID2LABEL[cls_id])

    if set(raw_to_id.values()) != {0, 1, 2}:
        raise ClassicalModelError(
            f"Pipeline classes do not cover {{0, 1, 2}}: {raw_to_id}"
        )

    return raw_classes, raw_to_id, display_classes


def load_classical_model(model_key: str) -> LoadedClassicalModel:
    """Loads and validates a classical joblib pipeline by registry key."""
    if model_key not in CLASSICAL_MODELS:
        raise ClassicalModelError(f"Unknown classical model key: '{model_key}'.")

    spec = CLASSICAL_MODELS[model_key]
    artifact_path = spec.artifact_path

    if not artifact_path.exists() or not artifact_path.is_file():
        raise ClassicalModelError(
            f"Model artifact not found at expected path: {artifact_path}"
        )

    try:
        pipeline = joblib.load(artifact_path)
    except Exception as exc:
        raise ClassicalModelError(
            f"Failed to deserialize joblib pipeline '{artifact_path.name}': {exc}"
        ) from exc

    raw_classes, raw_to_id, display_classes = verify_pipeline_classes(pipeline)
    size_mb = round(artifact_path.stat().st_size / (1024 * 1024), 3)

    return LoadedClassicalModel(
        key=spec.key,
        display_name=spec.display_name,
        artifact_path=artifact_path,
        artifact_size_mb=size_mb,
        pipeline=pipeline,
        raw_classes=raw_classes,
        raw_to_canonical_id=raw_to_id,
        ordered_display_classes=display_classes,
    )


def predict_classical(loaded_model: LoadedClassicalModel, text: str) -> PredictionResult:
    """
    Runs inference on a single Hinglish text string using a loaded classical pipeline.

    Raises:
        ValueError: If text is empty or whitespace-only.
        ClassicalModelError: If prediction fails or returns an unmapped label.
    """
    if text is None or not str(text).strip():
        raise ValueError("Please enter non-empty Hinglish text before running prediction.")

    cleaned_text = str(text).strip()

    try:
        raw_pred = loaded_model.pipeline.predict([cleaned_text])[0]
    except Exception as exc:
        raise ClassicalModelError(f"Inference failed: {exc}") from exc

    if raw_pred not in loaded_model.raw_to_canonical_id:
        raise ClassicalModelError(
            f"Model returned unexpected class '{raw_pred}' outside verified classes "
            f"{loaded_model.raw_classes}."
        )

    pred_id = loaded_model.raw_to_canonical_id[raw_pred]
    pred_label = ID2LABEL[pred_id]

    decision_scores: Optional[Dict[str, float]] = None
    winning_margin: Optional[float] = None

    if hasattr(loaded_model.pipeline, "decision_function"):
        try:
            raw_margins = loaded_model.pipeline.decision_function([cleaned_text])
            margins_1d = np.asarray(raw_margins, dtype=float).reshape(-1)
            if len(margins_1d) == len(loaded_model.ordered_display_classes):
                decision_scores = {
                    cls_name: round(float(score), 4)
                    for cls_name, score in zip(loaded_model.ordered_display_classes, margins_1d)
                }
                winning_margin = decision_scores.get(pred_label)
        except Exception:
            decision_scores = None
            winning_margin = None

    return PredictionResult(
        model_key=loaded_model.key,
        model_name=loaded_model.display_name,
        input_text=cleaned_text,
        predicted_id=pred_id,
        predicted_label=pred_label,
        decision_scores=decision_scores,
        winning_margin=winning_margin,
        verified_classes=[str(c) for c in loaded_model.raw_classes],
        score_type_label="LinearSVC Decision Margin (raw signed distance, not a probability)",
    )
