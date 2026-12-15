"""
Labelled Dataset Evaluation Service.
Evaluates uploaded CSV or JSON labelled Hinglish sentiment datasets on selected trained models.
- Never persists uploaded user datasets to disk by default.
- Enforces strict file size, row count, and label validation.
- Reuses src.evaluation.metrics.compute_evaluation_metrics where available (with identical sklearn fallback).
"""

import csv
import io
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from app.config import REPO_ROOT, Settings, get_settings
from app.schemas.common import CANONICAL_LABEL2ID, ErrorDetail, InferenceStatus, ORDERED_LABELS
from app.schemas.evaluation import (
    DatasetEvaluationJsonRequest,
    DatasetEvaluationNoiseMode,
    DatasetEvaluationResponse,
    DatasetSampleRow,
    ModelDatasetEvaluationResult,
)
from app.services.inference import InferenceService
from app.services.noise_service import NoiseEngineUnavailableError, NoiseService
from app.services.research_service import compute_degradation_metrics

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.evaluation.metrics import compute_evaluation_metrics as _src_compute_metrics  # type: ignore
except Exception:
    _src_compute_metrics = None


def compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
    model_name: str,
) -> Dict[str, Any]:
    """Computes canonical classification metrics matching src/evaluation/metrics.py."""
    if _src_compute_metrics is not None:
        return _src_compute_metrics(y_true=y_true, y_pred=y_pred, model_name=model_name, split_name="user_upload")

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=ORDERED_LABELS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=ORDERED_LABELS, average="weighted", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ORDERED_LABELS, average=None, zero_division=0
    )
    per_class = {}
    for idx, label in enumerate(ORDERED_LABELS):
        per_class[label] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(support[idx]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=ORDERED_LABELS)
    return {
        "evaluation_split": "user_upload",
        "is_final_test_evaluation": False,
        "model_name": model_name,
        "primary_metric": "macro_f1",
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels_order": ORDERED_LABELS,
        "sample_count": len(y_true),
    }


def parse_csv_dataset_bytes(
    raw_bytes: bytes,
    max_rows: int,
    noise_mode: DatasetEvaluationNoiseMode,
) -> List[DatasetSampleRow]:
    """Parses and validates uploaded CSV in memory without saving to disk."""
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Uploaded CSV must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV is empty or missing a header row.")

    fieldnames = [f.strip() for f in reader.fieldnames if f]
    if "text" not in fieldnames or "sentiment" not in fieldnames:
        raise ValueError("CSV must include required columns: 'text' and 'sentiment'.")
    if noise_mode == DatasetEvaluationNoiseMode.MANUAL_PAIRED and "noisy_text" not in fieldnames:
        raise ValueError("CSV must include 'noisy_text' column when noise_mode is 'manual_paired'.")

    rows: List[DatasetSampleRow] = []
    for idx, raw_row in enumerate(reader, start=1):
        if idx > max_rows:
            raise ValueError(
                f"Uploaded dataset exceeds maximum allowed limit of {max_rows} rows."
            )
        rows.append(
            DatasetSampleRow(
                text=raw_row.get("text", ""),
                sentiment=raw_row.get("sentiment", ""),
                noisy_text=raw_row.get("noisy_text"),
            )
        )

    if not rows:
        raise ValueError("Uploaded CSV contains zero data rows.")
    return rows


class DatasetEvaluationService:
    """Evaluates user-provided labelled datasets on selected models."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        inference_service: Optional[InferenceService] = None,
        noise_service: Optional[NoiseService] = None,
    ):
        self.settings = settings or get_settings()
        self.inference = inference_service or InferenceService(self.settings)
        self.noise = noise_service or NoiseService()

    def evaluate(
        self,
        request_data: DatasetEvaluationJsonRequest,
        request_id: str,
    ) -> DatasetEvaluationResponse:
        if len(request_data.rows) > self.settings.max_dataset_rows:
            raise ValueError(
                f"Dataset row count ({len(request_data.rows)}) exceeds configured limit of {self.settings.max_dataset_rows}."
            )

        clean_texts = [r.text for r in request_data.rows]
        y_true = [r.sentiment for r in request_data.rows]
        warnings: List[str] = []

        # Build shared noisy_texts once if noisy mode selected
        noisy_texts: Optional[List[str]] = None
        if request_data.noise_mode == DatasetEvaluationNoiseMode.MANUAL_PAIRED:
            noisy_texts = [r.noisy_text or "" for r in request_data.rows]
        elif request_data.noise_mode in {
            DatasetEvaluationNoiseMode.TYPO,
            DatasetEvaluationNoiseMode.TRANSLITERATION,
        }:
            noisy_texts = []
            try:
                for txt in clean_texts:
                    # Use deterministic per-row seed derived from base seed? Or NoiseEngine sequentially!
                    # Sequential NoiseEngine(seed) matches src/noise/engine.py perturb_dataframe behavior.
                    pass
                from src.noise.engine import NoiseEngine  # type: ignore
                engine = NoiseEngine(seed=request_data.seed)
                for txt in clean_texts:
                    noisy_texts.append(
                        engine.perturb_text(
                            txt,
                            noise_type=request_data.noise_mode.value,
                            severity=float(request_data.severity or 0.10),
                        )
                    )
            except Exception as exc:
                raise NoiseEngineUnavailableError(f"Noise engine unavailable for dataset evaluation: {exc}") from exc

        missing_gt_classes = [lbl for lbl in ORDERED_LABELS if lbl not in set(y_true)]
        if missing_gt_classes:
            warnings.append(
                f"Uploaded dataset has 0 ground-truth samples for class(es): {missing_gt_classes}."
            )

        model_ids = request_data.model_ids or []
        results: List[ModelDatasetEvaluationResult] = []
        evaluated_counts: Dict[str, int] = {}

        for mid in model_ids:
            entry = self.inference.registry.get_entry(mid)
            t0 = time.perf_counter()

            clean_resps, clean_err = self.inference.predict_batch(
                model_id=mid,
                texts=clean_texts,
                request_id=request_id,
            )

            if clean_err is not None:
                results.append(
                    ModelDatasetEvaluationResult(
                        model_id=mid,
                        model_name=entry.model_name,
                        status="failed",
                        evaluated_sample_count=0,
                        failed_sample_count=len(clean_texts),
                        total_rows=len(clean_texts),
                        missing_classes_in_ground_truth=missing_gt_classes,
                        timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        error=clean_err,
                    )
                )
                continue

            valid_indices = [
                i for i, r in enumerate(clean_resps) if r.status == InferenceStatus.SUCCESS and r.prediction.label
            ]
            y_true_clean = [y_true[i] for i in valid_indices]
            y_pred_clean = [clean_resps[i].prediction.label for i in valid_indices if clean_resps[i].prediction.label]

            clean_metrics = compute_classification_metrics(y_true_clean, y_pred_clean, entry.model_name)
            missing_pred_classes = [lbl for lbl in ORDERED_LABELS if lbl not in set(y_pred_clean)]

            noisy_metrics = None
            degradation = None
            if noisy_texts is not None:
                noisy_resps, noisy_err = self.inference.predict_batch(
                    model_id=mid,
                    texts=noisy_texts,
                    request_id=request_id,
                )
                if noisy_err is None:
                    valid_noisy_idx = [
                        i
                        for i in valid_indices
                        if noisy_resps[i].status == InferenceStatus.SUCCESS and noisy_resps[i].prediction.label
                    ]
                    y_true_noisy = [y_true[i] for i in valid_noisy_idx]
                    y_pred_noisy = [
                        noisy_resps[i].prediction.label
                        for i in valid_noisy_idx
                        if noisy_resps[i].prediction.label
                    ]
                    noisy_metrics = compute_classification_metrics(y_true_noisy, y_pred_noisy, entry.model_name)
                    degradation = {
                        "macro_f1_absolute_degradation": compute_degradation_metrics(
                            clean_metrics["macro_f1"], noisy_metrics["macro_f1"]
                        )["absolute_degradation"],
                        "macro_f1_relative_degradation_pct": compute_degradation_metrics(
                            clean_metrics["macro_f1"], noisy_metrics["macro_f1"]
                        )["relative_degradation_pct"],
                        "macro_f1_retention_pct": compute_degradation_metrics(
                            clean_metrics["macro_f1"], noisy_metrics["macro_f1"]
                        )["retention_pct"],
                        "accuracy_absolute_degradation": compute_degradation_metrics(
                            clean_metrics["accuracy"], noisy_metrics["accuracy"]
                        )["absolute_degradation"],
                        "accuracy_retention_pct": compute_degradation_metrics(
                            clean_metrics["accuracy"], noisy_metrics["accuracy"]
                        )["retention_pct"],
                    }

            evaluated_counts[mid] = len(valid_indices)
            results.append(
                ModelDatasetEvaluationResult(
                    model_id=mid,
                    model_name=entry.model_name,
                    status="success",
                    evaluated_sample_count=len(valid_indices),
                    failed_sample_count=len(clean_texts) - len(valid_indices),
                    total_rows=len(clean_texts),
                    clean_metrics=clean_metrics,
                    noisy_metrics=noisy_metrics,
                    degradation=degradation,
                    missing_classes_in_ground_truth=missing_gt_classes,
                    missing_classes_in_predictions=missing_pred_classes,
                    timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=None,
                )
            )

        unique_counts = set(evaluated_counts.values())
        comparable_across_models = len(unique_counts) <= 1 and len(evaluated_counts) == len(model_ids)
        comparison_note = None
        if not comparable_across_models:
            comparison_note = (
                "Not all models evaluated the exact same set of rows (some models failed or were unavailable). "
                "Compare metrics only across models with identical evaluated_sample_count."
            )
            warnings.append(comparison_note)

        return DatasetEvaluationResponse(
            request_id=request_id,
            noise_mode=request_data.noise_mode,
            requested_severity=request_data.severity,
            seed=request_data.seed,
            total_rows=len(request_data.rows),
            labels_order=ORDERED_LABELS,
            persisted=False,
            comparable_across_models=comparable_across_models,
            comparison_limitation_note=comparison_note,
            results=results,
            warnings=warnings,
        )
