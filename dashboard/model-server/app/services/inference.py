"""
Model Inference and Clean-vs-Noisy Comparison Service.
Handles classical LinearSVC pipelines and transformer models uniformly while
preserving mathematical honesty (decision_function margins vs softmax probabilities).
"""

import time
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import Settings, get_settings
from app.schemas.common import (
    CANONICAL_ID2LABEL,
    CANONICAL_LABEL2ID,
    ErrorDetail,
    InferenceStatus,
    ORDERED_LABELS,
    ScoreType,
)
from app.schemas.prediction import (
    CleanNoisySummary,
    CompareResponse,
    CompareSummary,
    ModelCleanNoisyResult,
    NoiseDetails,
    NoiseMode,
    PredictionMetadata,
    PredictionPayload,
    StandardPredictionResponse,
    TimingPayload,
    WithNoiseRequest,
    WithNoiseResponse,
)
from app.services.model_loader import LazyModelManager, LoadedModelArtifact, ModelLoadException
from app.services.model_registry import ModelRegistryEntry, ModelRegistryService
from app.services.noise_service import NoiseService
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _normalize_predicted_label(raw_label: Any) -> Tuple[str, int]:
    """Maps raw model prediction (string or int) to canonical (label, label_id)."""
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if idx in CANONICAL_ID2LABEL:
            return CANONICAL_ID2LABEL[idx], idx
        raise ValueError(f"Unexpected numeric predicted label: {idx}")

    text_label = str(raw_label).strip().lower()
    if text_label in CANONICAL_LABEL2ID:
        return text_label, CANONICAL_LABEL2ID[text_label]
    if text_label.isdigit() and int(text_label) in CANONICAL_ID2LABEL:
        idx = int(text_label)
        return CANONICAL_ID2LABEL[idx], idx
    raise ValueError(f"Unexpected predicted sentiment label: '{raw_label}'")


def _map_classical_decision_scores(pipeline: Any, raw_scores: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Maps LinearSVC decision_function output columns using the fitted classifier's actual classes_.
    Never converts decision margins into fake probability percentages.
    """
    classes = getattr(pipeline, "classes_", None)
    if classes is None and hasattr(pipeline, "named_steps"):
        clf = pipeline.named_steps.get("classifier")
        classes = getattr(clf, "classes_", None)

    if classes is None or len(raw_scores) != len(classes):
        return None

    mapped: Dict[str, float] = {}
    for cls_val, score in zip(classes, raw_scores):
        canon_label, _ = _normalize_predicted_label(cls_val)
        mapped[canon_label] = round(float(score), 6)

    # Return in canonical label order when all 3 are present
    return {lbl: mapped[lbl] for lbl in ORDERED_LABELS if lbl in mapped}


def _compute_agreement_stats(labels: List[str]) -> Dict[str, Any]:
    if not labels:
        return {
            "comparable_count": 0,
            "majority_label": None,
            "unanimous": None,
            "agreement_ratio": None,
            "distribution": {},
        }
    counts = Counter(labels)
    top_label, top_count = counts.most_common(1)[0]
    # Handle tie explicitly
    tied = [lbl for lbl, cnt in counts.items() if cnt == top_count]
    majority = top_label if len(tied) == 1 else None
    return {
        "comparable_count": len(labels),
        "majority_label": majority,
        "unanimous": len(counts) == 1,
        "agreement_ratio": round(top_count / len(labels), 4),
        "distribution": {lbl: counts.get(lbl, 0) for lbl in ORDERED_LABELS if counts.get(lbl, 0) > 0},
    }


class InferenceService:
    """Executes single, batch, comparison, and clean-vs-noisy predictions."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        registry: Optional[ModelRegistryService] = None,
        loader: Optional[LazyModelManager] = None,
        noise_service: Optional[NoiseService] = None,
    ):
        self.settings = settings or get_settings()
        self.registry = registry or ModelRegistryService(self.settings)
        self.loader = loader or LazyModelManager(self.settings, self.registry)
        self.noise_service = noise_service or NoiseService()
        self._inference_semaphore = threading.BoundedSemaphore(self.settings.max_concurrent_inferences)

    def _run_classical_batch(
        self,
        artifact: LoadedModelArtifact,
        texts: List[str],
    ) -> List[Dict[str, Any]]:
        preds = artifact.pipeline.predict(texts)
        decision_scores = None
        if hasattr(artifact.pipeline, "decision_function"):
            try:
                raw_df = artifact.pipeline.decision_function(texts)
                decision_scores = np.asarray(raw_df)
            except Exception:
                decision_scores = None

        outputs: List[Dict[str, Any]] = []
        for idx, pred in enumerate(preds):
            label, label_id = _normalize_predicted_label(pred)
            scores_dict: Optional[Dict[str, float]] = None
            score_type = ScoreType.UNAVAILABLE
            score_note = "Decision function unavailable on classical pipeline."

            if decision_scores is not None:
                row_scores = decision_scores[idx] if decision_scores.ndim == 2 else decision_scores
                mapped = _map_classical_decision_scores(artifact.pipeline, row_scores)
                if mapped is not None:
                    scores_dict = mapped
                    score_type = ScoreType.DECISION_FUNCTION
                    score_note = "Raw LinearSVC decision_function margins (not calibrated probabilities)."

            outputs.append(
                {
                    "label": label,
                    "label_id": label_id,
                    "scores": scores_dict,
                    "score_type": score_type,
                    "score_note": score_note,
                    "truncated": None,
                    "token_count": None,
                }
            )
        return outputs

    def _run_transformer_batch(
        self,
        artifact: LoadedModelArtifact,
        texts: List[str],
    ) -> List[Dict[str, Any]]:
        import torch

        max_len = artifact.max_length or self.settings.model_max_length
        batch_size = self.settings.max_batch_size
        outputs: List[Dict[str, Any]] = []

        artifact.model.eval()
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]

                # Check truncation & token counts safely
                trunc_flags: List[bool] = []
                tok_counts: List[int] = []
                for txt in chunk:
                    try:
                        raw_ids = artifact.tokenizer.encode(txt, add_special_tokens=True, truncation=False)
                        tok_counts.append(len(raw_ids))
                        trunc_flags.append(len(raw_ids) > max_len)
                    except Exception:
                        tok_counts.append(0)
                        trunc_flags.append(False)

                enc = artifact.tokenizer(
                    chunk,
                    max_length=max_len,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(artifact.device) for k, v in enc.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}

                model_out = artifact.model(**enc)
                logits = model_out.logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                pred_ids = np.argmax(probs, axis=-1)

                for i, pred_idx in enumerate(pred_ids):
                    pid = int(pred_idx)
                    label = artifact.id2label[pid]
                    label_id = CANONICAL_LABEL2ID[label]
                    prob_row = probs[i]
                    scores_map = {
                        artifact.id2label[c_idx]: round(float(prob_row[c_idx]), 6)
                        for c_idx in sorted(artifact.id2label.keys())
                    }
                    outputs.append(
                        {
                            "label": label,
                            "label_id": label_id,
                            "scores": {lbl: scores_map[lbl] for lbl in ORDERED_LABELS},
                            "score_type": ScoreType.PROBABILITY,
                            "score_note": "Softmax probability over model logits (uncalibrated).",
                            "truncated": trunc_flags[i],
                            "token_count": tok_counts[i],
                        }
                    )
        return outputs

    def predict_batch(
        self,
        model_id: str,
        texts: List[str],
        request_id: str,
    ) -> Tuple[List[StandardPredictionResponse], Optional[ErrorDetail]]:
        """Runs batch inference for a single model, returning per-item StandardPredictionResponse."""
        entry = self.registry.get_entry(model_id)
        total_start = time.perf_counter()

        acquired = self._inference_semaphore.acquire(timeout=self.settings.inference_timeout_seconds)
        if not acquired:
            err = ErrorDetail(
                code="INFERENCE_CONCURRENCY_TIMEOUT",
                message=f"Timed out waiting for inference slot for model '{model_id}'.",
                retryable=True,
            )
            return [
                self._error_response(request_id, entry, InferenceStatus.TIMEOUT, err, total_start)
                for _ in texts
            ], err

        try:
            with self.loader.acquire_model(model_id) as (artifact, cache_hit):
                inf_start = time.perf_counter()
                if artifact.model_family == "classical":
                    raw_results = self._run_classical_batch(artifact, texts)
                else:
                    raw_results = self._run_transformer_batch(artifact, texts)
                inf_ms = round((time.perf_counter() - inf_start) * 1000.0, 2)
                load_ms = 0.0 if cache_hit else artifact.load_duration_ms
                total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

                responses: List[StandardPredictionResponse] = []
                per_item_inf_ms = round(inf_ms / max(1, len(texts)), 2)
                for item in raw_results:
                    responses.append(
                        StandardPredictionResponse(
                            request_id=request_id,
                            model_id=entry.model_id,
                            model_name=entry.model_name,
                            status=InferenceStatus.SUCCESS,
                            prediction=PredictionPayload(
                                label=item["label"],
                                label_id=item["label_id"],
                                scores=item["scores"],
                                score_type=item["score_type"],
                                score_note=item["score_note"],
                            ),
                            timing=TimingPayload(
                                model_loading_ms=load_ms,
                                inference_ms=per_item_inf_ms if len(texts) > 1 else inf_ms,
                                total_ms=total_ms if len(texts) == 1 else None,
                            ),
                            metadata=PredictionMetadata(
                                model_revision=artifact.revision,
                                device=artifact.device,
                                architecture=entry.architecture,
                                max_length=artifact.max_length,
                                truncated=item["truncated"],
                                token_count=item["token_count"],
                                cache_hit=cache_hit,
                            ),
                            error=None,
                        )
                    )
                return responses, None
        except ModelLoadException as exc:
            err = ErrorDetail(code=exc.code, message=exc.message, retryable=exc.retryable)
            return [
                self._error_response(request_id, entry, exc.status, err, total_start)
                for _ in texts
            ], err
        except Exception as exc:
            logger.exception("Unexpected inference failure", extra={"extra_fields": {"model_id": model_id}})
            err = ErrorDetail(
                code="INFERENCE_ERROR",
                message=f"Inference failed for model '{model_id}': {str(exc)[:200]}",
                retryable=False,
            )
            return [
                self._error_response(request_id, entry, InferenceStatus.INFERENCE_FAILED, err, total_start)
                for _ in texts
            ], err
        finally:
            self._inference_semaphore.release()

    def predict_single(self, model_id: str, text: str, request_id: str) -> StandardPredictionResponse:
        responses, _ = self.predict_batch(model_id=model_id, texts=[text], request_id=request_id)
        return responses[0]

    def compare_models(
        self,
        text: str,
        model_ids: List[str],
        request_id: str,
    ) -> CompareResponse:
        results: List[StandardPredictionResponse] = []
        # Execute sequentially to honor bounded transformer memory (MAX_CACHED_TRANSFORMERS=1)
        for mid in model_ids:
            results.append(self.predict_single(model_id=mid, text=text, request_id=request_id))

        successful_labels = [
            r.prediction.label
            for r in results
            if r.status == InferenceStatus.SUCCESS and r.prediction.label is not None
        ]
        failed_count = len(results) - len(successful_labels)
        agreement = _compute_agreement_stats(successful_labels)

        summary = CompareSummary(
            requested_count=len(model_ids),
            successful_count=len(successful_labels),
            failed_count=failed_count,
            comparable_models_count=len(successful_labels),
            prediction_distribution=agreement["distribution"],
            majority_label=agreement["majority_label"],
            unanimous_agreement=agreement["unanimous"],
            agreement_ratio=agreement["agreement_ratio"],
        )
        return CompareResponse(
            request_id=request_id,
            text=text,
            results=results,
            summary=summary,
        )

    def predict_with_noise(
        self,
        payload: WithNoiseRequest,
        request_id: str,
    ) -> WithNoiseResponse:
        # Step 1: Generate or prepare the single shared clean/noisy input pair ONCE
        if payload.noise_mode == NoiseMode.CLEAN:
            noisy_text = payload.text
            stats = self.noise_service.compute_perturbation_stats(payload.text, noisy_text)
            noise_details = NoiseDetails(
                noise_mode=NoiseMode.CLEAN,
                original_text=payload.text,
                noisy_text=noisy_text,
                requested_severity=0.0,
                seed=payload.seed,
                text_changed=False,
                perturbation_stats=stats,
                status="clean_only",
                note="Clean-only comparison requested; noisy text equals original text.",
            )
        elif payload.noise_mode == NoiseMode.MANUAL:
            noisy_text = payload.noisy_text or ""
            stats = self.noise_service.compute_perturbation_stats(payload.text, noisy_text)
            noise_details = NoiseDetails(
                noise_mode=NoiseMode.MANUAL,
                original_text=payload.text,
                noisy_text=noisy_text,
                requested_severity=None,
                seed=payload.seed,
                text_changed=stats["text_changed"],
                perturbation_stats=stats,
                status="manual",
                note="User-provided manual noisy text applied identically to all selected models.",
            )
        else:
            generated = self.noise_service.generate_noisy_text(
                text=payload.text,
                noise_type=payload.noise_mode.value,
                severity=float(payload.severity or 0.10),
                seed=payload.seed,
            )
            noisy_text = generated["noisy_text"]
            noise_details = NoiseDetails(
                noise_mode=payload.noise_mode,
                original_text=payload.text,
                noisy_text=noisy_text,
                requested_severity=generated["requested_severity"],
                seed=payload.seed,
                text_changed=generated["text_changed"],
                perturbation_stats=generated["perturbation_stats"],
                status=generated["status"],
                note=generated["note"],
            )

        # Step 2: Run each selected model on BOTH inputs in a single model acquisition
        # so the transformer isn't loaded twice!
        model_results: List[ModelCleanNoisyResult] = []
        for mid in payload.model_ids:
            model_start = time.perf_counter()
            pair_responses, pair_err = self.predict_batch(
                model_id=mid,
                texts=[payload.text, noisy_text],
                request_id=request_id,
            )
            orig_resp, noisy_resp = pair_responses[0], pair_responses[1]
            total_model_ms = round((time.perf_counter() - model_start) * 1000.0, 2)

            if orig_resp.status == InferenceStatus.SUCCESS and noisy_resp.status == InferenceStatus.SUCCESS:
                orig_lbl = orig_resp.prediction.label
                noisy_lbl = noisy_resp.prediction.label
                pred_changed = orig_lbl != noisy_lbl
                orig_correct = (orig_lbl == payload.expected_sentiment) if payload.expected_sentiment else None
                noisy_correct = (noisy_lbl == payload.expected_sentiment) if payload.expected_sentiment else None
                model_results.append(
                    ModelCleanNoisyResult(
                        model_id=mid,
                        model_name=orig_resp.model_name,
                        status=InferenceStatus.SUCCESS,
                        comparable=True,
                        original=orig_resp,
                        noisy=noisy_resp,
                        prediction_changed=pred_changed,
                        original_correct=orig_correct,
                        noisy_correct=noisy_correct,
                        total_model_ms=total_model_ms,
                        error=None,
                    )
                )
            else:
                model_results.append(
                    ModelCleanNoisyResult(
                        model_id=mid,
                        model_name=orig_resp.model_name,
                        status=orig_resp.status if orig_resp.status != InferenceStatus.SUCCESS else noisy_resp.status,
                        comparable=False,
                        original=orig_resp,
                        noisy=noisy_resp,
                        prediction_changed=None,
                        original_correct=None,
                        noisy_correct=None,
                        total_model_ms=total_model_ms,
                        error=pair_err or orig_resp.error or noisy_resp.error,
                    )
                )

        # Step 3: Aggregate comparison stats ONLY over comparable successful models
        comparable = [r for r in model_results if r.comparable]
        orig_labels = [r.original.prediction.label for r in comparable if r.original.prediction.label]
        noisy_labels = [r.noisy.prediction.label for r in comparable if r.noisy and r.noisy.prediction.label]

        orig_agreement = _compute_agreement_stats(orig_labels)
        noisy_agreement = _compute_agreement_stats(noisy_labels)

        unchanged_count = sum(1 for r in comparable if r.prediction_changed is False)
        changed_count = sum(1 for r in comparable if r.prediction_changed is True)
        stability_ratio = round(unchanged_count / len(comparable), 4) if comparable else None

        orig_correct_count = (
            sum(1 for r in comparable if r.original_correct is True) if payload.expected_sentiment else None
        )
        noisy_correct_count = (
            sum(1 for r in comparable if r.noisy_correct is True) if payload.expected_sentiment else None
        )

        caveats = [
            "Single-sentence prediction stability measures consistency between clean and noisy inputs, NOT accuracy or Macro-F1.",
            "A model can remain consistent while predicting the incorrect sentiment on both clean and noisy inputs.",
            "LinearSVC decision_function margins and transformer softmax probabilities are not directly comparable.",
        ]
        if not noise_details.text_changed and payload.noise_mode != NoiseMode.CLEAN:
            caveats.append(
                "Noisy text is identical to original text at this severity/input; predictions reflect identical input strings."
            )

        summary = CleanNoisySummary(
            requested_models=len(payload.model_ids),
            successful_models=len(comparable),
            failed_models=len(model_results) - len(comparable),
            comparable_models=len(comparable),
            original_prediction_distribution=orig_agreement["distribution"],
            noisy_prediction_distribution=noisy_agreement["distribution"],
            unchanged_predictions_count=unchanged_count,
            changed_predictions_count=changed_count,
            prediction_stability_ratio=stability_ratio,
            original_agreement=orig_agreement,
            noisy_agreement=noisy_agreement,
            expected_sentiment=payload.expected_sentiment,
            original_correct_count=orig_correct_count,
            noisy_correct_count=noisy_correct_count,
            caveats=caveats,
        )

        return WithNoiseResponse(
            request_id=request_id,
            noise_info=noise_details,
            results=model_results,
            summary=summary,
        )

    def _error_response(
        self,
        request_id: str,
        entry: ModelRegistryEntry,
        status: InferenceStatus,
        error: ErrorDetail,
        start_time: float,
    ) -> StandardPredictionResponse:
        return StandardPredictionResponse(
            request_id=request_id,
            model_id=entry.model_id,
            model_name=entry.model_name,
            status=status,
            prediction=PredictionPayload(
                label=None,
                label_id=None,
                scores=None,
                score_type=ScoreType.UNAVAILABLE,
                score_note=None,
            ),
            timing=TimingPayload(
                model_loading_ms=None,
                inference_ms=None,
                total_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
            ),
            metadata=PredictionMetadata(
                model_revision=entry.revision,
                device=None,
                architecture=entry.architecture,
                max_length=entry.max_length,
                truncated=None,
                token_count=None,
                cache_hit=False,
            ),
            error=error,
        )
