"""
Lazy Model Loader and Memory Manager.
- Never loads all models at startup.
- Loads models on demand with per-model locking to avoid duplicate concurrent loads.
- Bounds active cached transformer models (default: 1) with LRU eviction.
- Prevents evicting models currently executing inference (active_inferences > 0).
- Releases references, runs gc.collect(), and clears CUDA cache on eviction.
- Never silently substitutes pretrained base checkpoints when fine-tuned weights fail to load.
"""

import gc
import time
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from app.config import Settings, get_settings
from app.schemas.common import CANONICAL_ID2LABEL, InferenceStatus
from app.services.model_registry import ModelRegistryEntry, ModelRegistryService
from app.utils.logging import get_logger
from app.utils.security import redact_secrets

logger = get_logger(__name__)


class ModelLoadException(Exception):
    """Typed exception mapping failures to standardized InferenceStatus values."""

    def __init__(self, status: InferenceStatus, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass
class LoadedModelArtifact:
    model_id: str
    model_family: str
    revision: str
    device: str
    max_length: Optional[int]
    pipeline: Any = None
    model: Any = None
    tokenizer: Any = None
    id2label: Dict[int, str] = field(default_factory=lambda: dict(CANONICAL_ID2LABEL))
    loaded_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    load_duration_ms: float = 0.0
    active_inferences: int = 0


def validate_canonical_id2label(raw_config: Any) -> Dict[int, str]:
    """Validates transformer id2label matches canonical {0: 'negative', 1: 'neutral', 2: 'positive'}."""
    if hasattr(raw_config, "id2label"):
        raw_id2label = raw_config.id2label
    elif isinstance(raw_config, dict):
        raw_id2label = raw_config.get("id2label", raw_config)
    else:
        raise ValueError("Missing id2label in transformer model config.")

    if not raw_id2label:
        raise ValueError("Transformer config.id2label is empty.")

    normalized: Dict[int, str] = {}
    for k, v in raw_id2label.items():
        normalized[int(k)] = str(v).strip().lower()

    if normalized != CANONICAL_ID2LABEL:
        raise ValueError(
            f"Label mapping mismatch: expected {CANONICAL_ID2LABEL}, got {normalized}."
        )
    return normalized


class LazyModelManager:
    """Thread-safe lazy model loader with bounded transformer LRU cache."""

    def __init__(self, settings: Optional[Settings] = None, registry: Optional[ModelRegistryService] = None):
        self.settings = settings or get_settings()
        self.registry = registry or ModelRegistryService(self.settings)

        self._cache_lock = threading.RLock()
        self._model_locks: Dict[str, threading.RLock] = {
            entry.model_id: threading.RLock() for entry in self.registry.list_entries()
        }
        self._loading_models: set[str] = set()
        self._classical_cache: Dict[str, LoadedModelArtifact] = {}
        self._transformer_cache: "OrderedDict[str, LoadedModelArtifact]" = OrderedDict()

    def resolve_device(self) -> str:
        """Resolves execution device safely without forcing CUDA when unavailable."""
        configured = self.settings.model_device
        if configured == "cpu":
            return "cpu"
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False

        if configured == "cuda":
            return "cuda" if has_cuda else "cpu"
        return "cuda" if has_cuda else "cpu"

    def get_device_info(self) -> Dict[str, Any]:
        """Reports device availability without loading models."""
        try:
            import torch
            cuda_avail = bool(torch.cuda.is_available())
            device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
            torch_version = torch.__version__
        except ImportError:
            cuda_avail = False
            device_name = "CPU (torch not installed)"
            torch_version = None

        return {
            "configured_device": self.settings.model_device,
            "resolved_device": self.resolve_device(),
            "cuda_available": cuda_avail,
            "device_name": device_name,
            "torch_version": torch_version,
        }

    def is_cached(self, model_id: str) -> bool:
        with self._cache_lock:
            return model_id in self._classical_cache or model_id in self._transformer_cache

    def is_loading(self, model_id: str) -> bool:
        with self._cache_lock:
            return model_id in self._loading_models

    def active_inferences_for(self, model_id: str) -> int:
        with self._cache_lock:
            art = self._classical_cache.get(model_id) or self._transformer_cache.get(model_id)
            return art.active_inferences if art else 0

    def cache_snapshot(self) -> Dict[str, Any]:
        with self._cache_lock:
            return {
                "cached_classical": list(self._classical_cache.keys()),
                "cached_transformers": list(self._transformer_cache.keys()),
                "max_cached_transformers": self.settings.max_cached_transformers,
                "currently_loading": sorted(self._loading_models),
            }

    def _evict_transformers_if_needed(self, incoming_model_id: str, max_keep: int) -> None:
        """Evicts least-recently-used inactive transformers to respect memory bounds."""
        with self._cache_lock:
            target_limit = max(0, max_keep)
            # Evict until len(cache) <= target_limit (when incoming is already excluded or counted)
            keys_in_lru_order = list(self._transformer_cache.keys())
            for candidate_id in keys_in_lru_order:
                if len(self._transformer_cache) <= target_limit:
                    break
                if candidate_id == incoming_model_id:
                    continue
                candidate = self._transformer_cache[candidate_id]
                if candidate.active_inferences > 0:
                    logger.info(
                        "Skipping eviction of active model",
                        extra={"extra_fields": {"model_id": candidate_id, "active": candidate.active_inferences}},
                    )
                    continue
                self._evict_single_transformer(candidate_id)

    def _evict_single_transformer(self, model_id: str) -> bool:
        with self._cache_lock:
            entry = self._transformer_cache.get(model_id)
            if not entry or entry.active_inferences > 0:
                return False
            self._transformer_cache.pop(model_id, None)
            entry.model = None
            entry.tokenizer = None
            entry.pipeline = None
            del entry

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        logger.info("Evicted transformer model from memory cache", extra={"extra_fields": {"model_id": model_id}})
        return True

    def _download_or_resolve_classical_path(self, entry: ModelRegistryEntry) -> Path:
        local = entry.resolved_local_path(self.settings)
        if local is not None:
            if local.is_dir():
                joblibs = list(local.glob("*.joblib"))
                if not joblibs:
                    raise ModelLoadException(
                        InferenceStatus.UNAVAILABLE,
                        "MODEL_ARTIFACT_NOT_FOUND",
                        f"No .joblib pipeline file found in local directory for '{entry.model_id}'.",
                    )
                return joblibs[0]
            return local

        if not entry.hf_repo_id or not entry.artifact_path:
            raise ModelLoadException(
                InferenceStatus.NOT_CONFIGURED,
                "MODEL_NOT_CONFIGURED",
                f"Model '{entry.model_id}' does not have a configured Hugging Face path or local path.",
            )

        return self._hf_download_file(entry)

    def _download_or_resolve_transformer_dir(self, entry: ModelRegistryEntry) -> Path:
        local = entry.resolved_local_path(self.settings)
        if local is not None and local.is_dir():
            if (local / "config.json").exists():
                return local
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "INVALID_CHECKPOINT_DIRECTORY",
                f"Local directory for '{entry.model_id}' is missing config.json.",
            )

        if not entry.hf_repo_id or not entry.artifact_path:
            raise ModelLoadException(
                InferenceStatus.NOT_CONFIGURED,
                "MODEL_NOT_CONFIGURED",
                f"Model '{entry.model_id}' does not have a configured Hugging Face checkpoint path or local path.",
            )

        return self._hf_download_snapshot(entry)

    def _hf_download_file(self, entry: ModelRegistryEntry) -> Path:
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError, EntryNotFoundError
        except ImportError as exc:
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "MISSING_HF_HUB",
                "huggingface_hub package is not installed.",
            ) from exc

        token = (self.settings.hf_token or "").strip() or None
        cache_dir = self.settings.cache_path
        cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            downloaded = hf_hub_download(
                repo_id=entry.hf_repo_id,
                filename=entry.artifact_path,
                revision=entry.revision,
                cache_dir=str(cache_dir),
                token=token,
            )
            return Path(downloaded)
        except (RepositoryNotFoundError, EntryNotFoundError) as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_ARTIFACT_UNAVAILABLE",
                self._format_hf_error(entry, exc),
            ) from exc
        except HfHubHTTPError as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_ACCESS_ERROR",
                self._format_hf_error(entry, exc),
                retryable=True,
            ) from exc
        except Exception as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_DOWNLOAD_FAILED",
                self._format_hf_error(entry, exc),
                retryable=True,
            ) from exc

    def _hf_download_snapshot(self, entry: ModelRegistryEntry) -> Path:
        try:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
        except ImportError as exc:
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "MISSING_HF_HUB",
                "huggingface_hub package is not installed.",
            ) from exc

        token = (self.settings.hf_token or "").strip() or None
        cache_dir = self.settings.cache_path
        cache_dir.mkdir(parents=True, exist_ok=True)

        subfolder = entry.artifact_path.strip("/")
        allow_patterns = [f"{subfolder}/*"] if subfolder and subfolder != "." else None

        try:
            snapshot_root = Path(
                snapshot_download(
                    repo_id=entry.hf_repo_id,
                    revision=entry.revision,
                    cache_dir=str(cache_dir),
                    token=token,
                    allow_patterns=allow_patterns,
                )
            )
            if subfolder and subfolder != ".":
                candidate = snapshot_root / subfolder
                if (candidate / "config.json").exists():
                    return candidate
            if (snapshot_root / "config.json").exists():
                return snapshot_root

            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_CHECKPOINT_INCOMPLETE",
                f"Downloaded snapshot for '{entry.model_id}' does not contain config.json under '{subfolder}'.",
            )
        except ModelLoadException:
            raise
        except RepositoryNotFoundError as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_REPO_UNAVAILABLE",
                self._format_hf_error(entry, exc),
            ) from exc
        except HfHubHTTPError as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_ACCESS_ERROR",
                self._format_hf_error(entry, exc),
                retryable=True,
            ) from exc
        except Exception as exc:
            raise ModelLoadException(
                InferenceStatus.UNAVAILABLE,
                "HF_DOWNLOAD_FAILED",
                self._format_hf_error(entry, exc),
                retryable=True,
            ) from exc

    def _format_hf_error(self, entry: ModelRegistryEntry, exc: Exception) -> str:
        raw = redact_secrets(str(exc), [self.settings.hf_token])
        token_state = "configured" if (self.settings.hf_token and self.settings.hf_token.strip()) else "not configured"
        if "401" in raw or "403" in raw or "RepositoryNotFound" in raw:
            return (
                f"Unable to access Hugging Face model '{entry.model_id}' from '{entry.hf_repo_id}' "
                f"(HF_TOKEN is {token_state}). Verify HF_TOKEN permissions and artifact path '{entry.artifact_path}'."
            )
        return (
            f"Failed to retrieve artifact for '{entry.model_id}' from '{entry.hf_repo_id}' "
            f"at '{entry.artifact_path}': {raw[:240]}"
        )

    def _load_classical_artifact(self, entry: ModelRegistryEntry) -> LoadedModelArtifact:
        start = time.perf_counter()
        artifact_path = self._download_or_resolve_classical_path(entry)

        try:
            import joblib
            pipeline = joblib.load(artifact_path)
        except Exception as exc:
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "CLASSICAL_LOAD_FAILED",
                f"Failed to deserialize classical joblib pipeline for '{entry.model_id}': {redact_secrets(str(exc))}",
            ) from exc

        if not hasattr(pipeline, "predict"):
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "INVALID_CLASSICAL_PIPELINE",
                f"Loaded artifact for '{entry.model_id}' does not expose predict().",
            )

        load_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return LoadedModelArtifact(
            model_id=entry.model_id,
            model_family="classical",
            revision=entry.revision,
            device="cpu",
            max_length=None,
            pipeline=pipeline,
            load_duration_ms=load_ms,
        )

    def _load_transformer_artifact(self, entry: ModelRegistryEntry) -> LoadedModelArtifact:
        start = time.perf_counter()
        ckpt_dir = self._download_or_resolve_transformer_dir(entry)

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "MISSING_TRANSFORMER_DEPS",
                "PyTorch or Hugging Face Transformers is not installed in this environment.",
            ) from exc

        device = self.resolve_device()
        try:
            # local_files_only=True guarantees we NEVER fall back to downloading base pretrained checkpoints
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(ckpt_dir),
                local_files_only=True,
                torch_dtype=torch.float32 if device == "cpu" else None,
            )
            num_labels = getattr(model.config, "num_labels", None)
            if num_labels != 3:
                raise ValueError(f"Expected 3 sentiment classes, found num_labels={num_labels}.")
            validated_id2label = validate_canonical_id2label(model.config)
            model.to(device)
            model.eval()
        except ModelLoadException:
            raise
        except Exception as exc:
            raise ModelLoadException(
                InferenceStatus.LOADING_FAILED,
                "TRANSFORMER_LOAD_FAILED",
                f"Failed to load fine-tuned transformer '{entry.model_id}': {redact_secrets(str(exc))}",
            ) from exc

        load_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return LoadedModelArtifact(
            model_id=entry.model_id,
            model_family="transformer",
            revision=entry.revision,
            device=device,
            max_length=entry.max_length or self.settings.model_max_length,
            model=model,
            tokenizer=tokenizer,
            id2label=validated_id2label,
            load_duration_ms=load_ms,
        )

    @contextmanager
    def acquire_model(self, model_id: str) -> Iterator[Tuple[LoadedModelArtifact, bool]]:
        """
        Lazily loads (if needed) and acquires an active reference to the requested model.
        Yields (LoadedModelArtifact, cache_hit).
        Guarantees the model will not be evicted while active_inferences > 0.
        """
        entry = self.registry.get_entry(model_id)
        if not entry.enabled:
            raise ModelLoadException(
                InferenceStatus.NOT_CONFIGURED,
                "MODEL_DISABLED",
                f"Model '{model_id}' is disabled in registry.",
            )

        model_lock = self._model_locks.setdefault(model_id, threading.RLock())
        evict_after_release = False

        with model_lock:
            cache_hit = False
            artifact: Optional[LoadedModelArtifact] = None

            with self._cache_lock:
                if model_id in self._classical_cache:
                    artifact = self._classical_cache[model_id]
                    cache_hit = True
                elif model_id in self._transformer_cache:
                    artifact = self._transformer_cache[model_id]
                    self._transformer_cache.move_to_end(model_id)
                    cache_hit = True

            if artifact is None:
                with self._cache_lock:
                    self._loading_models.add(model_id)
                try:
                    if entry.model_family == "classical":
                        artifact = self._load_classical_artifact(entry)
                        with self._cache_lock:
                            self._classical_cache[model_id] = artifact
                    else:
                        # Evict LRU inactive transformers before loading a new one
                        max_keep = max(0, self.settings.max_cached_transformers - 1)
                        self._evict_transformers_if_needed(model_id, max_keep=max_keep)
                        artifact = self._load_transformer_artifact(entry)
                        with self._cache_lock:
                            if self.settings.max_cached_transformers == 0:
                                evict_after_release = True
                            self._transformer_cache[model_id] = artifact
                            self._transformer_cache.move_to_end(model_id)

                    self.registry.update_availability(model_id, "available", None)
                except ModelLoadException as exc:
                    self.registry.update_availability(model_id, exc.status.value, exc.message)
                    raise
                finally:
                    with self._cache_lock:
                        self._loading_models.discard(model_id)

            with self._cache_lock:
                artifact.active_inferences += 1
                artifact.last_used_at = time.time()

        try:
            yield artifact, cache_hit
        finally:
            with self._cache_lock:
                artifact.active_inferences = max(0, artifact.active_inferences - 1)
                if evict_after_release and artifact.active_inferences == 0:
                    self._evict_single_transformer(model_id)
