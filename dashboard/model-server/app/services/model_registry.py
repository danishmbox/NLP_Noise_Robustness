"""
Model Registry Service.
Loads model definitions from model_registry.json, applies validated environment
overrides, and exposes public-safe registry metadata without triggering model downloads.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.schemas.common import ALLOWED_MODEL_IDS, CANONICAL_ID2LABEL


@dataclass
class ModelRegistryEntry:
    model_id: str
    model_name: str
    architecture: str
    model_family: str
    artifact_type: str
    hf_repo_id: str
    artifact_path: str
    revision: str
    max_length: Optional[int]
    score_type: str
    expected_label_mapping: Dict[int, str]
    enabled: bool = True
    local_artifact_path: Optional[str] = None
    notes: str = ""
    last_known_availability: str = "not_loaded"
    last_error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def resolved_local_path(self, settings: Settings) -> Optional[Path]:
        """Returns configured local path if explicitly provided or under LOCAL_MODELS_DIR."""
        if self.local_artifact_path:
            p = Path(self.local_artifact_path)
            if p.exists():
                return p.resolve()
        if settings.local_models_dir:
            base = Path(settings.local_models_dir)
            candidate = base / self.artifact_path
            if candidate.exists():
                return candidate.resolve()
            # Also check direct model_id folder/file fallback inside LOCAL_MODELS_DIR
            alt_dir = base / self.model_id
            if alt_dir.exists():
                return alt_dir.resolve()
        return None

    def is_configured(self, settings: Settings) -> bool:
        has_local = self.resolved_local_path(settings) is not None
        has_hf = bool(self.hf_repo_id and self.artifact_path)
        return self.enabled and (has_local or has_hf)

    def to_public_dict(
        self,
        settings: Settings,
        is_cached: bool = False,
        is_loading: bool = False,
        active_inferences: int = 0,
    ) -> Dict[str, Any]:
        """Serializes registry entry safely without exposing secrets or local filesystem paths."""
        local_available = self.resolved_local_path(settings) is not None
        hf_token_configured = bool(settings.hf_token and settings.hf_token.strip())
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "architecture": self.architecture,
            "model_family": self.model_family,
            "artifact_type": self.artifact_type,
            "hf_repo_id": self.hf_repo_id,
            "artifact_subpath": self.artifact_path,
            "revision": self.revision,
            "max_length": self.max_length,
            "score_type": self.score_type,
            "expected_label_mapping": {str(k): v for k, v in self.expected_label_mapping.items()},
            "enabled": self.enabled,
            "configured": self.is_configured(settings),
            "configuration_status": "configured" if self.is_configured(settings) else "not_configured",
            "local_artifact_detected": local_available,
            "hf_token_configured": hf_token_configured,
            "cache_status": "loaded" if is_cached else ("loading" if is_loading else "not_loaded"),
            "active_inferences": active_inferences,
            "last_known_availability": self.last_known_availability,
            "last_error": self.last_error,
            "notes": self.notes,
        }


class ModelRegistryService:
    """Manages the five allowlisted research model definitions."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._entries: Dict[str, ModelRegistryEntry] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        registry_path = self.settings.registry_file
        if not registry_path.exists():
            raise FileNotFoundError(f"Model registry configuration not found: {registry_path}")

        with open(registry_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        path_overrides = self.settings.get_model_path_overrides()
        default_repo = self.settings.hf_repo_id or raw.get("default_hf_repo_id", "")
        default_rev = self.settings.hf_revision or raw.get("default_hf_revision", "main")

        entries: Dict[str, ModelRegistryEntry] = {}
        for item in raw.get("models", []):
            model_id = item["model_id"]
            if model_id not in ALLOWED_MODEL_IDS:
                continue

            env_override = path_overrides.get(model_id)
            artifact_path = env_override.strip() if (env_override and env_override.strip()) else item["artifact_path"]

            local_path = item.get("local_artifact_path")
            # If env override points directly to an existing local path, treat it as local_artifact_path
            if env_override and env_override.strip():
                candidate = Path(env_override.strip())
                if candidate.is_absolute() and candidate.exists():
                    local_path = str(candidate)

            raw_map = item.get("expected_label_mapping", {})
            expected_map = {int(k): str(v).strip().lower() for k, v in raw_map.items()} if raw_map else dict(CANONICAL_ID2LABEL)

            max_len = item.get("max_length")
            if item.get("model_family") == "transformer":
                max_len = self.settings.model_max_length or max_len or 128

            entries[model_id] = ModelRegistryEntry(
                model_id=model_id,
                model_name=item["model_name"],
                architecture=item["architecture"],
                model_family=item["model_family"],
                artifact_type=item["artifact_type"],
                hf_repo_id=default_repo or item.get("hf_repo_id", ""),
                artifact_path=artifact_path,
                revision=item.get("revision") or default_rev,
                max_length=max_len,
                score_type=item["score_type"],
                expected_label_mapping=expected_map,
                enabled=bool(item.get("enabled", True)),
                local_artifact_path=local_path,
                notes=item.get("notes", ""),
            )

        self._entries = entries

    def list_entries(self) -> List[ModelRegistryEntry]:
        return [self._entries[mid] for mid in ALLOWED_MODEL_IDS if mid in self._entries]

    def get_entry(self, model_id: str) -> ModelRegistryEntry:
        if model_id not in self._entries:
            raise KeyError(f"Unknown model_id '{model_id}'.")
        return self._entries[model_id]

    def count(self) -> int:
        return len(self._entries)

    def update_availability(self, model_id: str, availability: str, error: Optional[str] = None) -> None:
        if model_id in self._entries:
            self._entries[model_id].last_known_availability = availability
            self._entries[model_id].last_error = error
