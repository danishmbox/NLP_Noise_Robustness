"""
Configuration module for the FastAPI Model Inference Server.
Validates environment variables, enforces production security defaults,
and resolves shared repository paths cleanly.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


MODEL_SERVER_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = MODEL_SERVER_DIR.parent
REPO_ROOT = DASHBOARD_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(MODEL_SERVER_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Service metadata & runtime
    app_name: str = "NLP_Noise_Robustness Model Inference Server"
    app_version: str = "1.0.0"
    app_env: str = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # Private Hugging Face Hub settings
    hf_repo_id: str = Field(default="danishmbox/nlp-noise-robustness-models")
    hf_token: Optional[str] = Field(default=None)
    hf_revision: str = Field(default="main")
    hf_cache_dir: str = Field(default=str(MODEL_SERVER_DIR / "model-cache"))

    # Optional local artifact overrides (for offline demos or verified local files)
    local_models_dir: Optional[str] = Field(default=None)
    model_path_classical_baseline: Optional[str] = Field(default=None)
    model_path_classical_tuned: Optional[str] = Field(default=None)
    model_path_muril: Optional[str] = Field(default=None)
    model_path_xlm_roberta: Optional[str] = Field(default=None)
    model_path_mbert: Optional[str] = Field(default=None)

    # Internal Server-to-Server Auth
    model_server_api_key: Optional[str] = Field(default=None)

    # Inference & memory management
    model_device: str = Field(default="auto")
    max_cached_transformers: int = Field(default=1, ge=0, le=5)
    max_concurrent_inferences: int = Field(default=1, ge=1, le=8)
    model_max_length: int = Field(default=128, ge=16, le=512)
    inference_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)

    # Research & input limits
    default_random_seed: int = Field(default=42)
    max_input_characters: int = Field(default=2000, ge=10, le=20000)
    max_dataset_rows: int = Field(default=100, ge=1, le=1000)
    max_dataset_file_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=20 * 1024 * 1024)
    max_batch_size: int = Field(default=8, ge=1, le=64)

    # CORS
    cors_allowed_origins: str = Field(default="http://localhost:4000")

    @field_validator("app_env")
    @classmethod
    def validate_app_env(cls, v: str) -> str:
        val = v.strip().lower()
        if val not in {"development", "test", "production"}:
            raise ValueError("APP_ENV must be one of: development, test, production")
        return val

    @field_validator("model_device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        val = v.strip().lower()
        if val not in {"auto", "cpu", "cuda"}:
            raise ValueError("MODEL_DEVICE must be one of: auto, cpu, cuda")
        return val

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def cache_path(self) -> Path:
        p = Path(self.hf_cache_dir)
        if not p.is_absolute():
            p = (MODEL_SERVER_DIR / p).resolve()
        return p

    @property
    def registry_file(self) -> Path:
        return MODEL_SERVER_DIR / "model_registry.json"

    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    @property
    def results_dir(self) -> Path:
        return REPO_ROOT / "results"

    @property
    def configs_dir(self) -> Path:
        return REPO_ROOT / "configs"

    @property
    def reports_dir(self) -> Path:
        return REPO_ROOT / "reports"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def validate_production_security(self) -> None:
        """Fail safely in production if mandatory auth key is missing."""
        if self.is_production and not (self.model_server_api_key and self.model_server_api_key.strip()):
            raise ValueError(
                "MODEL_SERVER_API_KEY is required when APP_ENV=production. "
                "Refusing to start unauthenticated production model server."
            )

    def get_model_path_overrides(self) -> Dict[str, Optional[str]]:
        return {
            "classical_baseline": self.model_path_classical_baseline,
            "classical_tuned": self.model_path_classical_tuned,
            "muril": self.model_path_muril,
            "xlm_roberta": self.model_path_xlm_roberta,
            "mbert": self.model_path_mbert,
        }

    def safe_summary(self) -> Dict[str, object]:
        """Non-sensitive configuration summary safe for logs/diagnostics."""
        return {
            "app_env": self.app_env,
            "hf_repo_id": self.hf_repo_id,
            "hf_revision": self.hf_revision,
            "hf_token_configured": bool(self.hf_token and self.hf_token.strip()),
            "api_key_configured": bool(self.model_server_api_key and self.model_server_api_key.strip()),
            "model_device": self.model_device,
            "max_cached_transformers": self.max_cached_transformers,
            "max_concurrent_inferences": self.max_concurrent_inferences,
            "model_max_length": self.model_max_length,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_production_security()
    return settings
