"""
Unit tests for model registry, lazy loading, cache eviction, concurrent load protection,
research artifact parsing, missing values, and degradation calculations.
"""

import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(MODEL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SERVER_DIR))

from app.config import Settings
from app.schemas.common import CANONICAL_ID2LABEL, InferenceStatus
from app.services.model_loader import LazyModelManager, LoadedModelArtifact, ModelLoadException, validate_canonical_id2label
from app.services.model_registry import ModelRegistryService
from app.services.research_service import ResearchArtifactService, compute_degradation_metrics


def _build_tiny_classical_pipeline(tmp_path: Path, filename: str = "tiny.joblib") -> Path:
    texts = [
        "bahut acchi movie hai mast",
        "amazing film loved it",
        "bakwaas ghatiya time waste",
        "worst movie hate it",
        "theek thaak normal movie",
        "average film kal release",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LinearSVC(random_state=42)),
    ])
    pipe.fit(texts, labels)
    out = tmp_path / filename
    joblib.dump(pipe, out)
    return out


def test_settings_production_requires_api_key():
    s = Settings(app_env="production", model_server_api_key="")
    with pytest.raises(ValueError, match="MODEL_SERVER_API_KEY"):
        s.validate_production_security()


def test_canonical_label_mapping_validation():
    assert validate_canonical_id2label({"0": "negative", "1": "neutral", "2": "positive"}) == CANONICAL_ID2LABEL
    with pytest.raises(ValueError):
        validate_canonical_id2label({"0": "positive", "1": "neutral", "2": "negative"})
    with pytest.raises(ValueError):
        validate_canonical_id2label({"0": "negative", "1": "neutral"})


def test_lazy_loading_and_cache_eviction(tmp_path: Path):
    settings = Settings(app_env="test", max_cached_transformers=1, hf_cache_dir=str(tmp_path / "cache"))
    registry = ModelRegistryService(settings)
    manager = LazyModelManager(settings, registry)

    assert not manager.is_cached("muril")
    assert not manager.is_cached("xlm_roberta")

    load_calls = []

    def fake_load_transformer(entry):
        load_calls.append(entry.model_id)
        return LoadedModelArtifact(
            model_id=entry.model_id,
            model_family="transformer",
            revision="main",
            device="cpu",
            max_length=128,
            model=object(),
            tokenizer=object(),
            load_duration_ms=12.5,
        )

    with patch.object(manager, "_load_transformer_artifact", side_effect=fake_load_transformer):
        with manager.acquire_model("muril") as (art1, hit1):
            assert hit1 is False
            assert art1.model_id == "muril"
            assert manager.active_inferences_for("muril") == 1
        assert manager.active_inferences_for("muril") == 0
        assert manager.is_cached("muril")

        # Second access hits cache without reloading
        with manager.acquire_model("muril") as (_, hit2):
            assert hit2 is True
        assert load_calls == ["muril"]

        # Loading xlm_roberta must evict muril when max_cached_transformers=1
        with manager.acquire_model("xlm_roberta") as (art2, hit3):
            assert hit3 is False
            assert art2.model_id == "xlm_roberta"

        assert not manager.is_cached("muril")
        assert manager.is_cached("xlm_roberta")


def test_eviction_skips_active_inference_model(tmp_path: Path):
    settings = Settings(app_env="test", max_cached_transformers=1, hf_cache_dir=str(tmp_path / "cache"))
    registry = ModelRegistryService(settings)
    manager = LazyModelManager(settings, registry)

    def fake_load_transformer(entry):
        return LoadedModelArtifact(
            model_id=entry.model_id,
            model_family="transformer",
            revision="main",
            device="cpu",
            max_length=128,
            model=object(),
            tokenizer=object(),
        )

    with patch.object(manager, "_load_transformer_artifact", side_effect=fake_load_transformer):
        with manager.acquire_model("muril"):
            # While muril is actively inferring, loading xlm_roberta must NOT evict muril
            with manager.acquire_model("xlm_roberta"):
                assert manager.is_cached("muril")
                assert manager.is_cached("xlm_roberta")


def test_concurrent_loading_protection(tmp_path: Path):
    pipe_path = _build_tiny_classical_pipeline(tmp_path)
    settings = Settings(
        app_env="test",
        hf_cache_dir=str(tmp_path / "cache"),
        model_path_classical_baseline=str(pipe_path),
    )
    registry = ModelRegistryService(settings)
    manager = LazyModelManager(settings, registry)

    load_count = 0
    count_lock = threading.Lock()
    orig_loader = manager._load_classical_artifact

    def counting_loader(entry):
        nonlocal load_count
        time.sleep(0.05)
        with count_lock:
            load_count += 1
        return orig_loader(entry)

    hits = []
    with patch.object(manager, "_load_classical_artifact", side_effect=counting_loader):
        def worker():
            with manager.acquire_model("classical_baseline") as (_, cache_hit):
                hits.append(cache_hit)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

    assert load_count == 1
    assert sorted(hits) == [False, True]


def test_missing_model_config_and_hf_failure_handling(tmp_path: Path):
    settings = Settings(app_env="test", hf_cache_dir=str(tmp_path / "cache"))
    registry = ModelRegistryService(settings)
    entry = registry.get_entry("classical_tuned")
    entry.hf_repo_id = ""
    entry.artifact_path = ""

    manager = LazyModelManager(settings, registry)
    with pytest.raises(ModelLoadException) as exc_info:
        with manager.acquire_model("classical_tuned"):
            pass
    assert exc_info.value.status == InferenceStatus.NOT_CONFIGURED

    # Private HF repo failure must return UNAVAILABLE, never fallback to base checkpoint
    with patch.object(
        manager,
        "_hf_download_snapshot",
        side_effect=ModelLoadException(
            InferenceStatus.UNAVAILABLE, "HF_ACCESS_ERROR", "401 Unauthorized"
        ),
    ):
        with pytest.raises(ModelLoadException) as hf_exc:
            with manager.acquire_model("muril"):
                pass
        assert hf_exc.value.status == InferenceStatus.UNAVAILABLE


def test_degradation_calculations_preserve_over_100_retention():
    # Normal degradation
    d1 = compute_degradation_metrics(0.6000, 0.5400)
    assert d1["absolute_degradation"] == 0.06
    assert d1["relative_degradation_pct"] == 10.0
    assert d1["retention_pct"] == 90.0

    # Retention > 100% and negative degradation (e.g. XLM-R transliteration 15%)
    d2 = compute_degradation_metrics(0.6323, 0.6346)
    assert d2["absolute_degradation"] == -0.0023
    assert d2["retention_pct"] == 100.36
    assert d2["relative_degradation_pct"] < 0

    # Missing or zero denominator
    d3 = compute_degradation_metrics(0.0, 0.5)
    assert d3["relative_degradation_pct"] is None
    assert d3["retention_pct"] is None
    assert compute_degradation_metrics(None, 0.5)["absolute_degradation"] is None


def test_research_artifact_reader_handles_present_and_missing():
    settings = Settings(app_env="test")
    svc = ResearchArtifactService(settings)

    clean = svc.get_clean_results()
    assert clean["evaluation_split"] == "dev"
    assert clean["is_final_test_evaluation"] is False
    by_id = {m["model_id"]: m for m in clean["data"]}
    assert by_id["muril"]["macro_f1"] == 0.6381
    assert by_id["muril"]["data_status"] == "verified_artifact"
    # Classical tuned is not in results/validation/ -> must be null, never 0
    assert by_id["classical_tuned"]["macro_f1"] is None
    assert by_id["classical_tuned"]["data_status"] == "unavailable_in_repo"

    rob = svc.get_robustness_results()
    assert rob["data"]["model_availability"]["classical_baseline"] == "verified_artifact"
    assert rob["data"]["model_availability"]["classical_tuned"] == "unavailable_in_repo"
    assert rob["data"]["model_availability"]["mbert"] == "unavailable_in_repo"

    tuning = svc.get_tuning_results()
    assert tuning["data_status"] == "unavailable_in_repo"
    assert tuning["historical_reference"]["verified_in_repo"] is False
