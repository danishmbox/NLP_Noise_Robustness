"""
Integration tests for FastAPI Model Inference Server endpoints.
Covers all 25 test categories using local test pipelines and mocked transformer outputs
(no multi-GB weights downloaded during automated tests).
"""

import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(MODEL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SERVER_DIR))

from app.config import Settings
from app.dependencies import create_container, set_container
from app.main import create_app
from app.schemas.common import InferenceStatus, ScoreType
from app.services.model_loader import LoadedModelArtifact, ModelLoadException


def _make_classical_joblib(path: Path) -> Path:
    texts = [
        "ye movie bahut acchi hai",
        "amazing acting mast film",
        "bilkul bakwaas movie hai",
        "worst film time waste",
        "movie kal release hogi",
        "theek thaak average film",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LinearSVC(random_state=42)),
    ])
    pipe.fit(texts, labels)
    joblib.dump(pipe, path)
    return path


@pytest.fixture()
def test_client(tmp_path: Path):
    baseline_path = _make_classical_joblib(tmp_path / "classical_baseline_pipeline.joblib")
    tuned_path = _make_classical_joblib(tmp_path / "classical_tuned_pipeline.joblib")

    settings = Settings(
        app_env="test",
        hf_cache_dir=str(tmp_path / "cache"),
        model_server_api_key="test-secret-key",
        model_path_classical_baseline=str(baseline_path),
        model_path_classical_tuned=str(tuned_path),
        max_input_characters=500,
        max_dataset_rows=20,
    )
    container = create_container(settings)
    set_container(container)

    app = create_app()
    with TestClient(app) as client:
        yield client, container

    set_container(None)


AUTH_HEADERS = {"X-API-Key": "test-secret-key"}


def test_health_and_auth_and_registry(test_client):
    client, _ = test_client

    # Health is public and does not load models
    h = client.get("/health")
    assert h.status_code == 200
    h_data = h.json()
    assert h_data["status"] == "ok"
    assert h_data["process_status"] == "alive"
    assert h_data["model_registry_count"] == 5
    assert h_data["lazy_loading"] is True

    # Auth enforced on /models
    unauth = client.get("/models")
    assert unauth.status_code == 401

    models_resp = client.get("/models", headers=AUTH_HEADERS)
    assert models_resp.status_code == 200
    m_data = models_resp.json()
    assert m_data["count"] == 5
    assert "local_artifact_path" not in str(m_data)

    status_resp = client.get("/models/status", headers=AUTH_HEADERS)
    assert status_resp.status_code == 200
    assert status_resp.json()["cache"]["cached_transformers"] == []


def test_input_validation_rejects_invalid_model_empty_and_long(test_client):
    client, _ = test_client

    r1 = client.post("/predict", headers=AUTH_HEADERS, json={"model_id": "unknown_model", "text": "hello"})
    assert r1.status_code == 422

    r2 = client.post("/predict", headers=AUTH_HEADERS, json={"model_id": "classical_baseline", "text": "   "})
    assert r2.status_code == 422

    r3 = client.post("/predict", headers=AUTH_HEADERS, json={"model_id": "classical_baseline", "text": "a" * 501})
    assert r3.status_code == 422


def test_classical_predict_and_decision_scores(test_client):
    client, _ = test_client
    r = client.post(
        "/predict",
        headers=AUTH_HEADERS,
        json={"model_id": "classical_baseline", "text": "Ye movie bahut acchi hai"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["prediction"]["label"] in {"negative", "neutral", "positive"}
    assert data["prediction"]["label_id"] in {0, 1, 2}
    assert data["prediction"]["score_type"] == "decision_function"
    assert set(data["prediction"]["scores"].keys()) == {"negative", "neutral", "positive"}


def test_transformer_probability_representation_and_partial_compare(test_client):
    client, container = test_client

    def fake_transformer_batch(artifact, texts):
        return [
            {
                "label": "positive",
                "label_id": 2,
                "scores": {"negative": 0.05, "neutral": 0.15, "positive": 0.80},
                "score_type": ScoreType.PROBABILITY,
                "score_note": "Softmax probability over model logits (uncalibrated).",
                "truncated": False,
                "token_count": 7,
            }
            for _ in texts
        ]

    def fake_acquire(model_id):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            if model_id == "muril":
                yield LoadedModelArtifact(
                    model_id="muril",
                    model_family="transformer",
                    revision="main",
                    device="cpu",
                    max_length=128,
                    model=object(),
                    tokenizer=object(),
                    load_duration_ms=15.0,
                ), False
            elif model_id in {"xlm_roberta", "mbert"}:
                raise ModelLoadException(
                    InferenceStatus.UNAVAILABLE,
                    "HF_ACCESS_ERROR",
                    "Private HF repo token not configured",
                )
            else:
                with orig_acquire(model_id) as res:
                    yield res

        return _ctx()

    orig_acquire = container.loader.acquire_model
    with patch.object(container.loader, "acquire_model", side_effect=fake_acquire), \
         patch.object(container.inference, "_run_transformer_batch", side_effect=fake_transformer_batch):
        resp = client.post(
            "/predict/compare",
            headers=AUTH_HEADERS,
            json={
                "text": "Ye movie bahut acchi hai",
                "model_ids": ["classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert"],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["requested_count"] == 5
        assert body["summary"]["successful_count"] == 3
        assert body["summary"]["failed_count"] == 2
        muril_res = [r for r in body["results"] if r["model_id"] == "muril"][0]
        assert muril_res["prediction"]["score_type"] == "probability"
        assert sum(muril_res["prediction"]["scores"].values()) == pytest.approx(1.0, abs=1e-4)

        # Single /predict for unavailable model returns 503 with structured response
        single_fail = client.post(
            "/predict",
            headers=AUTH_HEADERS,
            json={"model_id": "xlm_roberta", "text": "Ye movie bahut acchi hai"},
        )
        assert single_fail.status_code == 503
        assert single_fail.json()["status"] == "unavailable"


def test_noise_generate_and_with_noise_shared_pair(test_client):
    client, _ = test_client

    # Standalone noise generation via src/noise/engine.py
    gen1 = client.post(
        "/noise/generate",
        headers=AUTH_HEADERS,
        json={"text": "Ye movie bahut acchi hai aur acting mast thi", "noise_type": "typo", "severity": 0.15, "seed": 42},
    )
    gen2 = client.post(
        "/noise/generate",
        headers=AUTH_HEADERS,
        json={"text": "Ye movie bahut acchi hai aur acting mast thi", "noise_type": "typo", "severity": 0.15, "seed": 42},
    )
    assert gen1.status_code == 200
    assert gen1.json()["noisy_text"] == gen2.json()["noisy_text"]
    assert gen1.json()["requested_severity"] == 0.15

    # Invalid severity rejected
    bad_sev = client.post(
        "/noise/generate",
        headers=AUTH_HEADERS,
        json={"text": "Ye movie bahut acchi hai", "noise_type": "typo", "severity": 0.35, "seed": 42},
    )
    assert bad_sev.status_code == 422

    # Clean vs manual noisy comparison
    manual = client.post(
        "/predict/with-noise",
        headers=AUTH_HEADERS,
        json={
            "text": "Ye movie bahut acchi hai",
            "noise_mode": "manual",
            "noisy_text": "Ye movi bohot achi h",
            "model_ids": ["classical_baseline", "classical_tuned"],
            "expected_sentiment": "positive",
            "seed": 42,
        },
    )
    assert manual.status_code == 200
    m_body = manual.json()
    assert m_body["noise_info"]["noisy_text"] == "Ye movi bohot achi h"
    assert m_body["summary"]["comparable_models"] == 2

    # Automatic transliteration noise generated ONCE and shared across models
    auto = client.post(
        "/predict/with-noise",
        headers=AUTH_HEADERS,
        json={
            "text": "Ye movie bahut acchi hai lekin samajh nahi aayi",
            "noise_mode": "transliteration",
            "severity": 0.20,
            "model_ids": ["classical_baseline", "classical_tuned"],
            "seed": 42,
        },
    )
    assert auto.status_code == 200
    a_body = auto.json()
    assert a_body["noise_info"]["noise_mode"] == "transliteration"
    assert a_body["summary"]["comparable_models"] == 2
    assert "stability" in " ".join(a_body["summary"]["caveats"]).lower()


def test_research_endpoints(test_client):
    client, _ = test_client

    for path in [
        "/research/overview",
        "/research/clean-results",
        "/research/robustness",
        "/research/per-class-metrics",
        "/research/confusion-matrices",
        "/research/hyperparameters",
        "/research/tuning",
        "/research/limitations",
    ]:
        resp = client.get(path, headers=AUTH_HEADERS)
        assert resp.status_code == 200, f"Failed {path}: {resp.text}"

    img_resp = client.get("/research/confusion-matrices/muril/image", headers=AUTH_HEADERS)
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"


def test_dataset_evaluation_csv_and_validation(test_client):
    client, _ = test_client

    # Invalid CSV schema rejected
    bad_csv = b"wrong_col,sentiment\nhello,positive\n"
    r_bad = client.post(
        "/evaluate/dataset",
        headers=AUTH_HEADERS,
        files={"file": ("bad.csv", bad_csv, "text/csv")},
        data={"model_ids": "classical_baseline", "noise_mode": "clean"},
    )
    assert r_bad.status_code == 422

    # Valid CSV evaluation with automatic typo noise
    good_csv = (
        b"text,sentiment\n"
        b"Ye movie bahut acchi hai,positive\n"
        b"Bilkul bakwaas film time waste,negative\n"
        b"Movie kal release hogi,neutral\n"
    )
    r_ok = client.post(
        "/evaluate/dataset",
        headers=AUTH_HEADERS,
        files={"file": ("sample.csv", good_csv, "text/csv")},
        data={"model_ids": "classical_baseline", "noise_mode": "typo", "severity": "0.10", "seed": "42"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["persisted"] is False
    assert body["total_rows"] == 3
    res = body["results"][0]
    assert res["status"] == "success"
    assert res["evaluated_sample_count"] == 3
    assert len(res["clean_metrics"]["confusion_matrix"]) == 3
    assert res["noisy_metrics"] is not None
    assert "macro_f1_retention_pct" in res["degradation"]
