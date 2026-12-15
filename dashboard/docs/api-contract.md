# API Contract & Request/Response Reference

All public dashboard traffic flows through the **Express API Gateway** (`http://localhost:4000/api/v1/*`), which proxies to the **FastAPI Model Server** (`http://localhost:8000/*`).

> **Note:** All sample payloads shown below are **illustrative schema examples**, not live inference outputs from trained models.

## Authentication & Headers

- `X-Request-ID` (optional on request, always echoed on response).
- `X-API-Key` (optional on Express gateway unless `PUBLIC_API_KEY` is configured; Express automatically injects `MODEL_SERVER_API_KEY` when calling FastAPI).

## Express Gateway → FastAPI Endpoint Mapping

| Express Public Endpoint | Method | FastAPI Upstream Endpoint | Purpose |
|---|---|---|---|
| `/api/v1/health` | `GET` | `/health` | Gateway & model server health + readiness |
| `/api/v1/models` | `GET` | `/models` | Five-model registry metadata |
| `/api/v1/models/status` | `GET` | `/models/status` | Cache and availability status |
| `/api/v1/sentiment/predict` | `POST` | `/predict` | Single-model inference |
| `/api/v1/sentiment/compare` | `POST` | `/predict/compare` | Multi-model inference comparison |
| `/api/v1/sentiment/with-noise` | `POST` | `/predict/with-noise` | Clean vs noisy text comparison |
| `/api/v1/noise/generate` | `POST` | `/noise/generate` | Standalone noise generation |
| `/api/v1/research/overview` | `GET` | `/research/overview` | Project & dataset overview |
| `/api/v1/research/clean-results` | `GET` | `/research/clean-results` | Clean dev-set metrics |
| `/api/v1/research/robustness` | `GET` | `/research/robustness` | Noise degradation & retention curves |
| `/api/v1/research/per-class-metrics` | `GET` | `/research/per-class-metrics` | Per-class P/R/F1/support |
| `/api/v1/research/confusion-matrices` | `GET` | `/research/confusion-matrices` | Structured 3x3 confusion matrices |
| `/api/v1/research/confusion-matrices/:modelId/image` | `GET` | `/research/confusion-matrices/{model_id}/image` | Verified PNG confusion matrix |
| `/api/v1/research/hyperparameters` | `GET` | `/research/hyperparameters` | Model configs, truncation, epoch history |
| `/api/v1/research/tuning` | `GET` | `/research/tuning` | Tuning tables & missing-artifact provenance |
| `/api/v1/research/limitations` | `GET` | `/research/limitations` | Explicit methodological limitations |
| `/api/v1/evaluation/dataset` | `POST` | `/evaluate/dataset` | Labelled CSV/JSON dataset evaluation |
| `/api-docs` | `GET` | (`/docs` on FastAPI) | Interactive Swagger UI |

## Example Requests (PowerShell & curl)

### Health Check

```bash
curl -s http://localhost:4000/api/v1/health
```

### Single Model Prediction (Illustrative Example)

```bash
curl -X POST http://localhost:4000/api/v1/sentiment/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id":"muril","text":"Ye movie bahut acchi hai"}'
```

### Clean vs Manual Noisy Comparison (PowerShell)

```powershell
Invoke-RestMethod -Uri "http://localhost:4000/api/v1/sentiment/with-noise" -Method Post -ContentType "application/json" -Body (@{
  text = "Ye movie bahut acchi hai"
  noise_mode = "manual"
  noisy_text = "Ye movi bohot achi h"
  model_ids = @("classical_baseline", "classical_tuned", "muril", "xlm_roberta", "mbert")
  expected_sentiment = "positive"
  seed = 42
} | ConvertTo-Json)
```

### Labelled CSV Dataset Evaluation

```bash
curl -X POST http://localhost:4000/api/v1/evaluation/dataset \
  -F "file=@sample.csv" \
  -F "model_ids=classical_baseline,muril" \
  -F "noise_mode=typo" \
  -F "severity=0.10" \
  -F "seed=42"
```
