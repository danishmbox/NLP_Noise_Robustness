# System Architecture

## Overview

The **NLP_Noise_Robustness** dashboard backend separates web/API gateway responsibilities from heavy ML inference and research artifact processing:

```text
React Frontend (future phase, Vercel)
        │  HTTPS / JSON (public API only)
        ▼
Node.js + Express API Gateway (dashboard/backend/, Port 4000)
        │  Internal HTTP + X-API-Key + X-Request-ID
        ▼
Python + FastAPI Model Inference Server (dashboard/model-server/, Port 8000)
        │  Read-only HF_TOKEN (server-side only) / Local Cache
        ▼
Private Hugging Face Hub (danishmbox/nlp-noise-robustness-models)
  + Existing Research Modules (src/, configs/, results/)
```

## Service Boundaries

1. **Node.js Express Gateway (`dashboard/backend/`)**
   - Public-facing versioned REST endpoints (`/api/v1/*`) and Swagger UI (`/api-docs`).
   - Validates all request bodies/queries with Zod before hitting FastAPI.
   - Enforces Helmet headers, explicit CORS origin allowlisting, payload limits, and per-route rate limiting.
   - Holds zero PyTorch/ML dependencies and never exposes `MODEL_SERVER_API_KEY` or `HF_TOKEN`.
   - Uses a `180000ms` default upstream timeout to accommodate lazy model loading and sequential 5-model CPU comparisons.

2. **Python FastAPI Model Server (`dashboard/model-server/`)**
   - Manages the 5-model registry (`classical_baseline`, `classical_tuned`, `muril`, `xlm_roberta`, `mbert`).
   - Lazily downloads and loads trained checkpoints on demand with bounded LRU caching (`MAX_CACHED_TRANSFORMERS=1` by default).
   - Reuses `src/noise/engine.py`, `src/data/loader.py`, and `src/evaluation/metrics.py` directly.
   - Reads verified experimental JSON/CSV artifacts from `results/` and `configs/` with path-traversal protection and honest missing-artifact reporting.

## Concurrency & Worker Policy

- `uvicorn` runs with `--workers 1` by default because multiple OS processes cannot share PyTorch model weights in RAM on standard CPU instances.
- Concurrent requests for the same uncached model synchronize on a per-model `threading.RLock`, preventing duplicate downloads/loads.
- Active-inference reference counting (`active_inferences > 0`) guarantees a transformer is never evicted mid-inference.
