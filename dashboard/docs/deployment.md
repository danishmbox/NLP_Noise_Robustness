# Deployment & Demonstration Fallback Guide

**Target Demonstration Date:** 15 December 2026

## Standard Multi-Platform Deployment (Option A)

All components deploy from the same GitHub repository (`danishmbox/NLP_Noise_Robustness`):

1. **Trained Weights:** Private Hugging Face Hub (`danishmbox/nlp-noise-robustness-models`)
2. **FastAPI Model Server (`dashboard/model-server/`):**
   - Hugging Face Docker Space (`dashboard/deployment/huggingface-space/Dockerfile`, port `7860`) OR Railway/Render Docker service with `>= 2–4 GB RAM` (repository root as Docker build context!).
   - Required secrets: `HF_TOKEN`, `MODEL_SERVER_API_KEY`.
   - Required env: `APP_ENV=production`, `MAX_CACHED_TRANSFORMERS=1`, `MAX_CONCURRENT_INFERENCES=1`.
3. **Express API Gateway (`dashboard/backend/`):**
   - Railway / Render / Node host (`dashboard/backend/Dockerfile`).
   - Required secrets: `MODEL_SERVER_API_KEY` (matching FastAPI).
   - Required env: `NODE_ENV=production`, `MODEL_SERVER_URL=<fastapi-https-url>`, `CORS_ALLOWED_ORIGINS=<vercel-frontend-url>`, `REQUEST_TIMEOUT_MS=180000`.
4. **Future React Frontend (`dashboard/frontend/`):**
   - Vercel, configured with `VITE_API_BASE_URL=<express-gateway-https-url>`.

> **Free-Tier Hosting Caution:** 512 MB RAM containers cannot run PyTorch + fine-tuned multilingual transformers (`muril`, `xlm_roberta`, `mbert`). Verify your hosting tier's RAM and request-timeout limits (>= 120s recommended for CPU cold loads) before deploying.

## Practical Demonstration Fallback (Option B — Local Cached Execution)

If permanent cloud ML hosting is unavailable or hits memory/timeout limits on demonstration day:

1. Pre-download and verify all 5 model artifacts into a local directory or `dashboard/model-server/model-cache` ahead of the demo (`LOCAL_MODELS_DIR` or `HF_CACHE_DIR`).
2. Run both services locally using `dashboard/scripts/start-dev.ps1` (or `docker compose up --build` inside `dashboard/`).
3. Verify `http://localhost:4000/api/v1/health` and warm up models locally before presenting.

## Temporary Authorized Compute Fallback (Option C)

1. Run `dashboard/model-server/` inside an authorized GPU/CPU environment (e.g., university lab server or authorized cloud VM) with `MODEL_SERVER_API_KEY` enabled.
2. Point Express `MODEL_SERVER_URL` to the authorized endpoint over HTTPS/authorized access, keeping `HF_TOKEN` and `MODEL_SERVER_API_KEY` strictly server-side.
3. Account for cold-start delays when switching between the 3 transformer models under `MAX_CACHED_TRANSFORMERS=1`.
