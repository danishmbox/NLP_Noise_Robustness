# Deployment & Demonstration Fallback Guide

**Target Demonstration Date:** 15 December 2026

## Standard Multi-Platform Deployment (Option A — Free/Low-Cost Verified Specs)

All components deploy from the same GitHub repository (`danishmbox/NLP_Noise_Robustness`, branch `feature/research-dashboard`):

1. **Trained Weights:** Private Hugging Face Hub (`danishmbox/nlp-noise-robustness-models`, ~2.62 GB across all 5 models).
2. **FastAPI Model Server (`dashboard/model-server/`):**
   - **Recommended Free Tier:** **Hugging Face Docker Space (`cpu-basic`)** — 2 vCPU, **16 GB RAM**, **50 GB ephemeral disk**, `$0/hr` (sleeps after 48 hours of inactivity; cold wake ~30–60s). Use `dashboard/scripts/prepare-hf-space.ps1` to bundle `src/`, `configs/`, `results/`, `reports/`, `dashboard/model-server/`, and `dashboard/deployment/huggingface-space/Dockerfile`.
   - **Alternative Paid Tier:** **Railway Hobby** (`$5/mo` usage credit, up to 48 GB RAM, always-on) or **Render Standard+** (`>= 2–4 GB RAM`). Render's 512 MB free tier is **not** sufficient for PyTorch + transformers.
   - Required secrets: `HF_TOKEN` (read-only), `MODEL_SERVER_API_KEY` (random 32+ char key).
   - Required env: `APP_ENV=production`, `MODEL_DEVICE=cpu`, `MAX_CACHED_TRANSFORMERS=1`, `MAX_CONCURRENT_INFERENCES=1`.
3. **Express API Gateway (`dashboard/backend/`):**
   - **Render Free Web Service** (512 MB RAM, 0.1 vCPU, sleeps after 15 min inactivity with ~1 min wake) OR **Railway Hobby** (`$5/mo` credit, always-on).
   - Required secrets: `MODEL_SERVER_API_KEY` (matching FastAPI).
   - Required env: `NODE_ENV=production`, `MODEL_SERVER_URL=<fastapi-https-url>`, `CORS_ALLOWED_ORIGINS=<vercel-frontend-url>`, `REQUEST_TIMEOUT_MS=180000`.
4. **React Frontend (`dashboard/frontend/`):**
   - **Vercel** (Root Directory: `dashboard/frontend`, Build: `npm run build`, Output: `dist`, SPA routing via `vercel.json`).
   - Required env: `VITE_API_BASE_URL=<express-gateway-https-url>/api/v1` (never put `HF_TOKEN` or `MODEL_SERVER_API_KEY` in `VITE_*`).

## Pre-Demonstration Startup Checklist (15 December 2026)

1. Wake/verify FastAPI Space health (`GET <fastapi-url>/health`) — allow 30–60s if sleeping after 48h inactivity.
2. Verify Express gateway health (`GET <express-url>/api/v1/health`) — confirms `status: "ok"` and `inference_readiness: "ready"`.
3. Open `<vercel-url>/models` and verify all 5 models report `configured`.
4. Warm `classical_baseline` and `muril` once before presenting so first-download delay does not occur live on stage.
5. Keep local fallback (Option B below) pre-cached in `dashboard/model-server/model-cache/` (2.62 GB already cached) ready in case venue Wi-Fi or cloud sleeping causes delays.

## Practical Demonstration Fallback (Option B — Local Cached Execution)

If permanent cloud ML hosting is unavailable or hits memory/timeout limits on demonstration day:

1. Pre-download and verify all 5 model artifacts into a local directory or `dashboard/model-server/model-cache` ahead of the demo (`LOCAL_MODELS_DIR` or `HF_CACHE_DIR`).
2. Run both services locally using `dashboard/scripts/start-dev.ps1` (or `docker compose up --build` inside `dashboard/`).
3. Verify `http://localhost:4000/api/v1/health` and warm up models locally before presenting.

## Temporary Authorized Compute Fallback (Option C)

1. Run `dashboard/model-server/` inside an authorized GPU/CPU environment (e.g., university lab server or authorized cloud VM) with `MODEL_SERVER_API_KEY` enabled.
2. Point Express `MODEL_SERVER_URL` to the authorized endpoint over HTTPS/authorized access, keeping `HF_TOKEN` and `MODEL_SERVER_API_KEY` strictly server-side.
3. Account for cold-start delays when switching between the 3 transformer models under `MAX_CACHED_TRANSFORMERS=1`.
