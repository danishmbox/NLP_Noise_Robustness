# Hugging Face Docker Space Deployment Template

> **Important Distinction:**
> - **Private Model Repository (`danishmbox/nlp-noise-robustness-models`)** stores your trained model artifacts (weights and `.joblib` pipelines). A model repository URL is **not** an inference API server.
> - **Hugging Face Docker Space** is a separate deployment runtime target that hosts the FastAPI server (`dashboard/model-server/`), downloads weights securely using `HF_TOKEN` from Space Secrets, and exposes an HTTPS API base URL for your Express backend.
> - Pushing deployment files to a Space target does **not** replace `https://github.com/danishmbox/NLP_Noise_Robustness` as the canonical project repository.

## Space Configuration

1. Create a **Docker** Space (e.g., `danishmbox/nlp-noise-robustness-inference`, visibility Private or Public depending on access needs; keep the *model weights* repository private).
2. Add the following YAML header to the Space's `README.md`:

```yaml
---
title: NLP Noise Robustness Model Server
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

3. Configure **Space Secrets** (never commit these):
   - `HF_TOKEN`: Read-only Hugging Face token with access to `danishmbox/nlp-noise-robustness-models`.
   - `MODEL_SERVER_API_KEY`: Strong random secret shared with your Express backend.
4. Configure **Space Variables**:
   - `APP_ENV=production`
   - `HF_REPO_ID=danishmbox/nlp-noise-robustness-models`
   - `HF_REVISION=main`
   - `MODEL_DEVICE=cpu`
   - `MAX_CACHED_TRANSFORMERS=1`
   - `MAX_CONCURRENT_INFERENCES=1`
   - `CORS_ALLOWED_ORIGINS=https://<your-express-backend-domain>`
5. Prepare the Space build context from repository root containing `src/`, `configs/`, `results/validation/`, `results/robustness/`, `reports/`, `dashboard/model-server/`, and `dashboard/deployment/huggingface-space/Dockerfile` as the root `Dockerfile`.
6. After the Space builds and passes `/health`, set `MODEL_SERVER_URL` in your Express backend to the Space's HTTPS API URL (e.g., `https://<owner>-<space>.hf.space`).

## Memory & Cold-Start Expectations

- Standard CPU Space tiers typically have ~16 GB RAM (verify current HF Space hardware specs at deploy time).
- With `MAX_CACHED_TRANSFORMERS=1` and `--workers 1`, only one transformer (~500 MB–1.2 GB weights in FP32) is kept in RAM at a time.
- First prediction for a transformer triggers download + load (cold start); subsequent calls reuse the cached artifact until evicted by another transformer.
