# Railway Deployment

Deploy both services from the `danishmbox/NLP_Noise_Robustness` GitHub repository:

1. Create **two** Railway services connected to the same repository:
   - **Backend service** using `dashboard/deployment/railway/railway.backend.json` (root context).
   - **Model-server service** using `dashboard/deployment/railway/railway.model-server.json` (root context so `src/`, `configs/`, and `results/` are included).
2. Configure environment variables in Railway's Variables tab (never commit `.env`):
   - On `model-server`: `APP_ENV=production`, `HF_REPO_ID=danishmbox/nlp-noise-robustness-models`, `HF_TOKEN`, `MODEL_SERVER_API_KEY`, `MAX_CACHED_TRANSFORMERS=1`, `MAX_CONCURRENT_INFERENCES=1`.
   - On `backend`: `NODE_ENV=production`, `MODEL_SERVER_URL=http://<model-server-private-domain>:8000` (or HTTPS public URL), `MODEL_SERVER_API_KEY`, `CORS_ALLOWED_ORIGINS`, `REQUEST_TIMEOUT_MS=180000`.
3. Verify memory limits on your Railway plan before enabling transformer inference.
