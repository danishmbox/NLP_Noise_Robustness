# Render Deployment

Use `dashboard/deployment/render/render.yaml` as a Render Blueprint from the repository root.

- Set secret env vars (`HF_TOKEN`, `MODEL_SERVER_API_KEY`, `MODEL_SERVER_URL`, `CORS_ALLOWED_ORIGINS`) in the Render Dashboard.
- **Memory warning:** Render's 512 MB starter/free tier cannot hold PyTorch + a fine-tuned multilingual transformer in memory. Use a >= 2 GB RAM (4 GB recommended) plan for `nlp-noise-model-server`, or host `model-server` on Hugging Face Spaces / local fallback (Option B/C).
