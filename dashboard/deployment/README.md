# Deployment Templates Overview

All services deploy from the **same** GitHub repository (`danishmbox/NLP_Noise_Robustness`).

## Component Targets

| Component | Path | Target Hosting | Notes |
|---|---|---|---|
| Future React Frontend | `dashboard/frontend/` | Vercel | Communicates only with `dashboard/backend/` |
| Express API Gateway | `dashboard/backend/` | Railway / Render / Node host | Lightweight (~100 MB RAM) |
| FastAPI Model Server | `dashboard/model-server/` | Hugging Face Docker Space / Railway / GPU/CPU VM | Needs >= 2–4 GB RAM for transformers |
| Trained Model Weights | Private HF Repo | `danishmbox/nlp-noise-robustness-models` | Accessed via read-only `HF_TOKEN` |

## Important Memory & Free-Tier Caveats

- **Do not assume 512 MB free-tier containers can run MuRIL/XLM-R/mBERT.** Loading PyTorch + Transformers + a single 236M–278M parameter checkpoint in FP32 on CPU typically consumes ~1.2–2.2 GB RAM.
- Always use `MAX_CACHED_TRANSFORMERS=1` and `--workers 1` unless running on a higher-RAM / GPU host.
- See [`../docs/deployment.md`](../docs/deployment.md) for complete cloud deployment and **15 December 2026 Demonstration Fallback** instructions (Options A, B, and C).
