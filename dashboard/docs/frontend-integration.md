# Frontend Integration Contract

This document defines everything the future React (`dashboard/frontend/`) application needs to integrate with the **Express API Gateway** (`dashboard/backend/`).

> **Rule:** The React frontend must communicate **exclusively** with the Express API Gateway (`/api/v1/*`). Never call the Python FastAPI server directly from browser code, and never put `HF_TOKEN` or `MODEL_SERVER_API_KEY` in frontend env vars.

See [`api-types.ts`](./api-types.ts) for TypeScript definitions and [`openapi.json`](./openapi.json) for the full OpenAPI 3.0.3 schema.

## Base URL & Timeouts

- Local development gateway: `http://localhost:4000/api/v1`
- Recommended Axios/fetch client timeout in React: **`190000` ms** for `/sentiment/compare`, `/sentiment/with-noise`, and `/evaluation/dataset` (since lazy loading 3 transformers sequentially on CPU can take 30–150 seconds on cold starts), and **`15000` ms** for `/health`, `/models`, and `/research/*`.

## Core Constants

- **Model IDs:** `"classical_baseline"`, `"classical_tuned"`, `"muril"`, `"xlm_roberta"`, `"mbert"`
- **Canonical Sentiment Labels:** `0 = "negative"`, `1 = "neutral"`, `2 = "positive"`
- **Noise Modes:** `"clean"`, `"manual"`, `"typo"`, `"transliteration"`
- **Allowed Automatic Severities:** `0.05` (5%), `0.1` (10%), `0.15` (15%), `0.2` (20%)
- **Default Random Seed:** `42`

## Page-to-Endpoint Mapping

1. **Project Overview:** `GET /api/v1/research/overview`, `GET /api/v1/research/limitations`
2. **Sentiment Analysis:** `POST /api/v1/sentiment/predict`, `GET /api/v1/models`
3. **Model Comparison:** `POST /api/v1/sentiment/compare`
4. **Noise Robustness Analysis:** `POST /api/v1/sentiment/with-noise`, `POST /api/v1/noise/generate`, `GET /api/v1/research/robustness`
5. **Performance Dashboard:** `GET /api/v1/research/clean-results`, `GET /api/v1/research/per-class-metrics`, `GET /api/v1/research/confusion-matrices`, `GET /api/v1/research/confusion-matrices/:modelId/image`, `GET /api/v1/research/hyperparameters`, `GET /api/v1/research/tuning`
6. **About Project:** `GET /api/v1/research/overview`, `GET /api/v1/research/limitations`
7. **Dataset Evaluation:** `POST /api/v1/evaluation/dataset` (supports `multipart/form-data` CSV upload or JSON)
8. **Model Connection Status:** `GET /api/v1/health`, `GET /api/v1/models`, `GET /api/v1/models/status`

## Chart Data & Missing-Data Rules for Recharts

- `GET /api/v1/research/robustness` returns `data.chart_series.typo` and `data.chart_series.transliteration` pre-formatted for Recharts `<LineChart>` (`[{ severity: 0.0, severity_label: "0% (Clean)", classical_baseline: 0.5915, muril: 0.6377, xlm_roberta: 0.6323 }, ...]`).
- **Never treat `null` as `0`.** Missing artifacts (`classical_tuned` robustness, `mbert` robustness in repo, `results/tuning/`) return `null` with `data_status: "unavailable_in_repo"`. Render `"Unavailable"` badges rather than `0.00`.
- **Never rank LinearSVC vs Transformer confidence together:** Render `score_type === "decision_function"` as `"SVM Margin"` and `score_type === "probability"` as `"Softmax Probability"`.
- **Retention > 100%:** Valid (e.g. `100.36%` for XLM-R transliteration 15%); do not clamp axis domain to `100%`.
