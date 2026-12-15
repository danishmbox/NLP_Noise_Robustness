# NLP_Noise_Robustness — Research Dashboard Frontend

Responsive React + TypeScript + Tailwind CSS dashboard for evaluating the robustness of classical and transformer sentiment models to linguistic noise in Hindi-English code-mixed text.

## Architecture

- **Framework:** React 18, TypeScript, Vite, Tailwind CSS (dark/light theme)
- **Routing & State:** React Router v6 (lazy-loaded pages), TanStack Query, React Context (theme & toast notifications)
- **Charts & UI:** Recharts, Lucide React icons
- **API Communication:** Centralized Axios client (`src/services/apiClient.ts` & `src/services/dashboardApi.ts`) communicating **exclusively** with the Express API Gateway (`VITE_API_BASE_URL`)

## Available Pages

1. **Research Overview** (`/`) — KPI summary, clean Macro-F1 vs Accuracy chart, pipeline overview, artifact provenance table
2. **Sentiment Analysis** (`/sentiment`) — Single-model inference with softmax probability / LinearSVC margin charts
3. **Model Comparison** (`/compare`) — Multi-model comparison across all 5 architectures with JSON/CSV export
4. **Live Noise Playground** (`/playground`) — Clean vs noisy testing (manual, typo, transliteration, severities 5%–20%, seed 42), word diff, stability summary
5. **Noise Robustness Analysis** (`/robustness`) — Separate typo & transliteration curves, Macro-F1/Accuracy toggle, degradation & retention (>100% preserved)
6. **Model Performance** (`/performance`) — Clean dev metrics, per-class P/R/F1/support, interactive 3x3 confusion matrices + verified PNG plots, epoch curves
7. **Hyperparameter Tuning** (`/tuning`) — Verified tuning tables + honest missing-artifact states with separated historical references
8. **Custom Dataset Evaluation** (`/evaluate`) — Drag-and-drop CSV evaluation (max 100 rows / 2 MB) across clean/paired/automatic noise modes
9. **Model Status** (`/models`) — Live registry, RAM cache state (`MAX_CACHED_TRANSFORMERS`), device/revision info, single-example test action
10. **About Research** (`/about`) — Problem statement, dataset splits, architectures, noise methodology, live limitations from backend

## Local Setup & Commands

```powershell
cd dashboard/frontend
npm install
copy .env.example .env
npm run dev
```

Frontend dev URL: `http://localhost:5173`

## Environment Variables

See [`.env.example`](.env.example):

- `VITE_API_BASE_URL` — Express API Gateway URL (default local: `http://localhost:4000/api/v1`)
- `VITE_INFERENCE_TIMEOUT_MS` — Timeout for 5-model / dataset inference requests (`190000`)
- `VITE_DEFAULT_TIMEOUT_MS` — Timeout for health & research metadata requests (`15000`)

> **Security:** Never place `HF_TOKEN` or `MODEL_SERVER_API_KEY` in frontend environment variables.

## Quality Checks & Production Build

```powershell
npm run typecheck
npm run lint
npm test
npm run build
```

Production build outputs to `dist/`.

## Vercel Deployment

- Connect `https://github.com/danishmbox/NLP_Noise_Robustness` in Vercel.
- Set **Root Directory** to `dashboard/frontend`.
- Framework Preset: `Vite` (`vercel.json` handles SPA client-side route rewrites).
- Build Command: `npm run build` | Output Directory: `dist`.
- Set Vercel Environment Variable `VITE_API_BASE_URL` to your deployed Express API Gateway URL (`https://<your-gateway>/api/v1`).

## Known Limitations

- 5-model CPU comparisons run sequentially (~18s warm local cache) due to `MAX_CACHED_TRANSFORMERS=1`.
- Missing local repository artifacts (`results/tuning/`, `classical_tuned` clean/robustness, local `mbert` robustness CSV) are rendered honestly as `Unavailable`.
