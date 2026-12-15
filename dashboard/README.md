# NLP_Noise_Robustness — Research Dashboard Backend & ML Inference Server

Production-oriented backend and ML inference infrastructure for:
**Evaluating the Robustness of NLP Models to Linguistic Noise in Hindi-English Code-Mixed Text** (SemEval-2020 Task 9 SentiMix).

---

## Project Objective

Provide a reliable, modular API layer connecting our five trained sentiment models and historical experimental artifacts to the upcoming React research dashboard (`dashboard/frontend/`, reserved for the next phase).

## Architecture

```text
React Frontend (future phase — dashboard/frontend/)
        │
        ▼  HTTPS / JSON
Node.js + Express API Gateway (dashboard/backend/, Port 4000)
        │
        ▼  Internal HTTP + X-API-Key
Python + FastAPI Model Inference Server (dashboard/model-server/, Port 8000)
        │
        ├──► Private Hugging Face Hub (danishmbox/nlp-noise-robustness-models)
        └──► Existing Research Modules & Artifacts (src/, configs/, results/)
```

- See [`docs/architecture.md`](docs/architecture.md) for detailed service boundaries and concurrency design.

## Folder Structure

```text
dashboard/
├── frontend/                   # Reserved for React frontend (next phase)
├── backend/                    # Node.js + Express API gateway
├── model-server/               # Python + FastAPI ML inference & research server
├── deployment/                 # Hugging Face Space, Railway, and Render templates
├── scripts/                    # PowerShell (.ps1) and Bash (.sh) setup/start/test scripts
├── docs/                       # Architecture, API contracts, OpenAPI spec, TypeScript types, Postman collection
├── docker-compose.yml          # Local Docker integration (backend:4000 + model-server:8000)
└── .gitignore                  # Ignores .env, caches, venv, node_modules, checkpoints
```

## Technology Stack

- **API Gateway:** Node.js, Express, Axios, Zod, Helmet, CORS, `express-rate-limit`, Multer (memory-only), Swagger UI.
- **Model Server:** Python, FastAPI, Pydantic v2, Uvicorn, Hugging Face Hub, Transformers, PyTorch, Scikit-learn (`1.9.1`), Joblib (`1.6.0`), NumPy, Pandas.
- **Testing:** `pytest` + `httpx` (Python), `node --test` + `supertest` (Node.js).
- **Deployment:** Docker, Docker Compose, Hugging Face Docker Space template, Railway, Render.

---

## Connect Your Trained Models

Follow these 8 steps to connect your five trained models from the private Hugging Face repository:

1. **Configure the private Hugging Face repository ID:**
   In `dashboard/model-server/.env` (copied from `.env.example`), verify:
   ```env
   HF_REPO_ID=danishmbox/nlp-noise-robustness-models
   HF_REVISION=main
   ```
2. **Configure authorized read access:**
   Add a read-only Hugging Face token (never commit this or paste it into code/chat):
   ```env
   HF_TOKEN=hf_your_readonly_token_here
   ```
   *(For offline demonstrations, set `LOCAL_MODELS_DIR` to a local folder containing the downloaded model artifacts instead.)*
3. **Determine/verify actual model artifact paths:**
   Inspect `dashboard/model-server/model_registry.json`. Default configured subpaths are:
   - `classical_baseline`: `classical_baseline/classical_baseline_pipeline.joblib`
   - `classical_tuned`: `classical_tuned/classical_best_tuned_pipeline.joblib`
   - `muril`: `muril`
   - `xlm_roberta`: `xlm_roberta`
   - `mbert`: `mbert`
   Override any path via `MODEL_PATH_CLASSICAL_BASELINE`, `MODEL_PATH_CLASSICAL_TUNED`, `MODEL_PATH_MURIL`, `MODEL_PATH_XLM_ROBERTA`, or `MODEL_PATH_MBERT` in `.env` if your repository layout differs.
4. **Verify repository access (without downloading weights):**
   ```powershell
   .\dashboard\model-server\.venv311\Scripts\python.exe dashboard\model-server\scripts\verify_hf_repo.py
   ```
5. **Start the inference server:**
   ```powershell
   cd dashboard/model-server
   .\.venv311\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
6. **Test actual model predictions:**
   ```powershell
   Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body '{"model_id":"muril","text":"Ye movie bahut acchi hai"}'
   ```
7. **Configure the Express model-server URL:**
   In `dashboard/backend/.env`, set:
   ```env
   MODEL_SERVER_URL=http://localhost:8000
   MODEL_SERVER_API_KEY=<same-key-as-model-server-if-configured>
   ```
8. **Verify full backend integration:**
   Start Express (`cd dashboard/backend; npm run dev`) and verify:
   ```powershell
   Invoke-RestMethod -Uri "http://localhost:4000/api/v1/health"
   ```

---

## Installation & Startup

### Local Setup (Windows PowerShell)

```powershell
.\dashboard\scripts\setup.ps1
```

> **Note:** On full ML hosts (or Linux/Docker), also install `torch` and `transformers` (included in `dashboard/model-server/requirements.txt`) for live transformer inference.

### Start All Three Services (Local Development)

```powershell
# Terminal 1 — FastAPI Model Server (Port 8000)
cd dashboard/model-server
.\.venv311\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1

# Terminal 2 — Express API Gateway (Port 4000)
cd dashboard/backend
npm start

# Terminal 3 — React Research Dashboard Frontend (Port 5173)
cd dashboard/frontend
npm run dev
```

Or launch backend + model-server together with:

```powershell
.\dashboard\scripts\start-dev.ps1
```

### Docker Compose Startup

Run from inside `dashboard/` (build context automatically uses repository root `..`):

```powershell
cd dashboard
docker compose up --build
```

## Environment Variables

- Express Gateway template: [`backend/.env.example`](backend/.env.example)
- FastAPI Model Server template: [`model-server/.env.example`](model-server/.env.example)
- In production (`NODE_ENV=production` / `APP_ENV=production`), both services fail fast if `MODEL_SERVER_API_KEY` is missing.

## Model Caching & Memory Management

- Models are **never** all loaded at startup (true lazy loading).
- `MAX_CACHED_TRANSFORMERS=1` keeps at most one transformer in RAM/VRAM, evicting inactive LRU models via `gc.collect()` and `torch.cuda.empty_cache()`.
- Keep `--workers 1` on `uvicorn` for memory-constrained CPU hosting.

## API Documentation

- **Express Gateway Swagger UI:** `http://localhost:4000/api-docs`
- **FastAPI Swagger UI:** `http://localhost:8000/docs`
- **OpenAPI JSON:** [`docs/openapi.json`](docs/openapi.json)
- **API Contract & Examples:** [`docs/api-contract.md`](docs/api-contract.md)
- **Postman Collection:** [`docs/postman_collection.json`](docs/postman_collection.json)

## Research Data Integration & Known Limitations

- Verified development-set (`dev.csv`, 3,000 samples) artifacts are read directly from `results/validation/`, `results/robustness/`, and `configs/`.
- Missing local artifacts (`results/tuning/`, `classical_tuned` metrics, `mbert` robustness summary) are explicitly reported as `unavailable_in_repo` / `null` — never zero-filled or fabricated.
- `GET /api/v1/research/limitations` exposes all methodological caveats (held-out `test.csv` untouched, session baseline separation, LinearSVC margins vs softmax probabilities, and absence of formal significance tests).

## Automated Testing

```powershell
.\dashboard\scripts\test-all.ps1
```

Or individually:

```powershell
# FastAPI tests
cd dashboard/model-server
.\.venv311\Scripts\python.exe -m pytest tests/ -v

# Express Gateway tests
cd dashboard/backend
npm test
```

## Deployment & Demonstration Fallback

- Deployment guides: [`docs/deployment.md`](docs/deployment.md) and [`deployment/README.md`](deployment/README.md).
- Includes Hugging Face Docker Space template, Railway, Render, and **15 December 2026** local/temporary compute fallback options.

### Temporary Public HTTPS Demo (Cloudflare Quick Tunnel — Local Single-Origin)

For a temporary demonstration URL served from your local machine (not permanent cloud hosting — goes offline when stopped):

```powershell
# Build production frontend (/api/v1), start private FastAPI (127.0.0.1:8000),
# start secured Express single-origin server (127.0.0.1:4000), and open Quick Tunnel
.\dashboard\scripts\start-tunnel.ps1

# Stop all temporary deployment processes cleanly
.\dashboard\scripts\stop-tunnel.ps1
```

- FastAPI remains private on `127.0.0.1:8000` with `MODEL_SERVER_API_KEY` required.
- Express (`SERVE_FRONTEND=true`, `TRUST_PROXY=1`) serves the production React `dist/` bundle and `/api/v1/*` from one origin and enables `PUBLIC_API_KEY` demo access protection (`dashboard/backend/.env`).
- Local 3-service development (`localhost:5173` + `4000` + `8000`) via `start-dev.ps1` remains unchanged.

## Troubleshooting

- **503 `MODEL_SERVER_UNAVAILABLE`:** Ensure FastAPI is running on `MODEL_SERVER_URL` (use `http://model-server:8000` inside Docker, `http://localhost:8000` locally).
- **504 `UPSTREAM_TIMEOUT`:** First-time transformer download + CPU loading can exceed short timeouts; `REQUEST_TIMEOUT_MS` defaults to `180000` (3 minutes).
- **HF 401/403 on private repo:** Set a valid read-only `HF_TOKEN` in `dashboard/model-server/.env` and verify paths with `scripts/verify_hf_repo.py`.

## Future Frontend Integration

- See [`docs/frontend-integration.md`](docs/frontend-integration.md) and [`docs/api-types.ts`](docs/api-types.ts).
