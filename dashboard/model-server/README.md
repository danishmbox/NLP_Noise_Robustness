# FastAPI Model Inference Server

Python + FastAPI inference service for **NLP_Noise_Robustness**.

## Responsibilities

- Lazy loading and bounded LRU caching (`MAX_CACHED_TRANSFORMERS=1`) for the 5 trained sentiment models:
  - `classical_baseline` (Word+Char TF-IDF + LinearSVC, `.joblib`)
  - `classical_tuned` (Word+Char TF-IDF + LinearSVC, `.joblib`)
  - `muril` (Fine-tuned `google/muril-base-cased`)
  - `xlm_roberta` (Fine-tuned `xlm-roberta-base`)
  - `mbert` (Fine-tuned `bert-base-multilingual-cased`)
- Private Hugging Face Hub artifact retrieval (`danishmbox/nlp-noise-robustness-models`) with optional local offline fallback (`LOCAL_MODELS_DIR`).
- Hinglish linguistic noise generation via `src/noise/engine.py`.
- Clean vs noisy model comparison and labelled dataset evaluation.
- Verified research artifact and robustness metrics serving from `results/` and `configs/`.

## Local Setup (Python 3.11)

```powershell
cd dashboard/model-server
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0"
pip install -r requirements-dev.txt
copy .env.example .env
```

## Verify Private Hugging Face Access

```powershell
python scripts/verify_hf_repo.py
```

## Run Server

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

> **Note on Workers:** Always keep `--workers 1` on memory-constrained CPU instances. Increasing workers multiplies transformer RAM usage across processes.

## Interactive Docs

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

## Run Tests

```powershell
pytest tests/ -v
```
