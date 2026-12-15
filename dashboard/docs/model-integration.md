# Model Integration & Private Hugging Face Repository Guide

## Private Model Repository

- **Repository ID:** `danishmbox/nlp-noise-robustness-models`
- **Access Model:** Private repository accessed via read-only `HF_TOKEN` on the FastAPI model server only.

## Registered Models (`dashboard/model-server/model_registry.json`)

| Model ID | Architecture | Artifact Type | Default Subpath | Score Type | Max Length |
|---|---|---|---|---|---|
| `classical_baseline` | Word+Char TF-IDF + LinearSVC (C=1.0) | `joblib_pipeline` | `classical_baseline/classical_baseline_pipeline.joblib` | `decision_function` | `null` |
| `classical_tuned` | Word+Char TF-IDF + LinearSVC (C=0.1) | `joblib_pipeline` | `classical_tuned/classical_best_tuned_pipeline.joblib` | `decision_function` | `null` |
| `muril` | `google/muril-base-cased` (fine-tuned) | `huggingface_checkpoint` | `muril` | `probability` | `128` |
| `xlm_roberta` | `xlm-roberta-base` (fine-tuned) | `huggingface_checkpoint` | `xlm_roberta` | `probability` | `128` |
| `mbert` | `bert-base-multilingual-cased` (fine-tuned) | `huggingface_checkpoint` | `mbert` | `probability` | `128` |

> **Important:** Because `HF_TOKEN` was not present in the local build environment, the exact internal folder layout of `danishmbox/nlp-noise-robustness-models` could not be remotely inspected yet. Run `python dashboard/model-server/scripts/verify_hf_repo.py` after configuring `HF_TOKEN`, and adjust `MODEL_PATH_*` in `dashboard/model-server/.env` or `model_registry.json` if your uploaded subfolder/file names differ.

## Lazy Loading & Memory Management

- No weights are downloaded or loaded at FastAPI startup.
- `MAX_CACHED_TRANSFORMERS=1` keeps at most one transformer checkpoint in RAM/VRAM at a time, evicting the least-recently-used inactive model via `del`, `gc.collect()`, and `torch.cuda.empty_cache()`.
- `local_files_only=True` is enforced after resolving the downloaded/local directory so the server **never** silently substitutes un-finetuned base pretrained weights.
- Transformer `config.id2label` is strictly validated against `{0: "negative", 1: "neutral", 2: "positive"}` and `num_labels == 3`.

## Classical vs Transformer Score Semantics

- **LinearSVC (`classical_baseline`, `classical_tuned`)**: Uses `pipeline.predict()` and `pipeline.decision_function()` mapped via `pipeline.classes_`. Output `score_type` is `"decision_function"`. Margins are **not** probabilities and are never converted to fake percentages.
- **Transformers (`muril`, `xlm_roberta`, `mbert`)**: Runs under `model.eval()` and `torch.inference_mode()` with `torch.softmax(logits, dim=-1)`. Output `score_type` is `"probability"` (uncalibrated softmax).
