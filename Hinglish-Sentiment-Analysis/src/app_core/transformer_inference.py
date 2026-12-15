"""
Modular transformer inference & checkpoint readiness interface.

Supports MuRIL, XLM-RoBERTa, and mBERT once fine-tuned checkpoints are placed
locally under `models/<slug>_best_checkpoint/` or published with accessible
weights on Hugging Face Hub (`danishmbox/nlp-noise-robustness-models`).

Strict rules enforced here:
- Never assume `/content/drive` exists on Windows.
- Never substitute base pretrained weights (e.g., `google/muril-base-cased`)
  when fine-tuned checkpoints are unavailable.
- Never report a transformer model as available until its checkpoint files,
  runtime dependencies, and canonical `id2label` mapping are verified.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import importlib
import json
import os

from src.app_core.config import (
    CANONICAL_LOWER_TO_ID,
    HF_REPO_ID,
    ID2LABEL,
    TRANSFORMER_MODELS,
    TransformerModelSpec,
)


WEIGHT_FILENAMES = ("model.safetensors", "pytorch_model.bin")
TOKENIZER_FILENAMES = ("tokenizer.json", "tokenizer_config.json")


@dataclass(frozen=True)
class TransformerAvailability:
    """Readiness report for a single fine-tuned transformer model."""

    key: str
    display_name: str
    base_checkpoint: str
    available: bool
    source_location: Optional[str]
    status_summary: str
    missing_items: List[str]
    hf_repo_id: str = HF_REPO_ID


def _is_pkg_installed(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def _validate_id2label_dict(raw_id2label: Any) -> Dict[int, str]:
    """Verifies checkpoint id2label matches {0: 'negative', 1: 'neutral', 2: 'positive'}."""
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise ValueError("Missing or invalid 'id2label' in checkpoint config.json.")

    normalized: Dict[int, str] = {}
    for k, v in raw_id2label.items():
        int_k = int(k)
        val_lower = str(v).strip().lower()
        if val_lower not in CANONICAL_LOWER_TO_ID or CANONICAL_LOWER_TO_ID[val_lower] != int_k:
            raise ValueError(
                f"Label mapping mismatch in checkpoint config.json: {raw_id2label}. "
                "Expected {0: 'negative', 1: 'neutral', 2: 'positive'}."
            )
        normalized[int_k] = ID2LABEL[int_k]

    if set(normalized.keys()) != {0, 1, 2}:
        raise ValueError(f"Expected 3 classes {{0,1,2}}, found: {normalized}")

    return normalized


def _inspect_local_checkpoint_dir(ckpt_dir: Path) -> Tuple[bool, List[str]]:
    """Checks whether a local checkpoint directory contains required config, weights, and tokenizer."""
    missing: List[str] = []
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return False, [
            f"Local checkpoint directory missing: {ckpt_dir}",
            "config.json",
            "model.safetensors or pytorch_model.bin",
            "tokenizer files (tokenizer.json / tokenizer_config.json)",
        ]

    config_path = ckpt_dir / "config.json"
    if not config_path.exists():
        missing.append("config.json")
    else:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
            _validate_id2label_dict(cfg_data.get("id2label"))
        except Exception as exc:
            missing.append(f"valid id2label in config.json ({exc})")

    if not any((ckpt_dir / fname).exists() for fname in WEIGHT_FILENAMES):
        missing.append("model.safetensors or pytorch_model.bin")

    if not any((ckpt_dir / fname).exists() for fname in TOKENIZER_FILENAMES):
        missing.append("tokenizer.json or tokenizer_config.json")

    return len(missing) == 0, missing


def check_hf_repo_access(repo_id: str = HF_REPO_ID, token: Optional[str] = None) -> Dict[str, Any]:
    """
    Checks Hugging Face Hub repository accessibility without assuming folder layout.
    Returns structured status for display in the Model Readiness panel.
    """
    if not _is_pkg_installed("huggingface_hub"):
        return {
            "checked_with_hub_sdk": False,
            "accessible": False,
            "detail": (
                "huggingface_hub is not installed in this environment. "
                "Unauthenticated API check to danishmbox/nlp-noise-robustness-models "
                "previously returned HTTP 401 (private, gated, or not yet uploaded)."
            ),
            "files": [],
        }

    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        return {
            "checked_with_hub_sdk": True,
            "accessible": True,
            "detail": f"Accessible ({len(files)} files found).",
            "files": list(files),
        }
    except Exception as exc:
        return {
            "checked_with_hub_sdk": True,
            "accessible": False,
            "detail": f"Cannot access '{repo_id}': {exc}",
            "files": [],
        }


def get_transformer_availability(spec: TransformerModelSpec) -> TransformerAvailability:
    """Evaluates whether a fine-tuned transformer checkpoint is ready for local inference."""
    missing_items: List[str] = []

    local_ok, local_missing = _inspect_local_checkpoint_dir(spec.local_checkpoint_dir)
    if not local_ok:
        missing_items.extend(local_missing)

    required_pkgs = ["torch", "transformers", "sentencepiece", "huggingface_hub"]
    missing_pkgs = [pkg for pkg in required_pkgs if not _is_pkg_installed(pkg)]
    if missing_pkgs:
        missing_items.append(f"Python packages not installed: {', '.join(missing_pkgs)}")

    if local_ok and not missing_pkgs:
        return TransformerAvailability(
            key=spec.key,
            display_name=spec.display_name,
            base_checkpoint=spec.base_checkpoint,
            available=True,
            source_location=str(spec.local_checkpoint_dir),
            status_summary="Verified local fine-tuned checkpoint ready.",
            missing_items=[],
        )

    return TransformerAvailability(
        key=spec.key,
        display_name=spec.display_name,
        base_checkpoint=spec.base_checkpoint,
        available=False,
        source_location=None,
        status_summary="Unavailable — fine-tuned checkpoint not accessible locally.",
        missing_items=missing_items,
    )


def list_all_transformer_statuses() -> List[TransformerAvailability]:
    """Returns readiness status for all three Tier 1 transformer models."""
    return [get_transformer_availability(spec) for spec in TRANSFORMER_MODELS.values()]


def load_transformer_pipeline(model_key: str) -> Tuple[Any, Any, Dict[int, str], Any]:
    """
    Modular loader for a verified fine-tuned transformer checkpoint.
    Raises RuntimeError if checkpoint or dependencies are not available.
    Never substitutes base pretrained weights.
    """
    if model_key not in TRANSFORMER_MODELS:
        raise ValueError(f"Unknown transformer model key: '{model_key}'.")

    spec = TRANSFORMER_MODELS[model_key]
    status = get_transformer_availability(spec)
    if not status.available or status.source_location is None:
        raise RuntimeError(
            f"Fine-tuned checkpoint for '{spec.display_name}' is not available. "
            f"Missing: {'; '.join(status.missing_items)}"
        )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt_path = Path(status.source_location)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_path)
    validated_id2label = _validate_id2label_dict(model.config.id2label)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, validated_id2label, device


def predict_transformer_single(
    tokenizer: Any,
    model: Any,
    id2label: Dict[int, str],
    device: Any,
    text: str,
    max_length: int = 128,
) -> Dict[str, Any]:
    """
    Runs inference-only sentiment classification on a single text string for a loaded
    fine-tuned transformer model.
    """
    if text is None or not str(text).strip():
        raise ValueError("Please enter non-empty Hinglish text before running prediction.")

    import torch

    enc = tokenizer(
        [str(text).strip()],
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()

    pred_id = int(max(range(len(probs)), key=lambda i: probs[i]))
    scores = {id2label[i]: round(float(probs[i]), 4) for i in range(len(probs))}

    return {
        "predicted_id": pred_id,
        "predicted_label": id2label[pred_id],
        "probabilities": scores,
        "score_type_label": "Softmax Probabilities (Transformer logits)",
    }
