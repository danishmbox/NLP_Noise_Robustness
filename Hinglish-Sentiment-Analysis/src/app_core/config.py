"""
Central configuration and canonical label definitions for the Hinglish Sentiment Analysis app.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


APP_ROOT: Path = Path(__file__).resolve().parent.parent.parent
MODELS_DIR: Path = APP_ROOT / "models"
RESULTS_DIR: Path = APP_ROOT / "data" / "results"

# Canonical label definitions matching the research protocol
ID2LABEL: Dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

CANONICAL_LOWER_TO_ID: Dict[str, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

ORDERED_LOWER_LABELS: List[str] = ["negative", "neutral", "positive"]
ORDERED_DISPLAY_LABELS: List[str] = ["Negative", "Neutral", "Positive"]

HF_REPO_ID: str = "danishmbox/nlp-noise-robustness-models"
HF_REPO_URL: str = f"https://huggingface.co/{HF_REPO_ID}"


@dataclass(frozen=True)
class ClassicalModelSpec:
    """Metadata and artifact location for a classical scikit-learn pipeline."""

    key: str
    display_name: str
    short_name: str
    artifact_filename: str
    hyperparams_summary: str
    clean_dev_macro_f1: float
    clean_dev_accuracy: float
    clean_dev_weighted_f1: float
    has_robustness_eval: bool

    @property
    def artifact_path(self) -> Path:
        return MODELS_DIR / self.artifact_filename


@dataclass(frozen=True)
class TransformerModelSpec:
    """Metadata and checkpoint resolution rules for a fine-tuned transformer model."""

    key: str
    display_name: str
    base_checkpoint: str
    local_dir_name: str
    hf_subfolder: str
    max_length: int
    clean_dev_macro_f1: float
    clean_dev_accuracy: float
    clean_dev_weighted_f1: float
    has_verified_robustness_eval: bool

    @property
    def local_checkpoint_dir(self) -> Path:
        return MODELS_DIR / self.local_dir_name


CLASSICAL_MODELS: Dict[str, ClassicalModelSpec] = {
    "classical_baseline": ClassicalModelSpec(
        key="classical_baseline",
        display_name="LinearSVC Baseline (C=1.0)",
        short_name="Baseline (C=1.0)",
        artifact_filename="classical_baseline_pipeline.joblib",
        hyperparams_summary="Word TF-IDF (1,2) + Char_wb TF-IDF (2,5) + LinearSVC (C=1.0, unweighted)",
        clean_dev_macro_f1=0.5915,
        clean_dev_accuracy=0.5877,
        clean_dev_weighted_f1=0.5863,
        has_robustness_eval=True,
    ),
    "classical_tuned": ClassicalModelSpec(
        key="classical_tuned",
        display_name="Tuned LinearSVC (C=0.1)",
        short_name="Tuned (C=0.1)",
        artifact_filename="classical_best_tuned_pipeline.joblib",
        hyperparams_summary="Word TF-IDF (1,2) + Char_wb TF-IDF (2,5) + LinearSVC (C=0.1, unweighted)",
        clean_dev_macro_f1=0.6244,
        clean_dev_accuracy=0.6210,
        clean_dev_weighted_f1=0.6200,
        has_robustness_eval=False,
    ),
}

TRANSFORMER_MODELS: Dict[str, TransformerModelSpec] = {
    "muril": TransformerModelSpec(
        key="muril",
        display_name="MuRIL (google/muril-base-cased)",
        base_checkpoint="google/muril-base-cased",
        local_dir_name="muril_best_checkpoint",
        hf_subfolder="muril_best_checkpoint",
        max_length=128,
        clean_dev_macro_f1=0.6381,
        clean_dev_accuracy=0.6333,
        clean_dev_weighted_f1=0.6338,
        has_verified_robustness_eval=True,
    ),
    "xlm_roberta": TransformerModelSpec(
        key="xlm_roberta",
        display_name="XLM-RoBERTa (xlm-roberta-base)",
        base_checkpoint="xlm-roberta-base",
        local_dir_name="xlm_roberta_best_checkpoint",
        hf_subfolder="xlm_roberta_best_checkpoint",
        max_length=128,
        clean_dev_macro_f1=0.6313,
        clean_dev_accuracy=0.6283,
        clean_dev_weighted_f1=0.6265,
        has_verified_robustness_eval=True,
    ),
    "mbert": TransformerModelSpec(
        key="mbert",
        display_name="mBERT (bert-base-multilingual-cased)",
        base_checkpoint="bert-base-multilingual-cased",
        local_dir_name="mbert_best_checkpoint",
        hf_subfolder="mbert_best_checkpoint",
        max_length=128,
        clean_dev_macro_f1=0.6177,
        clean_dev_accuracy=0.6137,
        clean_dev_weighted_f1=0.6141,
        has_verified_robustness_eval=False,
    ),
}

SAMPLE_HINGLISH_TEXTS: Dict[str, str] = {
    "Positive — Movie praise": "Bhai ye movie ekdum mast thi, acting aur music dono zabardast hai!",
    "Negative — Product complaint": "Bakwas service hai bilkul, paisa aur time dono barbaad ho gaya.",
    "Neutral — Everyday update": "Kal office se 6 baje nikal ke market jaana hai groceries lene.",
    "Code-mixed with slang": "Yaar match toh kaafi intense tha, end mein thoda boring lagne laga.",
}
