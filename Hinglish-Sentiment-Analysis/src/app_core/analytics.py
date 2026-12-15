"""
Analytics loader for verified CSV and JSON research outputs.

Reads static artifacts from `data/results/` (copied from the research pipeline)
and enforces strict provenance labeling so historical or missing metrics are
never misrepresented.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import json

import pandas as pd

from src.app_core.config import RESULTS_DIR


@dataclass(frozen=True)
class ResearchAnalyticsBundle:
    """Preloaded research datasets for the Streamlit analytics dashboard."""

    clean_comparison: pd.DataFrame
    per_class_metrics: pd.DataFrame
    verified_robustness: pd.DataFrame
    full_robustness_with_historical: pd.DataFrame
    classical_tuning_results: pd.DataFrame
    classical_tuning_summary: Dict[str, Any]
    clean_validation_details: Dict[str, Dict[str, Any]]
    epoch_histories: Dict[str, pd.DataFrame]
    robustness_details: Dict[str, Dict[str, Any]]


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required analytics JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required analytics CSV not found: {path}")
    return pd.read_csv(path)


def load_research_analytics(results_dir: Path = RESULTS_DIR) -> ResearchAnalyticsBundle:
    """Loads all verified clean, robustness, tuning, and epoch-history artifacts."""
    analysis_dir = results_dir / "analysis"
    validation_dir = results_dir / "validation"
    tuning_dir = results_dir / "tuning"
    robustness_dir = results_dir / "robustness"

    clean_comparison = _read_csv(analysis_dir / "clean_model_comparison.csv")
    per_class_metrics = _read_csv(analysis_dir / "per_class_metrics.csv")
    verified_robustness = _read_csv(analysis_dir / "robustness_master.csv")
    full_robustness = _read_csv(analysis_dir / "noise_robustness_comparison.csv")

    classical_tuning_results = _read_csv(tuning_dir / "classical_tuning_results.csv")
    classical_tuning_summary = _read_json(tuning_dir / "classical_tuning_summary.json")

    clean_validation_details: Dict[str, Dict[str, Any]] = {
        "LinearSVC Baseline (C=1.0)": _read_json(validation_dir / "classical_baseline_val_metrics.json"),
        "MuRIL": _read_json(validation_dir / "muril_val_metrics.json"),
        "XLM-RoBERTa": _read_json(validation_dir / "xlm_roberta_val_metrics.json"),
        "mBERT": _read_json(validation_dir / "mbert_val_metrics.json"),
    }

    # Add Tuned LinearSVC confusion matrix from classical_tuning_summary if present, or note exact per-class stats
    epoch_histories: Dict[str, pd.DataFrame] = {}
    for label, slug in [("MuRIL", "muril"), ("XLM-RoBERTa", "xlm_roberta"), ("mBERT", "mbert")]:
        hist_path = validation_dir / f"{slug}_epoch_history.json"
        with open(hist_path, "r", encoding="utf-8") as f:
            epoch_histories[label] = pd.DataFrame(json.load(f))

    robustness_details: Dict[str, Dict[str, Any]] = {
        "Classical Baseline (C=1.0)": _read_json(robustness_dir / "classical_baseline_robustness_details.json"),
        "MuRIL": _read_json(robustness_dir / "muril_robustness_details.json"),
        "XLM-RoBERTa": _read_json(robustness_dir / "xlm_roberta_robustness_details.json"),
    }

    return ResearchAnalyticsBundle(
        clean_comparison=clean_comparison,
        per_class_metrics=per_class_metrics,
        verified_robustness=verified_robustness,
        full_robustness_with_historical=full_robustness,
        classical_tuning_results=classical_tuning_results,
        classical_tuning_summary=classical_tuning_summary,
        clean_validation_details=clean_validation_details,
        epoch_histories=epoch_histories,
        robustness_details=robustness_details,
    )


def confusion_matrix_to_dataframe(cm: List[List[int]], labels: List[str]) -> pd.DataFrame:
    """Converts a 3x3 confusion matrix array into a tidy long DataFrame for Altair."""
    rows = []
    for i, true_lbl in enumerate(labels):
        for j, pred_lbl in enumerate(labels):
            rows.append(
                {
                    "True Sentiment": true_lbl.capitalize(),
                    "Predicted Sentiment": pred_lbl.capitalize(),
                    "Count": int(cm[i][j]),
                }
            )
    return pd.DataFrame(rows)
