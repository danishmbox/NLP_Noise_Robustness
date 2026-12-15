"""
Research Artifact Reader and Robustness Metrics Service.
- Reads actual JSON/CSV/config artifacts from results/ and configs/.
- Restricts access strictly to approved directories (prevents path traversal).
- Computes degradation and retention without clipping retention > 100% or replacing nulls with 0.
- Explicitly distinguishes verified repository artifacts from missing/historical-reference records.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.config import Settings, get_settings
from app.schemas.common import ALLOWED_MODEL_IDS, CANONICAL_ID2LABEL, ORDERED_LABELS
from app.utils.security import ensure_within_directory


MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "classical_baseline": "Classical Baseline (TF-IDF + LinearSVC)",
    "classical_tuned": "Classical Tuned (TF-IDF + LinearSVC)",
    "muril": "MuRIL",
    "xlm_roberta": "XLM-RoBERTa",
    "mbert": "Multilingual BERT (mBERT)",
}

MODEL_SLUG_ALIASES: Dict[str, str] = {
    "classical_baseline": "classical_baseline",
    "model a: word+char tf-idf + linearsvc": "classical_baseline",
    "classical baseline": "classical_baseline",
    "classical_tuned": "classical_tuned",
    "classical tuned": "classical_tuned",
    "muril": "muril",
    "xlm_roberta": "xlm_roberta",
    "xlm-roberta": "xlm_roberta",
    "mbert": "mbert",
    "multilingual bert": "mbert",
}

CRITICAL_LIMITATIONS: List[Dict[str, Any]] = [
    {
        "id": "classical_tuned_robustness_unavailable",
        "severity": "high",
        "title": "Classical Tuned robustness evaluation unavailable",
        "description": (
            "Robustness evaluation artifacts under controlled typo and transliteration noise are not available "
            "for Classical Tuned (C=0.1). Classical Baseline robustness results must not be attributed to Classical Tuned."
        ),
    },
    {
        "id": "mbert_robustness_artifacts_missing",
        "severity": "medium",
        "title": "mBERT noisy robustness local artifacts missing",
        "description": (
            "mBERT noisy robustness experiments were historically executed, but the CSV/JSON artifacts are not present "
            "in this repository checkout. Any historical numbers are flagged as unverified historical references."
        ),
    },
    {
        "id": "tuning_artifacts_missing_in_repo",
        "severity": "medium",
        "title": "Hyperparameter tuning result tables absent from local repository",
        "description": (
            "Historical classical tuning (14 LinearSVC configurations) and mBERT learning-rate trials (1e-5, 3e-5) "
            "are documented in project history, but results/tuning/ CSV files are not present in this checkout."
        ),
    },
    {
        "id": "transformer_tuning_incomplete",
        "severity": "medium",
        "title": "Transformer hyperparameter tuning incomplete",
        "description": (
            "Additional mBERT learning-rate trials at 1e-5 and 3e-5 were historically executed (outputs unavailable in repo), "
            "and planned MuRIL/XLM-R tuning experiments must not receive fabricated scores."
        ),
    },
    {
        "id": "dev_set_only_metrics",
        "severity": "high",
        "title": "All reported results are development-set (3,000 samples) metrics",
        "description": (
            "All existing metrics come from SemEval-2020 SentiMix Hindi-English dev.csv (3,000 samples). "
            "The held-out test set (3,000 samples) remains untouched."
        ),
    },
    {
        "id": "session_clean_reference_separation",
        "severity": "low",
        "title": "Clean validation vs clean robustness-session references differ slightly",
        "description": (
            "Degradation and retention must be computed using each robustness experiment's own clean baseline "
            "(e.g., MuRIL 0.6377 vs clean validation 0.6381; XLM-R 0.6323 vs clean validation 0.6313)."
        ),
    },
    {
        "id": "noise_realization_asymmetry",
        "severity": "medium",
        "title": "Nominal severity differs across noise types",
        "description": (
            "Typographical noise applies per-character perturbation whereas transliteration applies per-word "
            "lexicon/digraph rules, resulting in different realized modification intensity at the same nominal severity."
        ),
    },
    {
        "id": "no_statistical_significance_claimed",
        "severity": "low",
        "title": "No formal statistical significance testing recorded",
        "description": (
            "Macro-F1 and Accuracy differences across models or noise severities should not be described as "
            "statistically significant without dedicated hypothesis tests (e.g., McNemar's test or bootstrap CIs)."
        ),
    },
    {
        "id": "missing_values_never_zero",
        "severity": "low",
        "title": "Missing metrics represented as null/unavailable, never zero",
        "description": (
            "Unavailable or missing experimental cells are represented explicitly as null with unavailable status."
        ),
    },
]

# Unverified historical context from project records (only exposed inside `historical_reference` with verified=False)
HISTORICAL_REFERENCE_CONTEXT: Dict[str, Any] = {
    "verified_in_repo": False,
    "note": (
        "Historical context recorded from prior project runs whose raw artifact files are not present in this repository checkout. "
        "Do not treat these as verified repository artifacts or live inference outputs."
    ),
    "clean_classical_tuned": {
        "model_id": "classical_tuned",
        "macro_f1": 0.6244,
        "accuracy": 0.6210,
        "weighted_f1": 0.6200,
        "evaluation_split": "dev",
    },
    "classical_tuning_summary": {
        "c_values": [0.05, 0.1, 0.5, 1, 2, 5, 10],
        "class_weights": [None, "balanced"],
        "total_configurations": 14,
        "original_c": 1.0,
        "best_recorded_c": 0.1,
        "best_recorded_class_weight": None,
        "baseline_macro_f1": 0.5915,
        "tuned_macro_f1": 0.6244,
        "absolute_improvement": 0.0329,
        "percentage_point_improvement": 3.29,
    },
    "mbert_robustness": {
        "clean_macro_f1": 0.6177,
        "typo": {0.05: 0.6052, 0.10: 0.5793, 0.15: 0.5656, 0.20: 0.5344},
        "transliteration": {0.05: 0.6160, 0.10: 0.6141, 0.15: 0.6119, 0.20: 0.6131},
    },
}


def safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None


def safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        if isinstance(val, float) and math.isnan(val):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def normalize_model_id(raw_name: Any) -> str:
    if raw_name is None:
        return "unknown"
    key = str(raw_name).strip().lower()
    if key in MODEL_SLUG_ALIASES:
        return MODEL_SLUG_ALIASES[key]
    for canon in ALLOWED_MODEL_IDS:
        if canon in key:
            return canon
    return key


def compute_degradation_metrics(
    clean_score: Optional[float],
    noisy_score: Optional[float],
) -> Dict[str, Optional[float]]:
    """
    Computes degradation and retention per Section 19:
    - absolute_degradation = clean - noisy
    - relative_degradation_pct = ((clean - noisy) / clean) * 100
    - retention_pct = (noisy / clean) * 100
    Never clips retention values > 100%. Returns None on invalid/zero denominators.
    """
    if clean_score is None or noisy_score is None:
        return {
            "absolute_degradation": None,
            "relative_degradation_pct": None,
            "retention_pct": None,
        }
    abs_deg = round(clean_score - noisy_score, 4)
    if clean_score == 0:
        return {
            "absolute_degradation": abs_deg,
            "relative_degradation_pct": None,
            "retention_pct": None,
        }
    rel_deg = round(((clean_score - noisy_score) / clean_score) * 100.0, 2)
    ret_pct = round((noisy_score / clean_score) * 100.0, 2)
    return {
        "absolute_degradation": abs_deg,
        "relative_degradation_pct": rel_deg,
        "retention_pct": ret_pct,
    }


class ResearchArtifactService:
    """Reads and caches verified research artifacts with honest missing-data handling."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._cache: Dict[str, Any] = {}

    def _read_json_safe(self, base_dir: Path, relative_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        target = base_dir / relative_path
        try:
            safe_path = ensure_within_directory(base_dir, target)
        except ValueError:
            return None, None
        if not safe_path.exists() or not safe_path.is_file():
            return None, None
        with open(safe_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rel_str = str(safe_path.relative_to(self.settings.repo_root)).replace("\\", "/")
        return data, rel_str

    def _read_csv_safe(self, base_dir: Path, relative_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        target = base_dir / relative_path
        try:
            safe_path = ensure_within_directory(base_dir, target)
        except ValueError:
            return None, None
        if not safe_path.exists() or not safe_path.is_file():
            return None, None
        df = pd.read_csv(safe_path)
        rel_str = str(safe_path.relative_to(self.settings.repo_root)).replace("\\", "/")
        return df, rel_str

    def get_confusion_matrix_image_path(self, model_id: str) -> Optional[Path]:
        if model_id not in ALLOWED_MODEL_IDS:
            return None
        val_dir = self.settings.results_dir / "validation"
        target = val_dir / f"{model_id}_confusion_matrix.png"
        try:
            safe_path = ensure_within_directory(val_dir, target)
        except ValueError:
            return None
        return safe_path if safe_path.exists() and safe_path.is_file() else None

    def get_clean_results(self) -> Dict[str, Any]:
        if "clean_results" in self._cache:
            return self._cache["clean_results"]

        val_dir = self.settings.results_dir / "validation"
        analysis_dir = self.settings.results_dir / "analysis"
        models_out: List[Dict[str, Any]] = []
        source_artifacts: List[str] = []
        warnings: List[str] = []

        # Also inspect analysis CSV if present
        analysis_df, analysis_src = self._read_csv_safe(analysis_dir, "clean_model_comparison.csv")
        if analysis_src:
            source_artifacts.append(analysis_src)

        for model_id in ALLOWED_MODEL_IDS:
            val_json, val_src = self._read_json_safe(val_dir, f"{model_id}_val_metrics.json")
            if val_json and val_src:
                source_artifacts.append(val_src)
                models_out.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "evaluation_split": val_json.get("evaluation_split", "dev"),
                        "is_final_test_evaluation": bool(val_json.get("is_final_test_evaluation", False)),
                        "macro_f1": safe_float(val_json.get("macro_f1")),
                        "accuracy": safe_float(val_json.get("accuracy")),
                        "weighted_f1": safe_float(val_json.get("weighted_f1")),
                        "sample_count": safe_int(val_json.get("sample_count")),
                        "timestamp": val_json.get("timestamp"),
                        "data_status": "verified_artifact",
                        "source_artifact": val_src,
                    }
                )
            else:
                warnings.append(
                    f"Clean validation artifact for '{model_id}' ({model_id}_val_metrics.json) was not found in results/validation/."
                )
                models_out.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "evaluation_split": "dev",
                        "is_final_test_evaluation": False,
                        "macro_f1": None,
                        "accuracy": None,
                        "weighted_f1": None,
                        "sample_count": None,
                        "timestamp": None,
                        "data_status": "unavailable_in_repo",
                        "source_artifact": None,
                    }
                )

        # If clean_validation_master.csv or clean_model_comparison.csv exists, enrich missing entries if verified there
        if analysis_df is not None and not analysis_df.empty and "model_id" in analysis_df.columns:
            pass  # Placeholder hook for future analysis CSVs if added

        payload = {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "partial_artifacts_available" if warnings else "verified_artifact",
            "source_artifacts": sorted(set(source_artifacts)),
            "data": models_out,
            "warnings": warnings,
            "historical_reference": {
                "verified_in_repo": False,
                "classical_tuned": HISTORICAL_REFERENCE_CONTEXT["clean_classical_tuned"],
                "note": HISTORICAL_REFERENCE_CONTEXT["note"],
            },
        }
        self._cache["clean_results"] = payload
        return payload

    def get_per_class_metrics(self) -> Dict[str, Any]:
        if "per_class" in self._cache:
            return self._cache["per_class"]

        val_dir = self.settings.results_dir / "validation"
        rows: List[Dict[str, Any]] = []
        source_artifacts: List[str] = []
        warnings: List[str] = []

        for model_id in ALLOWED_MODEL_IDS:
            val_json, val_src = self._read_json_safe(val_dir, f"{model_id}_val_metrics.json")
            if val_json and val_src:
                source_artifacts.append(val_src)
                per_class = val_json.get("per_class", {})
                for sentiment in ORDERED_LABELS:
                    cls_data = per_class.get(sentiment, {})
                    rows.append(
                        {
                            "model_id": model_id,
                            "model_name": MODEL_DISPLAY_NAMES[model_id],
                            "sentiment": sentiment,
                            "precision": safe_float(cls_data.get("precision")),
                            "recall": safe_float(cls_data.get("recall")),
                            "f1": safe_float(cls_data.get("f1")),
                            "support": safe_int(cls_data.get("support")),
                            "evaluation_split": val_json.get("evaluation_split", "dev"),
                            "data_status": "verified_artifact",
                            "source_artifact": val_src,
                        }
                    )
            else:
                warnings.append(f"Per-class validation metrics unavailable in repo for '{model_id}'.")

        payload = {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "partial_artifacts_available" if warnings else "verified_artifact",
            "source_artifacts": sorted(set(source_artifacts)),
            "data": rows,
            "warnings": warnings,
        }
        self._cache["per_class"] = payload
        return payload

    def get_confusion_matrices(self) -> Dict[str, Any]:
        if "confusion_matrices" in self._cache:
            return self._cache["confusion_matrices"]

        val_dir = self.settings.results_dir / "validation"
        matrices: List[Dict[str, Any]] = []
        source_artifacts: List[str] = []
        warnings: List[str] = []

        for model_id in ALLOWED_MODEL_IDS:
            val_json, val_src = self._read_json_safe(val_dir, f"{model_id}_val_metrics.json")
            img_path = self.get_confusion_matrix_image_path(model_id)
            img_rel = str(img_path.relative_to(self.settings.repo_root)).replace("\\", "/") if img_path else None

            if val_json and val_src and "confusion_matrix" in val_json:
                source_artifacts.append(val_src)
                if img_rel:
                    source_artifacts.append(img_rel)
                matrices.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "labels_order": val_json.get("labels_order", ORDERED_LABELS),
                        "confusion_matrix": val_json["confusion_matrix"],
                        "sample_count": safe_int(val_json.get("sample_count")),
                        "macro_f1": safe_float(val_json.get("macro_f1")),
                        "image_available": img_path is not None,
                        "image_endpoint": f"/research/confusion-matrices/{model_id}/image" if img_path else None,
                        "evaluation_split": val_json.get("evaluation_split", "dev"),
                        "data_status": "verified_artifact",
                        "source_artifact": val_src,
                    }
                )
            else:
                warnings.append(f"Confusion matrix unavailable in repo for '{model_id}'.")
                matrices.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "labels_order": ORDERED_LABELS,
                        "confusion_matrix": None,
                        "sample_count": None,
                        "macro_f1": None,
                        "image_available": False,
                        "image_endpoint": None,
                        "evaluation_split": "dev",
                        "data_status": "unavailable_in_repo",
                        "source_artifact": None,
                    }
                )

        payload = {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "partial_artifacts_available" if warnings else "verified_artifact",
            "source_artifacts": sorted(set(source_artifacts)),
            "data": matrices,
            "warnings": warnings,
        }
        self._cache["confusion_matrices"] = payload
        return payload

    def get_robustness_results(
        self,
        model_id_filter: Optional[str] = None,
        noise_type_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        if "robustness_all" not in self._cache:
            self._cache["robustness_all"] = self._build_robustness_results()

        cached = self._cache["robustness_all"]
        records = cached["data"]["records"]
        if model_id_filter:
            records = [r for r in records if r["model_id"] == model_id_filter]
        if noise_type_filter:
            records = [r for r in records if r["noise_type"] == noise_type_filter]

        return {
            "evaluation_split": cached["evaluation_split"],
            "is_final_test_evaluation": False,
            "data_status": cached["data_status"],
            "source_artifacts": cached["source_artifacts"],
            "data": {
                "records": records,
                "chart_series": self._build_chart_series(records),
                "model_availability": cached["data"]["model_availability"],
            },
            "warnings": cached["warnings"],
            "historical_reference": cached["historical_reference"],
        }

    def _build_robustness_results(self) -> Dict[str, Any]:
        rob_dir = self.settings.results_dir / "robustness"
        records: List[Dict[str, Any]] = []
        source_artifacts: List[str] = []
        warnings: List[str] = [
            "Degradation and retention are calculated using each robustness experiment's own clean session baseline.",
            "Retention values above 100% (e.g., XLM-R transliteration at 15% and 20%) are preserved without clipping.",
        ]
        availability: Dict[str, str] = {}

        for model_id in ALLOWED_MODEL_IDS:
            df, src = self._read_csv_safe(rob_dir, f"{model_id}_robustness_summary.csv")
            if df is None or src is None:
                availability[model_id] = "unavailable_in_repo"
                if model_id == "classical_tuned":
                    warnings.append(
                        "Classical Tuned robustness evaluation is unavailable. Do not attribute Classical Baseline robustness results to Classical Tuned."
                    )
                elif model_id == "mbert":
                    warnings.append(
                        "mBERT robustness summary CSV is absent from local results/robustness/; see historical_reference (unverified in repo)."
                    )
                else:
                    warnings.append(f"Robustness summary CSV missing for '{model_id}'.")
                continue

            source_artifacts.append(src)
            availability[model_id] = "verified_artifact"

            clean_rows = df[df["noise_type"] == "clean"]
            clean_macro_f1 = safe_float(clean_rows.iloc[0]["macro_f1"]) if not clean_rows.empty else None
            clean_acc = safe_float(clean_rows.iloc[0]["accuracy"]) if not clean_rows.empty else None

            for _, row in df.iterrows():
                ntype = str(row.get("noise_type", "")).strip().lower()
                sev = safe_float(row.get("severity"))
                noisy_f1 = safe_float(row.get("macro_f1"))
                noisy_acc = safe_float(row.get("accuracy"))

                f1_deg = compute_degradation_metrics(clean_macro_f1, noisy_f1)
                acc_deg = compute_degradation_metrics(clean_acc, noisy_acc)

                records.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "noise_type": ntype,
                        "severity": sev,
                        "severity_pct": str(row.get("severity_pct", f"{int((sev or 0) * 100)}%")),
                        "clean_macro_f1": clean_macro_f1,
                        "noisy_macro_f1": noisy_f1,
                        "absolute_degradation": f1_deg["absolute_degradation"],
                        "relative_degradation_pct": f1_deg["relative_degradation_pct"],
                        "retention_pct": f1_deg["retention_pct"],
                        "clean_accuracy": clean_acc,
                        "noisy_accuracy": noisy_acc,
                        "accuracy_absolute_degradation": acc_deg["absolute_degradation"],
                        "accuracy_retention_pct": acc_deg["retention_pct"],
                        "weighted_f1": safe_float(row.get("weighted_f1")),
                        "neg_f1": safe_float(row.get("neg_f1")),
                        "neu_f1": safe_float(row.get("neu_f1")),
                        "pos_f1": safe_float(row.get("pos_f1")),
                        "sample_count": safe_int(row.get("sample_count")),
                        "seed": safe_int(row.get("seed")),
                        "evaluation_split": "dev",
                        "experiment_status": "verified_artifact",
                        "source_artifact": src,
                    }
                )

        # Also check combined benchmark file provenance
        _, combined_src = self._read_csv_safe(rob_dir, "tier1_cross_model_robustness_benchmark.csv")
        if combined_src:
            source_artifacts.append(combined_src)

        return {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "partial_artifacts_available",
            "source_artifacts": sorted(set(source_artifacts)),
            "data": {
                "records": records,
                "model_availability": availability,
            },
            "warnings": warnings,
            "historical_reference": {
                "verified_in_repo": False,
                "mbert": HISTORICAL_REFERENCE_CONTEXT["mbert_robustness"],
                "note": HISTORICAL_REFERENCE_CONTEXT["note"],
            },
        }

    def _build_chart_series(self, records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Builds Recharts-friendly series grouped by noise_type (typo, transliteration)."""
        out: Dict[str, List[Dict[str, Any]]] = {"typo": [], "transliteration": []}
        for ntype in ("typo", "transliteration"):
            by_sev: Dict[float, Dict[str, Any]] = {}
            for rec in records:
                if rec["noise_type"] == "clean":
                    sev_key = 0.0
                    by_sev.setdefault(sev_key, {"severity": 0.0, "severity_label": "0% (Clean)"})
                    by_sev[sev_key][rec["model_id"]] = rec["clean_macro_f1"]
                elif rec["noise_type"] == ntype and rec["severity"] is not None:
                    sev_key = float(rec["severity"])
                    by_sev.setdefault(
                        sev_key,
                        {"severity": sev_key, "severity_label": rec["severity_pct"]},
                    )
                    by_sev[sev_key][rec["model_id"]] = rec["noisy_macro_f1"]
            out[ntype] = [by_sev[k] for k in sorted(by_sev.keys())]
        return out

    def get_hyperparameters(self) -> Dict[str, Any]:
        if "hyperparameters" in self._cache:
            return self._cache["hyperparameters"]

        cfg_dir = self.settings.configs_dir
        val_dir = self.settings.results_dir / "validation"
        items: List[Dict[str, Any]] = []
        source_artifacts: List[str] = []
        warnings: List[str] = []

        config_map = {
            "classical_baseline": "classical_baseline.json",
            "muril": "muril.json",
            "xlm_roberta": "xlm_roberta.json",
            "mbert": "mbert.json",
        }

        for model_id in ALLOWED_MODEL_IDS:
            cfg_data = None
            cfg_src = None
            if model_id in config_map:
                cfg_data, cfg_src = self._read_json_safe(cfg_dir, config_map[model_id])

            meta_data, meta_src = self._read_json_safe(val_dir, f"{model_id}_metadata.json")
            epoch_data, epoch_src = self._read_json_safe(val_dir, f"{model_id}_epoch_history.json")

            for s in (cfg_src, meta_src, epoch_src):
                if s:
                    source_artifacts.append(s)

            if cfg_data or meta_data:
                items.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "config": cfg_data or (meta_data.get("config") if meta_data else None),
                        "truncation_analysis": meta_data.get("truncation_analysis") if meta_data else None,
                        "epoch_history": epoch_data if epoch_data is not None else (meta_data.get("epoch_history") if meta_data else None),
                        "training_duration_seconds": (
                            meta_data.get("total_train_duration_seconds") or meta_data.get("fit_duration_seconds")
                            if meta_data
                            else None
                        ),
                        "data_status": "verified_artifact",
                        "source_artifacts": [s for s in (cfg_src, meta_src, epoch_src) if s],
                    }
                )
            else:
                warnings.append(f"Configuration/metadata files missing in repo for '{model_id}'.")
                items.append(
                    {
                        "model_id": model_id,
                        "model_name": MODEL_DISPLAY_NAMES[model_id],
                        "config": None,
                        "truncation_analysis": None,
                        "epoch_history": None,
                        "training_duration_seconds": None,
                        "data_status": "unavailable_in_repo",
                        "source_artifacts": [],
                    }
                )

        payload = {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "partial_artifacts_available" if warnings else "verified_artifact",
            "source_artifacts": sorted(set(source_artifacts)),
            "data": items,
            "warnings": warnings,
        }
        self._cache["hyperparameters"] = payload
        return payload

    def get_tuning_results(self) -> Dict[str, Any]:
        if "tuning" in self._cache:
            return self._cache["tuning"]

        tuning_dir = self.settings.results_dir / "tuning"
        classical_df, classical_src = self._read_csv_safe(tuning_dir, "classical_tuning_results.csv")
        trans_df, trans_src = self._read_csv_safe(tuning_dir, "transformer_tuning_results.csv")

        source_artifacts: List[str] = []
        warnings: List[str] = []

        classical_rows = None
        if classical_df is not None and classical_src:
            source_artifacts.append(classical_src)
            classical_rows = classical_df.where(pd.notnull(classical_df), None).to_dict(orient="records")
        else:
            warnings.append(
                "results/tuning/classical_tuning_results.csv is not present in this repository checkout."
            )

        trans_rows = None
        if trans_df is not None and trans_src:
            source_artifacts.append(trans_src)
            trans_rows = trans_df.where(pd.notnull(trans_df), None).to_dict(orient="records")
        else:
            warnings.append(
                "results/tuning/transformer_tuning_results.csv is not present in this repository checkout. "
                "Note: mBERT LR trials (1e-5, 3e-5) were historically run without saved repo outputs; planned transformer tuning must not use fabricated scores."
            )

        status = "verified_artifact" if (classical_rows and trans_rows) else (
            "partial_artifacts_available" if (classical_rows or trans_rows) else "unavailable_in_repo"
        )

        payload = {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": status,
            "source_artifacts": source_artifacts,
            "data": {
                "classical_tuning": classical_rows,
                "transformer_tuning": trans_rows,
            },
            "warnings": warnings,
            "historical_reference": {
                "verified_in_repo": False,
                "classical_tuning": HISTORICAL_REFERENCE_CONTEXT["classical_tuning_summary"],
                "mbert_trials_note": (
                    "Additional mBERT learning-rate trials at 1e-5 and 3e-5 were historically executed, "
                    "but saved artifacts are unavailable in this repository."
                ),
                "note": HISTORICAL_REFERENCE_CONTEXT["note"],
            },
        }
        self._cache["tuning"] = payload
        return payload

    def get_limitations(self) -> Dict[str, Any]:
        return {
            "evaluation_split": "dev",
            "is_final_test_evaluation": False,
            "data_status": "verified_policy",
            "source_artifacts": [],
            "data": CRITICAL_LIMITATIONS,
            "warnings": [],
        }

    def get_overview(self) -> Dict[str, Any]:
        clean = self.get_clean_results()
        rob = self.get_robustness_results()
        tuning = self.get_tuning_results()

        return {
            "project_title": "NLP_Noise_Robustness",
            "research_title": "Evaluating the Robustness of NLP Models to Linguistic Noise in Hindi-English Code-Mixed Text",
            "dataset": {
                "name": "SemEval-2020 Task 9 SentiMix Hindi-English",
                "splits": {
                    "train": 14000,
                    "dev": 3000,
                    "test": 3000,
                },
                "evaluated_split": "dev",
                "test_split_untouched": True,
                "random_seed": 42,
            },
            "canonical_label_mapping": {str(k): v for k, v in CANONICAL_ID2LABEL.items()},
            "models_summary": clean["data"],
            "artifacts_inventory": {
                "clean_validation_status": clean["data_status"],
                "robustness_status": rob["data_status"],
                "robustness_model_availability": rob["data"]["model_availability"],
                "tuning_status": tuning["data_status"],
            },
            "warnings": sorted(set(clean["warnings"] + rob["warnings"] + tuning["warnings"])),
        }
