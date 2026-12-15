"""Unit and integration smoke tests for Hinglish Sentiment Analysis app."""

import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.app_core.analytics import confusion_matrix_to_dataframe, load_research_analytics
from src.app_core.classical_inference import (
    ClassicalModelError,
    load_classical_model,
    predict_classical,
)
from src.app_core.config import ID2LABEL
from src.app_core.transformer_inference import (
    list_all_transformer_statuses,
    load_transformer_pipeline,
)
from src.noise.engine import NoiseEngine


class TestHinglishSentimentApp(unittest.TestCase):
    """Verifies classical inference, label mapping, noise engine, analytics, and transformer gating."""

    def test_classical_models_load_and_predict(self):
        test_inputs = [
            "Bhai ye movie ekdum mast thi, acting aur music dono zabardast hai!",
            "Bakwas service hai bilkul, paisa aur time dono barbaad ho gaya.",
            "Kal office se 6 baje nikal ke market jaana hai groceries lene.",
        ]

        for key in ("classical_baseline", "classical_tuned"):
            loaded = load_classical_model(key)
            self.assertEqual(loaded.ordered_display_classes, ["Negative", "Neutral", "Positive"])

            for text in test_inputs:
                res = predict_classical(loaded, text)
                self.assertIn(res.predicted_id, ID2LABEL)
                self.assertEqual(res.predicted_label, ID2LABEL[res.predicted_id])
                self.assertIsNotNone(res.decision_scores)
                self.assertEqual(set(res.decision_scores.keys()), {"Negative", "Neutral", "Positive"})

    def test_empty_input_rejected(self):
        loaded = load_classical_model("classical_tuned")
        for blank in ("", "   ", "\n\t"):
            with self.assertRaises(ValueError):
                predict_classical(loaded, blank)

    def test_unknown_model_key_error(self):
        with self.assertRaises(ClassicalModelError):
            load_classical_model("nonexistent_model")

    def test_noise_engine_and_prediction_comparison(self):
        engine = NoiseEngine(seed=42)
        sample = "Bhai ye movie bahut acchi thi lekin ending thodi slow lagi."
        for n_type in ("typo", "transliteration"):
            for sev in (0.05, 0.10, 0.15, 0.20):
                noisy = engine.perturb_text(sample, noise_type=n_type, severity=sev)
                self.assertIsInstance(noisy, str)
                self.assertTrue(len(noisy) > 0)

    def test_research_analytics_bundle_loads(self):
        bundle = load_research_analytics()
        self.assertEqual(len(bundle.clean_comparison), 5)
        self.assertEqual(len(bundle.per_class_metrics), 15)
        self.assertEqual(len(bundle.verified_robustness), 27)
        self.assertEqual(len(bundle.full_robustness_with_historical), 36)
        self.assertEqual(len(bundle.classical_tuning_results), 14)

        cm = bundle.clean_validation_details["MuRIL"]["confusion_matrix"]
        labels = bundle.clean_validation_details["MuRIL"]["labels_order"]
        cm_df = confusion_matrix_to_dataframe(cm, labels)
        self.assertEqual(len(cm_df), 9)
        self.assertEqual(int(cm_df["Count"].sum()), 3000)

    def test_transformers_reported_unavailable_without_checkpoints(self):
        statuses = list_all_transformer_statuses()
        self.assertEqual(len(statuses), 3)
        for st_info in statuses:
            self.assertFalse(st_info.available)
            with self.assertRaises(RuntimeError):
                load_transformer_pipeline(st_info.key)


if __name__ == "__main__":
    unittest.main()
