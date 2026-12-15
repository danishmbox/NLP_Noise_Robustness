"""
Noise Generation Adapter Service.
Reuses the existing research implementation from src/noise/engine.py
(TypoGenerator and TransliterationGenerator) without duplicating noise algorithms.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import REPO_ROOT
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Ensure repository root is importable for `from src.noise.engine import NoiseEngine`
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.noise.engine import NoiseEngine  # type: ignore
    _NOISE_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - defensive fallback if src missing
    NoiseEngine = None  # type: ignore
    _NOISE_IMPORT_ERROR = str(exc)


class NoiseEngineUnavailableError(RuntimeError):
    """Raised when the research noise module cannot be imported or initialized."""


class NoiseService:
    """Adapter around src.noise.engine.NoiseEngine."""

    def __init__(self) -> None:
        self.available = NoiseEngine is not None
        self.import_error = _NOISE_IMPORT_ERROR

    def compute_perturbation_stats(self, original_text: str, noisy_text: str) -> Dict[str, Any]:
        orig_words = original_text.split(" ") if original_text else []
        noisy_words = noisy_text.split(" ") if noisy_text else []

        paired_len = min(len(orig_words), len(noisy_words))
        changed_words = sum(1 for i in range(paired_len) if orig_words[i] != noisy_words[i])
        changed_words += abs(len(orig_words) - len(noisy_words))
        total_words = max(len(orig_words), 1)

        # Character-level positional difference + length delta (lightweight realized diff proxy)
        min_chars = min(len(original_text), len(noisy_text))
        char_diffs = sum(1 for i in range(min_chars) if original_text[i] != noisy_text[i])
        char_diffs += abs(len(original_text) - len(noisy_text))

        return {
            "text_changed": original_text != noisy_text,
            "original_char_count": len(original_text),
            "noisy_char_count": len(noisy_text),
            "original_word_count": len(orig_words),
            "noisy_word_count": len(noisy_words),
            "changed_word_count": changed_words,
            "realized_word_modification_ratio": round(changed_words / total_words, 4) if orig_words else 0.0,
            "realized_char_diff_count": char_diffs,
            "realized_char_diff_ratio": round(char_diffs / max(len(original_text), 1), 4),
        }

    def generate_noisy_text(
        self,
        text: str,
        noise_type: str,
        severity: float,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if not self.available or NoiseEngine is None:
            raise NoiseEngineUnavailableError(
                f"Research noise engine is unavailable: {self.import_error or 'module not found'}"
            )

        engine = NoiseEngine(seed=seed)
        noisy_text = engine.perturb_text(text=text, noise_type=noise_type, severity=severity)
        stats = self.compute_perturbation_stats(text, noisy_text)

        if noise_type == "typo":
            severity_desc = (
                "Typographical severity controls per-character QWERTY perturbation probability; "
                "realized modification depends on alphabetic characters and random draws."
            )
        else:
            severity_desc = (
                "Transliteration severity controls per-word lexicon/digraph rule probability; "
                "short sentences without matching Hinglish tokens may remain unchanged."
            )

        return {
            "status": "generated",
            "original_text": text,
            "noisy_text": noisy_text,
            "noise_type": noise_type,
            "requested_severity": severity,
            "seed": seed,
            "text_changed": stats["text_changed"],
            "perturbation_stats": stats,
            "note": severity_desc,
        }
