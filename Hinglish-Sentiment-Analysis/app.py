"""
Hinglish Sentiment Analysis & Noise Robustness Research Application.

Main Streamlit entrypoint providing:
1. Live Hinglish sentiment prediction (Classical LinearSVC baseline & tuned C=0.1)
2. Interactive typographical & transliteration noise robustness testing
3. Verified research analytics dashboard (dev split metrics & provenance)
4. Model availability & transformer checkpoint readiness inspection
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.app_core.analytics import ResearchAnalyticsBundle, load_research_analytics
from src.app_core.classical_inference import LoadedClassicalModel, load_classical_model
from src.app_core.config import CLASSICAL_MODELS
from src.app_core.ui_sections import (
    render_dashboard_tab,
    render_model_readiness_tab,
    render_noise_testing_tab,
    render_prediction_tab,
)


st.set_page_config(
    page_title="Hinglish Sentiment & Noise Robustness",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading classical sentiment pipelines...")
def get_classical_models() -> Tuple[Dict[str, LoadedClassicalModel], Dict[str, str]]:
    loaded: Dict[str, LoadedClassicalModel] = {}
    errors: Dict[str, str] = {}
    for key in CLASSICAL_MODELS:
        try:
            loaded[key] = load_classical_model(key)
        except Exception as exc:
            errors[key] = str(exc)
    return loaded, errors


@st.cache_data(show_spinner="Loading research benchmark results...")
def get_analytics_bundle() -> ResearchAnalyticsBundle:
    return load_research_analytics()


def main() -> None:
    st.title("Hinglish Sentiment Analysis & Noise Robustness Explorer")
    st.caption(
        "SemEval-2020 Task 9 (SentiMix Hindi-English) | Canonical Labels: `0 = Negative`, `1 = Neutral`, `2 = Positive`"
    )

    loaded_models, load_errors = get_classical_models()

    with st.sidebar:
        st.header("Active Runtime Status")
        st.markdown("**Classical Models (Local Joblib)**")
        for key, spec in CLASSICAL_MODELS.items():
            if key in loaded_models:
                st.success(f"Ready: {spec.display_name}")
            else:
                st.error(f"Error: {spec.display_name}")

        st.markdown("**Transformer Models**")
        st.warning("MuRIL, XLM-RoBERTa, mBERT: Checkpoints not available locally (pending Drive/HF transfer).")

        st.divider()
        st.caption(
            "Evaluation scope: `dev.csv` (N=3,000) only. "
            "LinearSVC outputs raw decision margins, not calibrated probabilities."
        )

    tab_predict, tab_noise, tab_dashboard, tab_status = st.tabs(
        [
            "Sentiment Prediction",
            "Noise Robustness Testing",
            "Research Dashboard",
            "Model Readiness",
        ]
    )

    with tab_predict:
        render_prediction_tab(loaded_models, load_errors)

    with tab_noise:
        render_noise_testing_tab(loaded_models)

    with tab_dashboard:
        try:
            bundle = get_analytics_bundle()
            render_dashboard_tab(bundle)
        except Exception as exc:
            st.error(f"Failed to load research analytics artifacts: {exc}")

    with tab_status:
        render_model_readiness_tab(loaded_models, load_errors)


if __name__ == "__main__":
    main()
