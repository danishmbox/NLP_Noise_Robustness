"""
Streamlit UI rendering helpers for Prediction, Noise Testing, Research Dashboard,
and Model Readiness tabs.
"""

from typing import Dict
import altair as alt
import pandas as pd
import streamlit as st

from src.app_core.analytics import (
    ResearchAnalyticsBundle,
    confusion_matrix_to_dataframe,
)
from src.app_core.classical_inference import (
    LoadedClassicalModel,
    PredictionResult,
    predict_classical,
)
from src.app_core.config import (
    CLASSICAL_MODELS,
    HF_REPO_URL,
    SAMPLE_HINGLISH_TEXTS,
    TRANSFORMER_MODELS,
)
from src.app_core.transformer_inference import (
    check_hf_repo_access,
    list_all_transformer_statuses,
)
from src.noise.engine import NoiseEngine


SENTIMENT_BADGE_COLORS = {
    "Negative": "#dc2626",
    "Neutral": "#d97706",
    "Positive": "#16a34a",
}


def _render_prediction_card(result: PredictionResult, title: str = "Prediction Result") -> None:
    """Displays predicted sentiment, canonical ID, model name, and raw LinearSVC margins."""
    color = SENTIMENT_BADGE_COLORS.get(result.predicted_label, "#2563eb")
    st.markdown(f"#### {title}")
    st.markdown(
        f"""
        <div style="padding: 0.9rem 1.1rem; border-radius: 0.6rem; border-left: 6px solid {color}; background-color: rgba(128,128,128,0.08);">
            <div style="font-size: 0.85rem; opacity: 0.8;">Model: <strong>{result.model_name}</strong></div>
            <div style="font-size: 1.45rem; font-weight: 700; color: {color}; margin-top: 0.25rem;">
                {result.predicted_label} (Class ID: {result.predicted_id})
            </div>
            <div style="font-size: 0.8rem; opacity: 0.8; margin-top: 0.25rem;">
                Verified pipeline classes: <code>{result.verified_classes}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.decision_scores is not None:
        st.caption(f"Scores below are **{result.score_type_label}**.")
        score_df = pd.DataFrame(
            [
                {
                    "Class": cls_name,
                    "LinearSVC Decision Margin": score,
                }
                for cls_name, score in result.decision_scores.items()
            ]
        )
        col1, col2 = st.columns([1.2, 1.8])
        with col1:
            st.dataframe(score_df, hide_index=True, width="stretch")
        with col2:
            chart = (
                alt.Chart(score_df)
                .mark_bar()
                .encode(
                    x=alt.X("LinearSVC Decision Margin:Q", title="Raw SVM Margin (Higher = Stronger)"),
                    y=alt.Y("Class:N", sort=["Negative", "Neutral", "Positive"], title=None),
                    color=alt.Color(
                        "Class:N",
                        scale=alt.Scale(
                            domain=["Negative", "Neutral", "Positive"],
                            range=["#dc2626", "#d97706", "#16a34a"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Class", "LinearSVC Decision Margin"],
                )
                .properties(height=150)
            )
            st.altair_chart(chart, width="stretch")
    else:
        st.info("LinearSVC decision scores were unavailable for this prediction.")


def render_prediction_tab(
    loaded_models: Dict[str, LoadedClassicalModel],
    load_errors: Dict[str, str],
) -> None:
    """Phase 1: Hinglish sentiment prediction tab."""
    st.subheader("Hinglish Text Sentiment Prediction")
    st.write(
        "Classify Hindi-English code-mixed text into **0 = Negative**, **1 = Neutral**, "
        "or **2 = Positive** using the locally available classical TF-IDF + LinearSVC pipelines."
    )

    if not loaded_models:
        st.error(
            "No classical models could be loaded. Check the **Model Readiness** tab for details."
        )
        for key, err in load_errors.items():
            st.error(f"{key}: {err}")
        return

    available_keys = list(loaded_models.keys())
    col_model, col_sample = st.columns([1.3, 1.7])

    with col_model:
        selected_key = st.selectbox(
            "Select Available Model",
            options=available_keys,
            index=available_keys.index("classical_tuned") if "classical_tuned" in available_keys else 0,
            format_func=lambda k: loaded_models[k].display_name,
            key="pred_model_select",
        )
        spec = CLASSICAL_MODELS[selected_key]
        st.caption(
            f"{spec.hyperparams_summary} | Dev Macro-F1: `{spec.clean_dev_macro_f1:.4f}`"
        )

    with col_sample:
        sample_choice = st.selectbox(
            "Load Example Hinglish Sentence (Optional)",
            options=["(Custom input)"] + list(SAMPLE_HINGLISH_TEXTS.keys()),
            key="pred_sample_select",
        )

    default_text = "" if sample_choice == "(Custom input)" else SAMPLE_HINGLISH_TEXTS[sample_choice]
    user_text = st.text_area(
        "Enter Hinglish / Hindi-English Text",
        value=default_text,
        height=110,
        placeholder="e.g., Bhai ye movie ekdum mast thi, maza aa gaya!",
        key="pred_text_input",
    )

    if st.button("Predict Sentiment", type="primary", key="pred_submit_btn"):
        if not user_text or not user_text.strip():
            st.warning("Input text is empty. Please enter a Hinglish sentence to classify.")
            return

        try:
            result = predict_classical(loaded_models[selected_key], user_text)
            _render_prediction_card(result)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

    with st.expander("Transformer Models (Currently Unavailable Locally)"):
        st.info(
            "MuRIL, XLM-RoBERTa, and mBERT fine-tuned checkpoints reside in Google Drive and are not "
            "available locally or via unauthenticated Hugging Face Hub access. Base pretrained models "
            "are intentionally not substituted. See **Model Readiness** for exact missing files."
        )


def render_noise_testing_tab(loaded_models: Dict[str, LoadedClassicalModel]) -> None:
    """Phase 2: Interactive noise injection & before/after prediction comparison."""
    st.subheader("Interactive Noise Robustness Testing")
    st.write(
        "Perturb Hinglish text using the research `NoiseEngine` (`TypoGenerator` / "
        "`TransliterationGenerator`) and compare model predictions on clean vs. noisy inputs."
    )

    if not loaded_models:
        st.error("No classical models loaded. Cannot run noise comparison.")
        return

    available_keys = list(loaded_models.keys())
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.0, 0.8])

    with c1:
        selected_key = st.selectbox(
            "Model",
            options=available_keys,
            index=available_keys.index("classical_tuned") if "classical_tuned" in available_keys else 0,
            format_func=lambda k: loaded_models[k].display_name,
            key="noise_model_select",
        )
    with c2:
        noise_type = st.selectbox(
            "Noise Type",
            options=["typo", "transliteration"],
            format_func=lambda x: "Typographical (QWERTY)" if x == "typo" else "Hinglish Transliteration",
            key="noise_type_select",
        )
    with c3:
        severity = st.select_slider(
            "Severity",
            options=[0.05, 0.10, 0.15, 0.20],
            value=0.10,
            format_func=lambda v: f"{int(v * 100)}%",
            key="noise_severity_slider",
        )
    with c4:
        seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="noise_seed")

    sample_choice = st.selectbox(
        "Load Example Hinglish Sentence (Optional)",
        options=["(Custom input)"] + list(SAMPLE_HINGLISH_TEXTS.keys()),
        key="noise_sample_select",
    )
    default_text = (
        "Bhai ye movie bahut acchi thi lekin ending thodi slow lagi."
        if sample_choice == "(Custom input)"
        else SAMPLE_HINGLISH_TEXTS[sample_choice]
    )

    input_text = st.text_area(
        "Original Hinglish Text",
        value=default_text,
        height=100,
        key="noise_text_input",
    )

    if st.button("Apply Noise & Compare Predictions", type="primary", key="noise_run_btn"):
        if not input_text or not input_text.strip():
            st.warning("Input text is empty. Please enter Hinglish text before applying noise.")
            return

        engine = NoiseEngine(seed=int(seed))
        perturbed_text = engine.perturb_text(input_text.strip(), noise_type=noise_type, severity=float(severity))

        col_orig, col_pert = st.columns(2)
        with col_orig:
            st.markdown("**Original Text**")
            st.code(input_text.strip(), language=None)
        with col_pert:
            st.markdown(f"**Perturbed Text ({noise_type}, {int(severity * 100)}%)**")
            st.code(perturbed_text, language=None)

        if perturbed_text == input_text.strip():
            st.info(
                "Note: At this severity/seed, no tokens matched a perturbation rule (text unchanged). "
                "Try increasing severity or changing the seed."
            )

        try:
            model = loaded_models[selected_key]
            orig_res = predict_classical(model, input_text.strip())
            pert_res = predict_classical(model, perturbed_text)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
            return

        if orig_res.predicted_label == pert_res.predicted_label:
            st.success(
                f"Prediction remained consistent under {int(severity * 100)}% {noise_type} noise: "
                f"**{orig_res.predicted_label}**"
            )
        else:
            st.warning(
                f"Prediction flipped under {int(severity * 100)}% {noise_type} noise: "
                f"**{orig_res.predicted_label}** -> **{pert_res.predicted_label}**"
            )

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            _render_prediction_card(orig_res, title="Original Text Prediction")
        with res_col2:
            _render_prediction_card(pert_res, title="Perturbed Text Prediction")


def render_dashboard_tab(bundle: ResearchAnalyticsBundle) -> None:
    """Phase 3: Research dashboard grounded strictly in verified CSV/JSON artifacts."""
    st.subheader("Research Analytics Dashboard (SemEval-2020 SentiMix Hindi-English)")

    st.info(
        "**Data Provenance & Scope:**\n"
        "- All metrics reported below are strictly from the **development split (`dev.csv`, N = 3,000)**. "
        "The held-out test set (`test.csv`) was never evaluated.\n"
        "- **Tuned LinearSVC (C=0.1)** has clean development validation/tuning metrics only — **no robustness evaluation exists**.\n"
        "- **mBERT** has verified clean validation metrics on disk, but its noisy robustness numbers are "
        "**unverified historical references** without on-disk prediction/summary files or noisy accuracy values."
    )

    # 1. Clean Model Comparison
    st.markdown("### 1. Clean Development Set Comparison (N = 3,000)")
    clean_df = bundle.clean_comparison.copy()
    display_cols = [
        "model_name",
        "architecture",
        "macro_f1",
        "accuracy",
        "weighted_f1",
        "negative_f1",
        "neutral_f1",
        "positive_f1",
        "experiment_status",
    ]
    st.dataframe(clean_df[display_cols], hide_index=True, width="stretch")

    melted_clean = clean_df.melt(
        id_vars=["model_name"],
        value_vars=["macro_f1", "accuracy", "weighted_f1"],
        var_name="Metric",
        value_name="Score",
    )
    melted_clean["Metric"] = melted_clean["Metric"].map(
        {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "weighted_f1": "Weighted-F1"}
    )
    clean_chart = (
        alt.Chart(melted_clean)
        .mark_bar()
        .encode(
            x=alt.X("model_name:N", sort=None, title="Model Variant"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.5, 0.7]), title="Dev Score"),
            color=alt.Color("Metric:N", title="Metric"),
            xOffset="Metric:N",
            tooltip=["model_name", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=320)
    )
    st.altair_chart(clean_chart, width="stretch")

    # 2. Per-Class F1 Comparison
    st.markdown("### 2. Per-Class F1 Breakdown (Negative / Neutral / Positive)")
    pc_df = bundle.per_class_metrics.copy()
    pc_chart = (
        alt.Chart(pc_df)
        .mark_bar()
        .encode(
            x=alt.X("model_name:N", sort=None, title="Model Variant"),
            y=alt.Y("f1_score:Q", scale=alt.Scale(domain=[0.45, 0.75]), title="Per-Class F1"),
            color=alt.Color(
                "class_label:N",
                scale=alt.Scale(
                    domain=["negative", "neutral", "positive"],
                    range=["#dc2626", "#d97706", "#16a34a"],
                ),
                title="Class",
            ),
            xOffset="class_label:N",
            tooltip=[
                "model_name",
                "class_label",
                alt.Tooltip("precision:Q", format=".4f"),
                alt.Tooltip("recall:Q", format=".4f"),
                alt.Tooltip("f1_score:Q", format=".4f"),
                "support",
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(pc_chart, width="stretch")
    st.dataframe(pc_df, hide_index=True, width="stretch")

    # 3. Confusion Matrices
    st.markdown("### 3. Confusion Matrices (Dev Split, N = 3,000)")
    cm_mode = st.radio(
        "Evaluation Condition",
        options=["Clean Validation (Stage 1)", "Robustness Conditions (Stage 2)"],
        horizontal=True,
        key="cm_mode_radio",
    )

    if cm_mode == "Clean Validation (Stage 1)":
        cm_model = st.selectbox(
            "Select Model",
            options=list(bundle.clean_validation_details.keys()),
            key="cm_clean_model",
        )
        metrics_payload = bundle.clean_validation_details[cm_model]
        st.caption(
            f"Macro-F1: `{metrics_payload['macro_f1']:.4f}` | "
            f"Accuracy: `{metrics_payload['accuracy']:.4f}` | "
            f"Weighted-F1: `{metrics_payload['weighted_f1']:.4f}` | "
            "Note: Tuned LinearSVC (C=0.1) full 3×3 matrix is not stored in a separate JSON; "
            "its per-class `[true_vs_pred]` rows are in `per_class_metrics.csv` above."
        )
        cm_df = confusion_matrix_to_dataframe(
            metrics_payload["confusion_matrix"], metrics_payload["labels_order"]
        )
    else:
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            rob_model = st.selectbox(
                "Verified Model",
                options=list(bundle.robustness_details.keys()),
                key="cm_rob_model",
            )
        with col_r2:
            rob_noise = st.selectbox(
                "Condition",
                options=["clean", "typo", "transliteration"],
                key="cm_rob_noise",
            )
        experiments = bundle.robustness_details[rob_model]["experiments"]
        if rob_noise == "clean":
            metrics_payload = experiments["clean"]
        else:
            with col_r3:
                rob_sev = st.selectbox("Severity", options=["5%", "10%", "15%", "20%"], key="cm_rob_sev")
            metrics_payload = experiments[rob_noise][rob_sev]

        st.caption(
            f"Macro-F1: `{metrics_payload['macro_f1']:.4f}` | "
            f"Accuracy: `{metrics_payload['accuracy']:.4f}` | "
            f"Weighted-F1: `{metrics_payload['weighted_f1']:.4f}`"
        )
        cm_df = confusion_matrix_to_dataframe(
            metrics_payload["confusion_matrix"], metrics_payload["labels_order"]
        )

    heatmap = (
        alt.Chart(cm_df)
        .mark_rect()
        .encode(
            x=alt.X("Predicted Sentiment:N", sort=["Negative", "Neutral", "Positive"]),
            y=alt.Y("True Sentiment:N", sort=["Negative", "Neutral", "Positive"]),
            color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
            tooltip=["True Sentiment", "Predicted Sentiment", "Count"],
        )
        .properties(width=360, height=300)
    )
    text_layer = heatmap.mark_text(baseline="middle", fontSize=14, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Count > 450, alt.value("white"), alt.value("black")),
    )
    st.altair_chart(heatmap + text_layer, width="content")

    # 4 & 5. Typographical and Transliteration Robustness
    st.markdown("### 4. Noise Robustness: Typographical vs. Hinglish Transliteration")
    st.caption(
        "Verified on-disk robustness data covers **Classical Baseline (C=1.0)**, **MuRIL**, and "
        "**XLM-RoBERTa** on identical pre-generated noisy dev splits. Tuned LinearSVC (C=0.1) has "
        "no robustness evaluation."
    )

    rob_df = bundle.verified_robustness.copy()
    rob_df["severity_num"] = (rob_df["severity"] * 100).astype(int)

    for noise_key, section_title in [
        ("typo", "Typographical Noise (QWERTY) — Verified 3 Models"),
        ("transliteration", "Hinglish Transliteration Noise — Verified 3 Models"),
    ]:
        st.markdown(f"#### {section_title}")
        clean_rows = rob_df[rob_df["noise_type"] == "clean"].copy()
        noisy_rows = rob_df[rob_df["noise_type"] == noise_key].copy()
        plot_df = pd.concat([clean_rows, noisy_rows], ignore_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            f1_chart = (
                alt.Chart(plot_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("severity_num:Q", title="Noise Severity (%)", axis=alt.Axis(values=[0, 5, 10, 15, 20])),
                    y=alt.Y("macro_f1:Q", scale=alt.Scale(domain=[0.50, 0.66]), title="Macro-F1"),
                    color=alt.Color("model_name:N", title="Model"),
                    tooltip=["model_name", "severity_pct", alt.Tooltip("macro_f1:Q", format=".4f"), "retention_pct"],
                )
                .properties(height=270, title="Macro-F1 vs. Severity")
            )
            st.altair_chart(f1_chart, width="stretch")

        with c_right:
            ret_chart = (
                alt.Chart(plot_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("severity_num:Q", title="Noise Severity (%)", axis=alt.Axis(values=[0, 5, 10, 15, 20])),
                    y=alt.Y("retention_pct:Q", scale=alt.Scale(domain=[80, 102]), title="Macro-F1 Retention (%)"),
                    color=alt.Color("model_name:N", title="Model"),
                    tooltip=["model_name", "severity_pct", alt.Tooltip("retention_pct:Q", format=".2f"), alt.Tooltip("accuracy:Q", format=".4f")],
                )
                .properties(height=270, title="Performance Retention (%)")
            )
            st.altair_chart(ret_chart, width="stretch")

        st.dataframe(
            plot_df[
                [
                    "model_name",
                    "severity_pct",
                    "macro_f1",
                    "delta_macro_f1",
                    "retention_pct",
                    "accuracy",
                    "weighted_f1",
                ]
            ],
            hide_index=True,
            width="stretch",
        )

    with st.expander("Historical Reference Table (Includes Unverified mBERT Noise Rows)"):
        st.warning(
            "mBERT noisy rows in `noise_robustness_comparison.csv` are **historical reference values** "
            "with no local on-disk noisy evaluation files and **missing noisy accuracy values** (shown as blank/NaN)."
        )
        mbert_rows = bundle.full_robustness_with_historical[
            bundle.full_robustness_with_historical["model_slug"] == "mbert"
        ]
        st.dataframe(mbert_rows, hide_index=True, width="stretch")

    # 6. Classical Hyperparameter Tuning
    st.markdown("### 5. Classical LinearSVC Hyperparameter Tuning (14 Trials on Dev Set)")
    tuning_df = bundle.classical_tuning_results.copy()
    best_cfg = bundle.classical_tuning_summary["best_configuration"]
    st.success(
        f"**Grid Search Winner:** `C = {best_cfg['c']}`, `class_weight = {best_cfg['class_weight']}` -> "
        f"Macro-F1 **{best_cfg['macro_f1']:.4f}** (`+{best_cfg['delta_macro_f1_vs_baseline']:.4f}` over C=1.0 baseline), "
        f"Accuracy **{best_cfg['accuracy']:.4f}**, Weighted-F1 **{best_cfg['weighted_f1']:.4f}**."
    )

    tuning_chart = (
        alt.Chart(tuning_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("c:Q", scale=alt.Scale(type="log"), title="Regularization C (log scale)"),
            y=alt.Y("macro_f1:Q", scale=alt.Scale(domain=[0.55, 0.64]), title="Dev Macro-F1"),
            color=alt.Color("class_weight:N", title="class_weight"),
            tooltip=[
                "trial_id",
                "c",
                "class_weight",
                alt.Tooltip("macro_f1:Q", format=".4f"),
                alt.Tooltip("accuracy:Q", format=".4f"),
                alt.Tooltip("weighted_f1:Q", format=".4f"),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(tuning_chart, width="stretch")
    st.dataframe(tuning_df, hide_index=True, width="stretch")

    # 7. Transformer Epoch Histories
    with st.expander("Transformer Training Epoch Histories (Colab Stage 1 Validation)"):
        for model_name, hist_df in bundle.epoch_histories.items():
            st.markdown(f"**{model_name}**")
            st.dataframe(hist_df, hide_index=True, width="stretch")


def render_model_readiness_tab(
    loaded_models: Dict[str, LoadedClassicalModel],
    load_errors: Dict[str, str],
) -> None:
    """Phase 4: Transparent classical & transformer checkpoint readiness inventory."""
    st.subheader("Model Availability & Transformer Integration Status")

    st.markdown("### 1. Classical Models (Local `.joblib` Pipelines)")
    classical_rows = []
    for key, spec in CLASSICAL_MODELS.items():
        if key in loaded_models:
            lm = loaded_models[key]
            classical_rows.append(
                {
                    "Model": lm.display_name,
                    "Status": "Ready (Loaded & Verified)",
                    "Artifact": str(lm.artifact_path.name),
                    "Size (MB)": lm.artifact_size_mb,
                    "Verified Classes": ", ".join(str(c) for c in lm.raw_classes),
                    "Dev Macro-F1": spec.clean_dev_macro_f1,
                }
            )
        else:
            classical_rows.append(
                {
                    "Model": spec.display_name,
                    "Status": f"Load Failed: {load_errors.get(key, 'Unknown error')}",
                    "Artifact": spec.artifact_filename,
                    "Size (MB)": None,
                    "Verified Classes": "N/A",
                    "Dev Macro-F1": spec.clean_dev_macro_f1,
                }
            )
    st.dataframe(pd.DataFrame(classical_rows), hide_index=True, width="stretch")

    st.markdown("### 2. Fine-Tuned Transformer Models (Pending Checkpoint Transfer)")
    st.warning(
        "MuRIL, XLM-RoBERTa, and mBERT fine-tuned checkpoints are stored in Google Drive and are "
        "**not present locally** on Windows. Base pretrained Hugging Face models are **never substituted**."
    )

    transformer_statuses = list_all_transformer_statuses()
    tf_rows = []
    for status in transformer_statuses:
        tf_rows.append(
            {
                "Model": status.display_name,
                "Status": "Available" if status.available else "Unavailable",
                "Expected Local Dir": f"models/{TRANSFORMER_MODELS[status.key].local_dir_name}/",
                "Missing Components": " | ".join(status.missing_items) if status.missing_items else "None",
            }
        )
    st.dataframe(pd.DataFrame(tf_rows), hide_index=True, width="stretch")

    st.markdown(f"**Hugging Face Hub Target Repository:** `{HF_REPO_URL}`")
    if st.button("Check Hugging Face Hub Accessibility Now", key="hf_check_btn"):
        hf_status = check_hf_repo_access()
        if hf_status["accessible"]:
            st.success(hf_status["detail"])
            st.write(hf_status["files"])
        else:
            st.error(hf_status["detail"])
    else:
        st.caption(
            "Audit check result: unauthenticated HTTP GET to `danishmbox/nlp-noise-robustness-models` "
            "returned `401 Unauthorized` (`Invalid username or password.`), and `danishmbox` has `0` "
            "public models listed — indicating the repository is private/gated or has not been uploaded yet."
        )
