# Hinglish Sentiment Analysis & Noise Robustness Explorer

Interactive Streamlit research and inference application for **SemEval-2020 Task 9 (SentiMix Hindi-English)** sentiment classification (`0 = Negative`, `1 = Neutral`, `2 = Positive`).

## Implemented Features

- **Sentiment Prediction:** Real inference using the trained scikit-learn `FeatureUnion(Word + Char_wb TF-IDF) + LinearSVC` pipelines:
  - `LinearSVC Baseline (C=1.0)` — `models/classical_baseline_pipeline.joblib` (`5.176 MB`)
  - `Tuned LinearSVC (C=0.1)` — `models/classical_best_tuned_pipeline.joblib` (`5.176 MB`)
  - Verifies fitted `pipeline.classes_` before mapping and displays raw **LinearSVC decision margins** (explicitly labeled as signed hyperplane distances, not probabilities).
- **Noise Robustness Testing:** Interactive perturbation via the project's `NoiseEngine` (`TypoGenerator` and `TransliterationGenerator`) at `5%`, `10%`, `15%`, and `20%` severity, comparing clean vs. perturbed predictions side-by-side.
- **Research Analytics Dashboard:** Interactive charts and tables built from verified `dev.csv` (`N = 3,000`) CSV/JSON evaluation outputs with explicit provenance disclosures (Tuned LinearSVC has no robustness eval; mBERT noisy rows are historical reference values missing noisy accuracy).
- **Transformer Readiness Interface:** Modular loader (`src/app_core/transformer_inference.py`) prepared for MuRIL, XLM-RoBERTa, and mBERT once fine-tuned checkpoints are transferred from Google Drive or published to `danishmbox/nlp-noise-robustness-models`. Base pretrained models are never substituted.

## Local Setup & Execution (Windows PowerShell)

```powershell
cd Hinglish-Sentiment-Analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## GitHub & Streamlit Community Cloud Deployment

1. **Repository Integration:** This app lives inside the `Hinglish-Sentiment-Analysis/` subdirectory of `https://github.com/danishmbox/NLP_Noise_Robustness`. Because the root `.gitignore` ignores `*.joblib`, both classical `.joblib` artifacts in `models/` are explicitly force-staged (`git add -f`).
2. **Deploy on Streamlit Community Cloud:**
   - Connect `danishmbox/NLP_Noise_Robustness` and select the target branch.
   - Set **Main file path** to `Hinglish-Sentiment-Analysis/app.py`.
   - Under **Advanced settings**, select **Python 3.11**.
   - Click **Deploy** (Streamlit Cloud automatically reads `Hinglish-Sentiment-Analysis/requirements.txt` and `Hinglish-Sentiment-Analysis/.streamlit/config.toml` relative to the main file directory).
   - No secrets are required for classical inference, noise testing, or the analytics dashboard. Add `HF_TOKEN` in Streamlit Secrets only if accessing a private Hugging Face repository later.
