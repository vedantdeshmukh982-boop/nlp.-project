# JobGuard AI — Explainable Fake Job Post Detector

An end-to-end machine learning web app that detects potentially fraudulent job postings and explains *why* a post was flagged using both heuristic red-flag cues and model token signals.

## Features
- **ML Classification Pipeline:** `ColumnTransformer` (`CountVectorizer` + `OneHotEncoder` + numeric passthrough) paired with `LogisticRegression(class_weight="balanced")`.
- **Dual-Layer Explainability (XAI):**
  - **Heuristic Red Flags:** Detects scam patterns like upfront fees/UPI, WhatsApp/Telegram hiring, no-interview offers, and unrealistic quick pay.
  - **Model Token Signals:** Extracts top positive linear feature contributions from `LogisticRegression.coef_` for the text vector slice.
- **FastAPI Backend:** REST API with `/`, `/health`, and `/predict` endpoints plus interactive Swagger docs (`/docs`).
- **Dockerized & Cloud-Ready:** `Dockerfile` supports dynamic `${PORT:-8000}` for Render / container hosting.

## Model Performance
Evaluated on the Kaggle *Real or Fake Job Posting Prediction* dataset (80/20 stratified split, 3,576 test samples):
- **Accuracy:** `98.35%`
- **Fraudulent Class (1):** Precision `0.81` | Recall `0.87` | F1-score `0.84`

## Run Locally with Docker
```bash
docker build -t fake-job-api .
docker run -d --name fake-job-api -p 8000:8000 fake-job-api