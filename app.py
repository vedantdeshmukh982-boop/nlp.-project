from pathlib import Path
import re
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Fake Job Posting Detector API")

MODEL_PATH = "fake_job_model.pkl"
UI_PATH = Path("static/index.html")
model = joblib.load(MODEL_PATH)

FEATURE_COLS = [
    "text",
    "employment_type",
    "required_experience",
    "required_education",
    "telecommuting",
    "has_company_logo",
    "has_questions",
]

RED_FLAG_PATTERNS = [
    ("Upfront fee / payment ask", r"\b(registration fee|onboarding kit|refundable fee|pay\b|upi|deposit)\b"),
    ("Off-platform hiring chat", r"\b(whatsapp|telegram)\b"),
    ("No interview / instant offer", r"\b(no interview|instant joining|direct joining)\b"),
    ("Unrealistic / quick pay", r"\b(weekly|per day|earn up to|work \d+ hours?)\b"),
    ("Referral / MLM wording", r"\b(referrals?|bring \d+|unlock payout)\b"),
]


class JobPost(BaseModel):
    text: str
    employment_type: str = "Unknown"
    required_experience: str = "Unknown"
    required_education: str = "Unknown"
    telecommuting: int = 0
    has_company_logo: int = 0
    has_questions: int = 0


def extract_red_flags(text: str) -> list[str]:
    lowered = text.lower()
    return [label for label, pattern in RED_FLAG_PATTERNS if re.search(pattern, lowered)]


def extract_model_signals(text: str, top_k: int = 5) -> list[str]:
    try:
        steps = getattr(model, "named_steps", None) or {}
        preprocessor = steps.get("preprocessor")
        classifier = steps.get("classifier")

        if preprocessor is None or classifier is None or not hasattr(classifier, "coef_"):
            return []

        named_transformers = getattr(preprocessor, "named_transformers_", {})
        vec = named_transformers.get("text")
        if vec is None or not hasattr(vec, "transform") or not hasattr(vec, "get_feature_names_out"):
            return []

        x_text = vec.transform([text])
        names = vec.get_feature_names_out()

        output_indices = getattr(preprocessor, "output_indices_", {})
        text_slice = output_indices.get("text")
        weights = classifier.coef_[0]

        if isinstance(text_slice, slice):
            start = 0 if text_slice.start is None else text_slice.start
            stop = len(weights) if text_slice.stop is None else text_slice.stop
            text_weights = weights[start:stop]
        else:
            text_weights = weights[: len(names)]

        if len(text_weights) != len(names):
            return []

        nz = x_text.nonzero()[1]
        scored = sorted(
            ((float(x_text[0, idx] * text_weights[idx]), str(names[idx])) for idx in nz),
            reverse=True,
        )
        return [term for score, term in scored[:top_k] if score > 0]
    except Exception:
        return []


def _run_model(text: str, df_input: pd.DataFrame):
    try:
        pred = model.predict(df_input)[0]
        probs = model.predict_proba(df_input)[0] if hasattr(model, "predict_proba") else None
        return pred, probs
    except Exception:
        pred = model.predict([text])[0]
        probs = model.predict_proba([text])[0] if hasattr(model, "predict_proba") else None
        return pred, probs


@app.get("/")
def serve_ui():
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(UI_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict")
def predict(job: JobPost):
    text = job.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Job text cannot be empty.")

    try:
        row = job.model_dump()
        row["text"] = text
        df_input = pd.DataFrame([row])[FEATURE_COLS]

        pred, probs = _run_model(text, df_input)
        label = int(pred) if hasattr(pred, "item") else str(pred)

        response = {
            "prediction": label,
            "is_fake": label == 1 or str(label).lower() in {"fake", "fraudulent", "1"},
            "red_flags": extract_red_flags(text),
            "model_signals": extract_model_signals(text),
        }

        if probs is not None:
            response["confidence"] = round(float(max(probs)), 4)

        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc