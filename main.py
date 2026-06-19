from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os
from dotenv import load_dotenv
from openai import OpenAI

app = FastAPI(title="Shark Tank Deal Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

artifact = joblib.load("model/model.joblib")
model = artifact["model"]
scaler = artifact["scaler"]
feature_cols = artifact["feature_cols"]
industry_categories = artifact["industry_categories"]
gender_categories = artifact["gender_categories"]

load_dotenv()
ai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Same real numbers from your EDA -- keeps the AI's explanation grounded
# in actual data instead of letting it invent statistics.
INDUSTRY_DEAL_RATES = {
    "Automotive": 0.76, "Media/Entertainment": 0.71, "Lifestyle/Home": 0.67,
    "Uncertain/Other": 0.67, "Children/Education": 0.66, "Fitness/Sports/Outdoors": 0.63,
    "Food and Beverage": 0.61, "Health/Wellness": 0.61, "Liquor/Alcohol": 0.58,
    "Fashion/Beauty": 0.58, "Pet Products": 0.57, "Technology/Software": 0.56,
    "Electronics": 0.53, "Business Services": 0.52, "Green/CleanTech": 0.50, "Travel": 0.45,
}
OVERALL_DEAL_RATE = 0.617


class PitchInput(BaseModel):
    ask_amount: float
    equity_offered: float
    industry: str
    gender: str
    team_type: str  # "Solo" or "Multiple"


class ExplainRequest(BaseModel):
    ask_amount: float
    equity_offered: float
    industry: str
    gender: str
    team_type: str
    prediction: str
    confidence: float


@app.get("/options")
def get_options():
    return {
        "industry": industry_categories,
        "gender": gender_categories,
        "team_type": ["Solo", "Multiple"],
    }


@app.post("/predict")
def predict(pitch: PitchInput):
    if pitch.industry not in industry_categories:
        raise HTTPException(400, f"Unknown industry: {pitch.industry}")
    if pitch.gender not in gender_categories:
        raise HTTPException(400, f"Unknown gender: {pitch.gender}")
    if pitch.team_type not in ["Solo", "Multiple"]:
        raise HTTPException(400, "team_type must be 'Solo' or 'Multiple'")
    if pitch.ask_amount < 10_000 or pitch.ask_amount > 5_000_000:
        raise HTTPException(
            400,
            "ask_amount must be between $10,000 and $5,000,000 — the model "
            "was only trained on pitches in this range and isn't reliable outside it."
        )
    if pitch.equity_offered < 1 or pitch.equity_offered > 100:
        raise HTTPException(400, "equity_offered must be between 1 and 100.")

    row = {col: 0 for col in feature_cols}
    row["Original Offered Equity"] = pitch.equity_offered
    row["Log Ask Amount"] = np.log10(pitch.ask_amount)

    industry_col = f"Industry_{pitch.industry}"
    if industry_col in row:
        row[industry_col] = 1

    gender_col = f"Pitchers Gender_{pitch.gender}"
    if gender_col in row:
        row[gender_col] = 1

    if pitch.team_type == "Solo":
        row["Multiple Entrepreneurs_Solo"] = 1

    feature_vector = [row[col] for col in feature_cols]
    scaled = scaler.transform([feature_vector])

    prediction = model.predict(scaled)[0]
    confidence = model.predict_proba(scaled)[0][1]

    return {
        "prediction": "Deal" if prediction == 1 else "No Deal",
        "confidence": round(float(confidence), 3),
    }


@app.post("/explain")
def explain(req: ExplainRequest):
    industry_rate = INDUSTRY_DEAL_RATES.get(req.industry)
    industry_fact = (
        f"{req.industry} pitches in the training data got deals "
        f"{industry_rate*100:.0f}% of the time (overall average: {OVERALL_DEAL_RATE*100:.0f}%)."
        if industry_rate else "No industry-specific rate available for this category."
    )

    prompt = f"""You are explaining why an ML model made a prediction about a Shark Tank-style pitch.

Pitch details: asking ${req.ask_amount:,.0f} for {req.equity_offered}% equity, industry: {req.industry}, pitcher gender: {req.gender}, team type: {req.team_type}.
Model prediction: {req.prediction} ({req.confidence*100:.1f}% confidence).

Real grounding facts from the training data (use ONLY these numbers, don't invent any others):
- {industry_fact}
- The model weighs ask amount and equity offered far more heavily than industry, gender, or team type (roughly 55% of total decision weight combined).
- The model has no way to see founder charisma, shark mood, live product demos, or bidding wars between sharks.

Write a short, punchy 3-4 sentence explanation, in the voice of a sharp business commentator, of why this prediction makes sense given the numbers above. End with one honest sentence about what the model can't see. Do not invent statistics beyond what's given above."""

    response = ai_client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )

    return {"explanation": response.choices[0].message.content}