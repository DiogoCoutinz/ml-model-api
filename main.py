from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Meta Ads Lead Predictor",
    description="API para prever leads por adset",
    version="1.0"
)

# Load model + features from current folder
MODEL_PATH = "xgboost_leads_model_latest.pkl"
FEATURES_PATH = "model_features_latest.pkl"

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

class AdsetData(BaseModel):
    data: dict

@app.get("/")
def root():
    return {
        "status": "online",
        "message": "Meta Ads Lead Predictor API",
        "endpoints": ["/predict"]
    }

@app.post("/predict")
def predict(payload: AdsetData):

    df = pd.DataFrame([payload.data])

    for col in features:
        if col not in df.columns:
            df[col] = 0

    df = df[features]

    pred = model.predict(df)[0]

    return {
        "predicted_leads": float(pred),
        "status": "success"
    }

