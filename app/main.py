import json
import logging
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "artifacts/model.pkl"

model = joblib.load(MODEL_PATH)
estimator = model.best_estimator_

FEATURES = [
    "age",
    "gender",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Production-ready heart disease prediction service",
    version="1.0.0",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("heart-disease-api")


class HeartDiseaseInput(BaseModel):
    age: float
    gender: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


@app.get("/live_check")
def live_check():
    return {"status": "alive"}


@app.get("/ready_check")
def ready_check():
    return {"status": "ready", "model_loaded": estimator is not None}


@app.post("/predict")
def predict(data: HeartDiseaseInput):
    input_data = data.model_dump()

    X = pd.DataFrame([input_data], columns=FEATURES)

    prediction = int(estimator.predict(X)[0])
    probability = float(estimator.predict_proba(X)[0][1])

    log_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict",
        "input_features": input_data,
        "predicted_output": prediction,
        "prediction_probability": probability,
    }

    logger.info(json.dumps(log_record))

    return {
        "prediction": prediction,
        "probability": probability,
    }
