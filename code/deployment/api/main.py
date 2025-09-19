from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="ML model API")

model_path = os.path.join(os.path.dirname(__file__), "models", "model.pkl")
model = joblib.load(model_path)


class Features(BaseModel):
    features: list

@app.get("/")
def root():
    return {"message": "it's root of the app"}

@app.post("/predict")
def predict(data: Features):
    X = np.array(data.features).reshape(1,-1)
    prediction = int(model.predict(X)[0].item())
    print(f"PREDICTION: {prediction}")
    probs = model.predict_proba(X)[0].tolist()
    return {"predictions": prediction, "probabilities": probs}

