from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Loan Approval API")

MODEL_PATH = hf_hub_download(
    repo_id="Samay-Verse/loan-approval-rf-model",
    filename="rf_pipeline.pkl"
)

model = joblib.load(MODEL_PATH)


class PredictionInput(BaseModel):
    no_of_dependents: int
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: int
    cibil_score: int
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float


@app.get("/")
def root():
    return {"message": "Loan Approval API is running.."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: PredictionInput):
    df = pd.DataFrame([features.dict()])
    prediction = model.predict(df)[0]

    if prediction == 0:
        return {"loan_status": "Approved"}
    else:
        return {"loan_status": "Rejected"}
