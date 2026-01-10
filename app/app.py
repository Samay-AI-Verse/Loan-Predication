
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
import joblib
import pandas as pd
import gradio as gr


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

# Helper for Gradio interface
def getdata(data):
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    return prediction

def predict_gradio(
    no_of_dependents,
    education,
    self_employed,
    income_annum,
    loan_amount,
    loan_term,
    cibil_score,
    residential_assets_value,
    commercial_assets_value,
    luxury_assets_value,
    bank_asset_value,
):
    data = {
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }
    result = getdata(data)
    return "Approved ✅" if result == 0 else "Rejected ❌"

iface = gr.Interface(
    fn=predict_gradio,
    inputs=[
        gr.Number(label="No of Dependents"),
        gr.Dropdown(["Graduate", "Not Graduate"], label="Education"),
        gr.Dropdown(["Yes", "No"], label="Self Employed"),
        gr.Number(label="Annual Income"),
        gr.Number(label="Loan Amount"),
        gr.Number(label="Loan Term (months)"),
        gr.Number(label="CIBIL Score"),
        gr.Number(label="Residential Assets Value"),
        gr.Number(label="Commercial Assets Value"),
        gr.Number(label="Luxury Assets Value"),
        gr.Number(label="Bank Asset Value"),
    ],
    outputs=gr.Text(label="Loan Status"),
    title="Loan Approval Prediction",
    description="AI-powered loan approval system using Random Forest"
)

app = gr.mount_gradio_app(app, iface, path="/")









