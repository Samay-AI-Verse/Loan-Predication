from fastapi import FastAPI
from huggingface_hub import hf_hub_download
import joblib
import pandas as pd
import gradio as gr

# ------------------------------------------------------------------------------
# FastAPI App
# ------------------------------------------------------------------------------
app = FastAPI(title="Loan Approval Prediction API")

# ------------------------------------------------------------------------------
# Load Model from Hugging Face Model Hub
# ------------------------------------------------------------------------------
MODEL_PATH = hf_hub_download(
    repo_id="Samay-Verse/loan-approval-rf-model",
    filename="rf_pipeline.pkl"
)

model = joblib.load(MODEL_PATH)

# ------------------------------------------------------------------------------
# Prediction Logic
# ------------------------------------------------------------------------------
def predict_loan(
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
        "no_of_dependents": int(no_of_dependents),
        "education": education,
        "self_employed": self_employed,
        "income_annum": float(income_annum),
        "loan_amount": float(loan_amount),
        "loan_term": int(loan_term),
        "cibil_score": int(cibil_score),
        "residential_assets_value": float(residential_assets_value),
        "commercial_assets_value": float(commercial_assets_value),
        "luxury_assets_value": float(luxury_assets_value),
        "bank_asset_value": float(bank_asset_value),
    }

    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]

    if prediction == 0:
        return """
        <div style="padding:16px; border-radius:8px; background:#e6fffa; border:1px solid #10b981;">
            <h3 style="margin:0; color:#047857;">✅ Loan Approved</h3>
            <p style="margin-top:8px; color:#065f46;">
                The applicant meets the approval criteria.
            </p>
        </div>
        """
    else:
        return """
        <div style="padding:16px; border-radius:8px; background:#fff1f2; border:1px solid #ef4444;">
            <h3 style="margin:0; color:#b91c1c;">❌ Loan Rejected</h3>
            <p style="margin-top:8px; color:#7f1d1d;">
                The application does not meet the approval criteria.
            </p>
        </div>
        """

# ------------------------------------------------------------------------------
# Gradio UI (Clean, White, Professional)
# ------------------------------------------------------------------------------
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="green",
        neutral_hue="gray",
        font=[gr.themes.GoogleFont("Inter")]
    ),
    css="""
    .gradio-container {
        max-width: 760px !important;
        margin: auto !important;
    }
    """
) as demo:

    gr.Markdown(
        """
        <div style="text-align:center;">
            <h1>Loan Approval Prediction</h1>
            <p style="color:#555;">
                AI-powered loan decision system using Random Forest
            </p>
            <p style="font-size:0.9rem; color:#777;">
                Built by Samay • Machine Learning Engineer
            </p>
        </div>
        """
    )

    gr.Markdown("### Applicant Details")

    with gr.Row():
        no_of_dependents = gr.Number(label="Number of Dependents", value=0)
        education = gr.Dropdown(
            ["Graduate", "Not Graduate"],
            label="Education",
            value="Graduate"
        )
        self_employed = gr.Dropdown(
            ["No", "Yes"],
            label="Self Employed",
            value="No"
        )

    gr.Markdown("### Financial Information")

    with gr.Row():
        income_annum = gr.Number(label="Annual Income (₹)", value=6000000)
        loan_amount = gr.Number(label="Loan Amount (₹)", value=18000000)

    with gr.Row():
        loan_term = gr.Number(label="Loan Term (months)", value=240)
        cibil_score = gr.Number(label="CIBIL Score", value=760)

    gr.Markdown("### Assets")

    with gr.Row():
        residential = gr.Number(label="Residential Assets (₹)", value=8000000)
        commercial = gr.Number(label="Commercial Assets (₹)", value=3000000)

    with gr.Row():
        luxury = gr.Number(label="Luxury Assets (₹)", value=10000000)
        bank = gr.Number(label="Bank Assets (₹)", value=4000000)

    submit_btn = gr.Button("Predict Loan Approval", variant="primary")
    result = gr.HTML()

    submit_btn.click(
        fn=predict_loan,
        inputs=[
            no_of_dependents,
            education,
            self_employed,
            income_annum,
            loan_amount,
            loan_term,
            cibil_score,
            residential,
            commercial,
            luxury,
            bank,
        ],
        outputs=result
    )

# ------------------------------------------------------------------------------
# Mount Gradio App to FastAPI
# ------------------------------------------------------------------------------
app = gr.mount_gradio_app(app, demo, path="/")
