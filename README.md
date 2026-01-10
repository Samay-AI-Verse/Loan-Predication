---
title: Loan Prediction API
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: docker
app_file: app.py
app_port: 7860
pinned: false
---
# 🏦 Loan Approval Prediction System

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/) 
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-green)](https://scikit-learn.org/) 
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0-lightblue)](https://fastapi.tiangolo.com/) 
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-🟣-purple)](https://huggingface.co/spaces) 
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

An **end-to-end Machine Learning application** that predicts loan approval decisions based on applicant demographics, financials, credit score, and asset information.  
Covers the **full ML lifecycle**: data preprocessing, model selection, pipeline deployment, API, and web UI.

🔗 **Live Demo:** [Hugging Face Space](#)  
🔗 **Source Code:** [GitHub Repository](#)

---

## 🚀 Overview

Loan approval is critical in banking and finance. This system automates and assists decisions using ML on **structured/tabular data**, making approvals consistent and data-driven.

**Features:**

- Accept applicant information
- Apply consistent preprocessing
- Run predictions with trained ML pipeline
- Return clear **Approval / Rejection**
- Accessible via **Web UI** and **REST API**

---

## 📊 Dataset & Features

| Feature                   | Description |
|----------------------------|-------------|
| `no_of_dependents`         | Number of dependents |
| `education`                | Graduate / Not Graduate |
| `self_employed`            | Yes / No |
| `income_annum`             | Annual income |
| `loan_amount`              | Requested loan amount |
| `loan_term`                | Loan duration |
| `cibil_score`              | Credit score |
| `residential_assets_value` | Residential assets value |
| `commercial_assets_value`  | Commercial assets value |
| `luxury_assets_value`      | Luxury assets value |
| `bank_asset_value`         | Total bank assets |

These capture **financial stability, creditworthiness, and risk profile**.

---

## 🧠 ML Approach

### Data Preprocessing
- Encode categorical features
- Standardize numerical features
- Combine steps in **scikit-learn Pipeline** for consistent training & inference

### Model Selection
- Evaluated multiple algorithms
- **Random Forest Classifier** chosen:
  - Handles structured/tabular data well  
  - Captures non-linear patterns  
  - Robust to feature scaling  

### Model Evaluation
- Metrics: accuracy, precision, recall, F1-score
- Focused on generalization
- Exported final pipeline as `rf_pipeline.pkl`

---

## 🧩 System Architecture

User / Client
↓
Gradio Web Interface
↓
FastAPI Backend
↓
ML Pipeline (Preprocessing + Random Forest)
↓
Prediction Output


---

## ⚙️ Tech Stack

**ML & Data:** Python, Pandas, NumPy, Scikit-learn, Joblib  
**Backend & Deployment:** FastAPI, Gradio, Docker, Hugging Face Spaces & Model Hub  

---

## 🌐 Interfaces

### Web UI
- Clean, professional Gradio interface
- User-friendly input fields
- Instant predictions

### REST API
- Production-ready FastAPI backend
- Swagger docs at `/docs`
- Integrates with any frontend/service

---

## 📦 Deployment

- Model hosted on **Hugging Face Model Hub**
- App deployed on **Hugging Face Spaces**
- Supports **Docker deployment**
- Publicly accessible URL

---

## ▶️ Running Locally

```bash
git clone https://github.com/your-username/Loan-Predication.git
cd Loan-Predication
pip install -r requirements.txt
uvicorn app:app --reload


Open in browser: http://127.0.0.1:8000

🎯 Outcomes

Production-ready ML pipeline

Real-world ML deployment experience

Integrated model serving + UI

Fundamentals of MLOps

🔮 Future Improvements

Add prediction confidence / probability

Model explainability (feature importance)

Monitoring & logging

React-based frontend integration

👤 Author

Samay
Machine Learning & AI Engineer
Focused on real-world deployable AI systems