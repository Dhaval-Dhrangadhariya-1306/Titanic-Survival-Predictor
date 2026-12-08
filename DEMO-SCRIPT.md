# Titanic Survival Predictor — 3-Minute Demo Script

**Live Frontend:** https://titanic-survival-predictor-wine.vercel.app/  
**Live Backend API:** https://titanic-survival-api-evzi.onrender.com/  
**API Docs (Swagger UI):** https://titanic-survival-api-evzi.onrender.com/docs  
**GitHub Repository:** https://github.com/Dhaval-Dhrangadhariya-1306/Titanic-Survival-Predictor

> **Pre-Demo Tip (2 minutes before presenting):** Open `https://titanic-survival-api-evzi.onrender.com/health` once so Render's free-tier container is already warm and returns `200 OK` instantly during your live demo.

---

## 0:00 – 0:30 | Introduction & Problem Statement

- **What's on Screen:**
  - Open the GitHub repository README or the live app landing page (`https://titanic-survival-predictor-wine.vercel.app/`).
  - Highlight the **API Online** badge in the top-right header.
- **Speaking Notes:**
  > "Hi everyone, I'm Dhaval, and this is **Titanic Survival Predictor** — an end-to-end machine learning web application deployed live on Vercel and Render.
  > The goal of this capstone is to take a classic binary classification problem — predicting whether a 1912 Titanic passenger survived based on seven demographic and ticket attributes — and ship it as a validated, production-ready web service that anyone can use from their browser."

---

## 0:30 – 1:00 | Dataset & Leak-Free Preprocessing

- **What's on Screen:**
  - Show the **Data Preprocessing** and **Architecture** sections in `README.md` (or `ml-api/train_model.py`).
- **Speaking Notes:**
  > "The model is trained on the 891-row Titanic dataset using an 80/20 stratified split — 712 training passengers and 179 locked holdout test passengers.
  > To prevent data leakage and guarantee identical behavior between training and live inference, all preprocessing lives inside a single Scikit-learn `Pipeline` saved with Joblib: numeric features (`age`, `sibsp`, `parch`, `fare`) use median imputation and `StandardScaler`, while categorical features (`pclass`, `sex`, `embarked`) use mode imputation and `OneHotEncoder`."

---

## 1:00 – 1:30 | Model Experiments & Evaluation

- **What's on Screen:**
  - Display `reports/model_comparison.md` and the three evaluation charts (`reports/confusion_matrix.png`, `reports/feature_importance.png`, `reports/roc_curve.png`).
- **Speaking Notes:**
  > "Rather than stopping at the first model, I ran a controlled, leak-free benchmark across 8 algorithms, feature engineering experiments (like `is_child` and `fare_per_person`), nested cross-validation tuning, and out-of-fold threshold and calibration checks strictly on the 712-row training set.
  > While `Tuned HistGradientBoosting` edged ahead slightly in training CV (`82.59%`), when evaluated once on the locked 179-row holdout set it scored `79.89%` with worse calibration (`Brier 0.1617`), whereas our baseline `RandomForestClassifier` achieved **81.01% accuracy**, **0.8337 ROC-AUC**, and a better **0.1436 Brier score** (95% bootstrap CI `[-5.59%, +3.35%]`). Because the gain did not generalize, I scientifically retained the Random Forest in production."

---

## 1:30 – 2:15 | Live Application Demonstration

- **What's on Screen:**
  - Switch to `https://titanic-survival-predictor-wine.vercel.app/`.
  - Click **"1st Class Female"** preset → click **Predict Survival** → show the green **Survived** card and estimated survival probability (`98.7%`).
  - Click **"3rd Class Male"** preset → click **Predict Survival** → show the red **Did Not Survive** card and estimated survival probability (`9.3%`).
  - Briefly enter an invalid value (e.g., Age `-5`) to show instant client-side validation, then click **Reset**.
- **Speaking Notes:**
  > "Here is the live React and Vite dashboard. Clicking **1st Class Female** fills the seven passenger features and calls the live Render API — the model predicts **Survived** with a `98.7%` model-estimated survival probability.
  > Switching to **3rd Class Male** returns **Did Not Survive** at `9.3%`. This aligns with our holdout permutation feature importance, where `sex`, `pclass`, and `fare` are the strongest predictors. The UI also validates inputs before submission, handles loading and network errors cleanly, and resets with one click."

---

## 2:15 – 2:40 | FastAPI Backend & Architecture

- **What's on Screen:**
  - Switch tab to `https://titanic-survival-api-evzi.onrender.com/docs` (Swagger UI).
  - Briefly expand `GET /health` and `POST /predict` to show the Pydantic schema and JSON response.
- **Speaking Notes:**
  > "Under the hood, the React frontend talks to a FastAPI backend hosted on Render with environment-based CORS. The saved Joblib pipeline loads once at startup via FastAPI's `lifespan` handler, `GET /health` confirms model readiness, and `POST /predict` enforces strict Pydantic v2 validation and exact feature ordering before returning JSON. All 12 automated backend tests and frontend lint/build checks pass."

---

## 2:40 – 3:00 | Results, Limitations & Future Improvements

- **What's on Screen:**
  - Return to the GitHub repository or `README.md` **Limitations & Future Improvements** section.
- **Speaking Notes:**
  > "To wrap up: we shipped a full-stack ML capstone with verified `81.01%` holdout accuracy, `0.8337` ROC-AUC, and reproducible evaluation reports.
  > Key limitations include the small 891-row historical dataset, 177 missing age values, and Render free-tier cold starts. Future improvements include adding SHAP per-prediction explanations in the UI, monitoring live request latency and drift, and adding automated CI checks via GitHub Actions. Thank you!"
