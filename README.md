# Titanic Survival Predictor

An end-to-end, production-deployed Machine Learning web application that predicts whether a 1912 RMS Titanic passenger would have survived based on seven passenger and ticket attributes.

- **Live Web App (Vercel):** https://titanic-survival-predictor-wine.vercel.app/
- **Live Backend API (Render):** https://titanic-survival-api-evzi.onrender.com/
- **Interactive API Docs (Swagger UI):** https://titanic-survival-api-evzi.onrender.com/docs
- **GitHub Repository:** https://github.com/Dhaval-Dhrangadhariya-1306/Titanic-Survival-Predictor

---

## 1. Problem Statement

Given structured demographic and ticketing attributes for a Titanic passenger (`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`), predict the binary survival outcome (`1` = Survived, `0` = Did Not Survive) and return a model-estimated survival probability via a fast, validated, publicly accessible REST API and responsive web dashboard.

Key engineering goals:
- Guarantee zero training/serving skew by encapsulating all preprocessing inside a serialized Scikit-learn `Pipeline`.
- Benchmark feature engineering, multiple model families, hyperparameter tuning (nested CV), decision thresholds, and probability calibration without leaking the final holdout test set.
- Serve real-time predictions with strict schema validation, automated tests, and clean cloud deployment.

---

## 2. Dataset & Preprocessing

- **Dataset Source:** Titanic passenger dataset (`seaborn.load_dataset("titanic")`) — **891 rows**, **15 raw columns**.
- **Selected Input Features (7):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`.
- **Target Variable:** `survived` (`0`: 549 passengers / 61.6%, `1`: 342 passengers / 38.4%).
- **Missing Values in Selected Features:** `age` (177 missing, 19.9%), `embarked` (2 missing, 0.2%).
- **Data Split:** Stratified 80/20 split (`test_size=0.2, random_state=42, stratify=y`) → **712 training rows** / **179 locked holdout test rows**.
- **Leak-Free Preprocessing (`ColumnTransformer` fitted strictly on `X_train`):**
  - **Numeric (`age`, `sibsp`, `parch`, `fare`):** `SimpleImputer(strategy="median")` (fitted medians: `[28.5, 0.0, 0.0, 14.4542]`) → `StandardScaler()`
  - **Categorical (`pclass`, `sex`, `embarked`):** `SimpleImputer(strategy="most_frequent")` (fitted modes: `[3, "male", "S"]`) → `OneHotEncoder(handle_unknown="ignore")`

---

## 3. Feature Engineering & Model Selection Experiments

All feature engineering, algorithm benchmarking, hyperparameter tuning, threshold sweeps, and probability calibration checks were performed **strictly on the 712-row training set** using identical 5-fold Stratified Cross-Validation (`random_state=42`) and 5×3 nested CV. The 179-row holdout test set remained locked until final evaluation.

### Feature Engineering Summary (5-Fold Stratified CV on `X_train`)

| Feature Configuration | CV Accuracy | CV Std | CV F1 | CV ROC-AUC |
|---|---:|---:|---:|---:|
| `baseline_7_features` | 81.32% | ±3.26% | 0.7311 | 0.8714 |
| `plus_family_size` | 81.60% | ±2.80% | 0.7339 | 0.8750 |
| `plus_is_alone` | 81.74% | ±3.29% | 0.7332 | 0.8729 |
| `plus_fare_per_person` | 81.88% | ±3.18% | 0.7424 | 0.8786 |
| `plus_age_group` | 82.02% | ±2.17% | 0.7412 | 0.8724 |
| `plus_is_child` (`age < 16`) | **82.44%** | ±2.55% | **0.7438** | 0.8733 |
| `combo_all_derived` | 80.62% | ±2.60% | 0.7242 | 0.8808 |

*Extra dataset columns evaluated separately:* `deck` is 77.2% missing (`688/891`) and not collected in the web UI; `alone` is redundant with `sibsp + parch == 0`; `alive` (target duplicate), `class` (`pclass` duplicate), and `embark_town` were excluded.

### Algorithm & Hyperparameter Comparison (Identical 5-Fold Stratified CV on `X_train`)

| Model | Nested CV Acc | 5-Fold CV Acc | CV Std | Precision | Recall | F1 | Balanced Acc | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier (Most Frequent) | — | 61.66% | ±0.27% | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |
| **Existing Random Forest (7 feats, Retained)** | — | 81.32% | ±3.26% | 0.8240 | 0.6595 | 0.7311 | 0.7848 | 0.8714 |
| Engineered Random Forest (`+ is_child`) | — | 82.44% | ±2.55% | 0.8548 | 0.6632 | 0.7438 | 0.7946 | 0.8733 |
| Tuned Random Forest | 82.30% ± 0.94% | 81.46% | ±2.75% | 0.8155 | 0.6887 | 0.7440 | 0.7929 | 0.8764 |
| Tuned Extra Trees | 80.34% ± 0.72% | 82.72% | ±2.42% | 0.8698 | 0.6487 | 0.7375 | 0.7914 | 0.8651 |
| Tuned Gradient Boosting | 81.88% ± 0.92% | 82.59% | ±2.88% | 0.8184 | 0.7143 | 0.7612 | 0.8062 | 0.8829 |
| Tuned HistGradientBoosting (Top CV Candidate) | **82.59% ± 2.70%** | 82.44% | ±2.62% | 0.8130 | 0.7144 | 0.7581 | 0.8037 | 0.8736 |
| Tuned SVC (RBF) | 82.02% ± 1.76% | 82.72% | ±1.15% | 0.8400 | 0.6815 | 0.7492 | 0.7983 | 0.8338 |
| Tuned Logistic Regression | 79.78% ± 2.65% | 81.32% | ±1.61% | 0.7834 | 0.7034 | 0.7393 | 0.7904 | 0.8524 |

### Final Selected Model & Holdout Justification

Strictly from training CV, `Tuned HistGradientBoosting (+ is_child)` was selected as the experimental candidate (kept out of the release commit via `.gitignore`). When evaluated **once** on the locked 179-row holdout test set:

| Model (Locked 179-Row Holdout Set) | Accuracy | Precision | Recall | F1 | Balanced Acc | ROC-AUC | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Existing Random Forest (Retained)** | **81.01%** | **0.8723** | 0.5942 | 0.7069 | 0.7698 | **0.8337** | **0.1436** |
| Candidate `Tuned HistGradientBoosting` (@ 0.50) | 79.89% | 0.7705 | **0.6812** | **0.7231** | **0.7769** | 0.8094 | 0.1617 |
| Candidate `Tuned HistGradientBoosting` (@ OOF thr 0.62) | 75.42% | 0.7551 | 0.5362 | 0.6271 | 0.7136 | 0.8094 | 0.1617 |

- **Paired Significance:** Candidate won 7 test cases while Baseline won 9 (`95%` paired bootstrap CI for accuracy difference: `[-5.59%, +3.35%]`).
- **Engineering Decision:** Because the CV gain did not generalize statistically or practically to the locked holdout set—and the baseline Random Forest achieved higher holdout accuracy (`81.01%`), higher ROC-AUC (`0.8337`), and better probability calibration (`Brier 0.1436`) with pure standard Scikit-learn components—**the existing `RandomForestClassifier` (`n_estimators=300, max_depth=6, min_samples_leaf=3`) in `ml-api/models/titanic_model.joblib` was retained for production.**

Full experimental logs and tables are saved in [reports/model_comparison.md](reports/model_comparison.md) and [reports/evaluation_metrics.json](reports/evaluation_metrics.json), and can be reproduced with `python ml-api/evaluate_experiments.py`.

---

## 4. Evaluation Visualizations & Explainability

### Confusion Matrix (Retained Random Forest, `n = 179`)

| | Predicted: Did Not Survive (0) | Predicted: Survived (1) |
|---|---:|---:|
| **Actual: Did Not Survive (0)** | **104** (TN) | **6** (FP) |
| **Actual: Survived (1)** | **28** (FN) | **41** (TP) |

![Confusion Matrix](reports/confusion_matrix.png)

### Holdout Permutation Feature Importance (30 Repeats)

| Feature | Mean Holdout Accuracy Drop | Std |
|---|---:|---:|
| `sex` | +0.1916 | ±0.0283 |
| `pclass` | +0.0767 | ±0.0160 |
| `sibsp` | +0.0212 | ±0.0051 |
| `age` | +0.0188 | ±0.0103 |
| `fare` | +0.0143 | ±0.0055 |
| `embarked` | +0.0127 | ±0.0075 |
| `parch` | +0.0093 | ±0.0026 |

![Permutation Feature Importance](reports/feature_importance.png)

### ROC, Precision-Recall & Calibration Curves

![ROC, PR, and Calibration Curves](reports/roc_curve.png)

---

## 5. Technology Stack & System Architecture

| Layer | Technologies |
|---|---|
| Machine Learning | Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib |
| Backend API | FastAPI, Pydantic v2, Uvicorn |
| Frontend | React 19, Vite 8, JavaScript, CSS |
| Testing & QA | Python `unittest`, FastAPI `TestClient`, ESLint |
| Hosting | Render (Backend Web Service), Vercel (Frontend) |

```text
User Browser (React 19 + Vite on Vercel)
  ↓  HTTPS JSON (VITE_API_BASE_URL)
FastAPI Backend (Render)
  ↓  Pydantic v2 Schema Validation + CORS
Exact 7-Feature DataFrame Ordering
  ↓
Saved Scikit-learn Pipeline (ml-api/models/titanic_model.joblib)
  ├─ ColumnTransformer (Imputation, StandardScaler, OneHotEncoder)
  └─ RandomForestClassifier (predict + predict_proba)
  ↓
JSON Response (prediction, result, survival_probability, message)
  ↓
Interactive Result Card & Probability Bar
```

---

## 6. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API metadata, version, and `model_loaded` flag |
| `GET` | `/health` | Readiness probe (`200 OK` when loaded, `503` if model unavailable) |
| `POST` | `/predict` | Validates passenger attributes and returns survival prediction + probability |
| `GET` | `/docs` | Interactive OpenAPI / Swagger documentation |

### Example Request (`POST /predict`)

```json
{
  "pclass": 1,
  "sex": "female",
  "age": 29,
  "sibsp": 0,
  "parch": 0,
  "fare": 85.0,
  "embarked": "C"
}
```

### Example Response

```json
{
  "success": true,
  "prediction": 1,
  "result": "Survived",
  "survival_probability": 0.9869,
  "message": "The passenger is predicted to have survived."
}
```

---

## 7. Local Installation & Verification

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Clone & Start Backend (`ml-api`)

```bash
git clone https://github.com/Dhaval-Dhrangadhariya-1306/Titanic-Survival-Predictor.git
cd Titanic-Survival-Predictor/ml-api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Start Frontend (`frontend`)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Run Automated Tests & Build

```bash
# Backend unit tests (12 tests)
python -m unittest discover -s ml-api/tests -v

# Frontend lint & production build
cd frontend
npm run lint
npm run build
```

---

## 8. Environment Variables & Deployment

Never commit `.env` files. Use the `.env.example` templates provided:

- **Backend (`ml-api/.env.example`):**
  - `ALLOWED_ORIGINS` — Comma-separated allowed frontend URLs (e.g., `https://titanic-survival-predictor-wine.vercel.app`)
  - `MODEL_PATH` — Optional override for model path (defaults to `ml-api/models/titanic_model.joblib`)
- **Frontend (`frontend/.env.example`):**
  - `VITE_API_BASE_URL` — Deployed FastAPI base URL (e.g., `https://titanic-survival-api-evzi.onrender.com`)

**Deployment Architecture:**
- **Render** deploys `ml-api/` via [render.yaml](render.yaml) (`uvicorn main:app --host 0.0.0.0 --port $PORT`, health check `/health`).
- **Vercel** deploys `frontend/` via [frontend/vercel.json](frontend/vercel.json) (`npm run build`, output `dist/`).

---

## 9. Known Limitations & Future Improvements

### Known Limitations
- **Small Historical Dataset:** Only 891 passengers total (179 test samples), so 1–2 test samples shift accuracy by ±0.56%–1.12% and limit complex models.
- **Missing Age Data:** 177 passengers (19.9%) lack recorded ages and rely on median imputation (`28.5`).
- **Conservative Recall:** The retained Random Forest achieves high precision (`0.8723`) on `Survived` at the cost of lower recall (`0.5942`, 28 false negatives).
- **Render Free-Tier Cold Starts:** First request after ~15 minutes of inactivity may take 30–60 seconds to wake the container.
- **Model-Estimated Probability:** Displayed percentages are Random Forest tree-vote estimates (`Brier = 0.1436`), not guaranteed real-world probabilities.

### Future Improvements
- Add per-prediction local explainability (e.g., SHAP or TreeInterpreter contributions) directly in the UI.
- Add GitHub Actions CI to run the 12 backend unit tests, ESLint, and Vite build on every pull request.
- Log anonymized inference latency and input distribution metrics to monitor drift.
- Add optional batch CSV prediction endpoint for multi-passenger scoring.

---

## 10. Presentation Script

A 3-minute capstone presentation guide with timestamps and screen cues is available in [DEMO-SCRIPT.md](DEMO-SCRIPT.md).
