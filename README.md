# Titanic Survival Predictor

An end-to-end Machine Learning web application that predicts whether a Titanic passenger would have survived based on seven passenger attributes: ticket class, gender, age, siblings/spouses aboard, parents/children aboard, ticket fare, and port of embarkation.

Built with **Scikit-learn**, **Joblib**, **FastAPI**, **React**, and **Vite**.

---

## Live Application

- **Frontend URL:** _Pending deployment — update with your Vercel / Netlify URL after deploying._
- **Backend API URL:** _Pending deployment — update with your Render URL after deploying._
- **API Docs (Swagger UI):** `<BACKEND_URL>/docs`
- **Health Check:** `<BACKEND_URL>/health`

---

## Screenshots

> Add screenshots of your deployed dashboard here after deployment (e.g., `docs/screenshot-dashboard.png`).

---

## Machine Learning Model

- **Algorithm:** `RandomForestClassifier` (`n_estimators=300`, `max_depth=6`, `min_samples_leaf=3`, `random_state=42`)
- **Pipeline:** Saved as a single Scikit-learn `Pipeline` in `ml-api/models/titanic_model.joblib` using Joblib so training and inference use identical preprocessing:
  - **Numeric features** (`age`, `sibsp`, `parch`, `fare`): `SimpleImputer(strategy="median")` + `StandardScaler()`
  - **Categorical features** (`pclass`, `sex`, `embarked`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
- **Probability Output:** Uses the classifier's genuine `predict_proba` output to return an estimated survival probability alongside the binary prediction.

### Dataset Information

- **Source:** Titanic dataset (`seaborn.load_dataset("titanic")`)
- **Train / Test Split:** 80% training / 20% testing (`stratify=y`, `random_state=42`)
- **Input Features (7):** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`
- **Target Variable:** `survived` (`0` = Did Not Survive, `1` = Survived)

### Model Accuracy

| Metric | Value |
| --- | ---: |
| Test Accuracy | 81.01% |
| Test Samples | 179 |

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Machine Learning | Python, Pandas, NumPy, Scikit-learn, Joblib |
| Backend API | FastAPI, Pydantic v2, Uvicorn |
| Frontend | React 19, Vite 8, JavaScript, CSS |
| Testing | Python `unittest`, FastAPI `TestClient`, ESLint |
| Deployment | Render (Backend), Vercel or Netlify (Frontend) |

---

## Project Architecture

```text
User
  ↓
React/Vite Frontend
  ↓
FastAPI Backend
  ↓
Input Validation
  ↓
Preprocessing
  ↓
Saved Titanic ML Model
  ↓
Prediction
  ↓
JSON Response
  ↓
Frontend Result Display
```

---

## Folder Structure

```text
titanic-ai-app/
├── .gitignore
├── render.yaml
├── README.md
├── ml-api/
│   ├── .env.example
│   ├── main.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── models/
│   │   └── titanic_model.joblib
│   └── tests/
│       └── test_api.py
└── frontend/
    ├── .env.example
    ├── index.html
    ├── package.json
    ├── vercel.json
    ├── vite.config.js
    ├── public/
    │   └── _redirects
    └── src/
        ├── api.js
        ├── App.jsx
        ├── App.css
        ├── index.css
        └── main.jsx
```

---

## Local Setup

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm

### 1. Backend Setup (`ml-api`)

```bash
cd ml-api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

- API Root: `http://127.0.0.1:8000`
- Health Check: `http://127.0.0.1:8000/health`
- Interactive Docs: `http://127.0.0.1:8000/docs`

### 2. Frontend Setup (`frontend`)

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

- Frontend URL: `http://localhost:5173`

### 3. Running Tests & Build Checks

Backend unit tests:

```bash
python -m unittest discover -s ml-api/tests -v
```

Frontend lint and production build:

```bash
cd frontend
npm run lint
npm run build
```

---

## Environment Variables

Do **not** commit `.env` files. Use the provided `.env.example` templates.

### Backend (`ml-api/.env.example`)

| Variable | Description | Example |
| --- | --- | --- |
| `ALLOWED_ORIGINS` | Comma-separated frontend origins allowed by CORS | `https://your-app.vercel.app` |
| `MODEL_PATH` | Optional override for the Joblib model path | `models/titanic_model.joblib` |

### Frontend (`frontend/.env.example`)

| Variable | Description | Example |
| --- | --- | --- |
| `VITE_API_BASE_URL` | Base URL of the FastAPI backend (no trailing slash) | `https://titanic-survival-api.onrender.com` |

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | API metadata and model load status |
| `GET` | `/health` | Health check (`200` when model is loaded, `503` otherwise) |
| `POST` | `/predict` | Validate passenger input and return survival prediction |
| `GET` | `/docs` | Interactive OpenAPI / Swagger documentation |

### Example Prediction Request (`POST /predict`)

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

### Example Prediction Response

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

## Deployment Instructions (Free Tier)

### Step 1: Push Project to GitHub

```bash
git init
git add .
git commit -m "Prepare Titanic Survival Predictor for production deployment"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Step 2: Deploy Backend on Render

1. Go to [Render](https://render.com) and click **New + → Blueprint** (or **Web Service**).
2. Connect your GitHub repository. Render will automatically detect `render.yaml`:
   - **Root Directory:** `ml-api`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
3. Deploy and copy your live backend URL (e.g., `https://titanic-survival-api.onrender.com`).
4. Verify `GET <BACKEND_URL>/health` returns `{"success": true, "status": "healthy", "model_loaded": true}`.

### Step 3: Deploy Frontend on Vercel (or Netlify)

1. Go to [Vercel](https://vercel.com) and click **Add New → Project**.
2. Import the same GitHub repository and configure:
   - **Root Directory:** `frontend`
   - **Framework Preset:** Vite
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Add the environment variable:
   - `VITE_API_BASE_URL` = `https://titanic-survival-api.onrender.com` (your Render URL, no trailing slash)
4. Click **Deploy** and copy your live frontend URL (e.g., `https://titanic-survival-predictor.vercel.app`).

### Step 4: Lock Down Production CORS

1. Return to your Render backend service → **Environment**.
2. Set `ALLOWED_ORIGINS` to your exact Vercel/Netlify URL (e.g., `https://titanic-survival-predictor.vercel.app`).
3. Save changes so Render restarts with your production CORS origin enabled.
4. Open the live frontend URL, submit a prediction, and confirm the result renders with no CORS errors in DevTools.
5. Update the **Live Application** section at the top of this README with your verified URLs.

---

## Known Limitations

- **Render Free-Tier Cold Starts:** Render free web services spin down after ~15 minutes of inactivity; the first request after idle may take 30–60 seconds to wake up.
- **Scikit-learn Serialization Version:** `titanic_model.joblib` was serialized with `scikit-learn 1.9.1`. If your hosting runtime installs an incompatible Scikit-learn version, re-run `python train_model.py` in that environment (requires `seaborn`).
- **Historical Dataset Scope:** Predictions reflect statistical patterns from the 1912 Titanic dataset (81.01% test accuracy on 179 samples) and are intended for educational purposes only.
