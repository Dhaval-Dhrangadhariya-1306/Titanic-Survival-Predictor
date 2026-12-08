import { useEffect, useState } from "react";
import { checkApiHealth, predictSurvival } from "./api";
import "./App.css";

const DEFAULT_FORM = {
  pclass: "3",
  sex: "male",
  age: "25",
  sibsp: "0",
  parch: "0",
  fare: "7.25",
  embarked: "S",
};

const SAMPLE_PROFILES = [
  {
    label: "1st Class Female",
    values: {
      pclass: "1",
      sex: "female",
      age: "29",
      sibsp: "0",
      parch: "0",
      fare: "85.00",
      embarked: "C",
    },
  },
  {
    label: "3rd Class Male",
    values: {
      pclass: "3",
      sex: "male",
      age: "25",
      sibsp: "0",
      parch: "0",
      fare: "7.25",
      embarked: "S",
    },
  },
  {
    label: "2nd Class Child",
    values: {
      pclass: "2",
      sex: "male",
      age: "6",
      sibsp: "1",
      parch: "2",
      fare: "26.00",
      embarked: "S",
    },
  },
];

function validateForm(values) {
  const errors = {};

  const pclass = Number(values.pclass);
  if (![1, 2, 3].includes(pclass)) {
    errors.pclass = "Select a valid passenger class (1, 2, or 3).";
  }

  if (!["male", "female"].includes(values.sex)) {
    errors.sex = "Select a valid gender.";
  }

  const age = Number(values.age);
  if (values.age === "" || Number.isNaN(age) || !Number.isFinite(age)) {
    errors.age = "Enter a valid age.";
  } else if (age < 0 || age > 120) {
    errors.age = "Age must be between 0 and 120.";
  }

  const sibsp = Number(values.sibsp);
  if (
    values.sibsp === "" ||
    Number.isNaN(sibsp) ||
    !Number.isInteger(sibsp) ||
    sibsp < 0 ||
    sibsp > 20
  ) {
    errors.sibsp = "Enter a whole number between 0 and 20.";
  }

  const parch = Number(values.parch);
  if (
    values.parch === "" ||
    Number.isNaN(parch) ||
    !Number.isInteger(parch) ||
    parch < 0 ||
    parch > 20
  ) {
    errors.parch = "Enter a whole number between 0 and 20.";
  }

  const fare = Number(values.fare);
  if (values.fare === "" || Number.isNaN(fare) || !Number.isFinite(fare)) {
    errors.fare = "Enter a valid ticket fare.";
  } else if (fare < 0 || fare > 10000) {
    errors.fare = "Ticket fare must be between 0 and 10,000.";
  }

  if (!["C", "Q", "S"].includes(values.embarked)) {
    errors.embarked = "Select a valid embarkation port.";
  }

  return errors;
}

function App() {
  const [formData, setFormData] = useState(DEFAULT_FORM);
  const [fieldErrors, setFieldErrors] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking"); // checking | online | offline

  const refreshApiStatus = async () => {
    setApiStatus("checking");
    try {
      await checkApiHealth();
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  };

  useEffect(() => {
    let active = true;

    async function verifyHealth() {
      try {
        await checkApiHealth();
        if (active) {
          setApiStatus("online");
        }
      } catch {
        if (active) {
          setApiStatus("offline");
        }
      }
    }

    verifyHealth();
    return () => {
      active = false;
    };
  }, []);

  const handleChange = (event) => {
    const { name, value } = event.target;

    setFormData((previous) => ({
      ...previous,
      [name]: value,
    }));

    if (fieldErrors[name]) {
      setFieldErrors((previous) => {
        const next = { ...previous };
        delete next[name];
        return next;
      });
    }
  };

  const applySample = (sampleValues) => {
    setFormData(sampleValues);
    setFieldErrors({});
    setError("");
    setResult(null);
  };

  const handleReset = () => {
    setFormData(DEFAULT_FORM);
    setFieldErrors({});
    setResult(null);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (loading) return;

    const validationErrors = validateForm(formData);
    if (Object.keys(validationErrors).length > 0) {
      setFieldErrors(validationErrors);
      setError("Please fix the highlighted fields before predicting.");
      return;
    }

    setFieldErrors({});
    setLoading(true);
    setResult(null);
    setError("");

    const passengerData = {
      pclass: Number(formData.pclass),
      sex: formData.sex,
      age: Number(formData.age),
      sibsp: Number(formData.sibsp),
      parch: Number(formData.parch),
      fare: Number(formData.fare),
      embarked: formData.embarked,
    };

    try {
      const data = await predictSurvival(passengerData);
      setResult(data);
      setApiStatus("online");
    } catch (err) {
      setError(err.message || "Unable to connect to the backend.");
      if (err.message?.includes("Unable to reach") || err.message?.includes("timed out")) {
        setApiStatus("offline");
      }
    } finally {
      setLoading(false);
    }
  };

  const statusMeta = {
    checking: { label: "Checking API...", className: "status-checking" },
    online: { label: "API Online", className: "status-online" },
    offline: { label: "API Offline", className: "status-offline" },
  }[apiStatus];

  const hasProbability =
    result && typeof result.survival_probability === "number";
  const probabilityPercent = hasProbability
    ? Math.round(result.survival_probability * 1000) / 10
    : null;

  return (
    <div className="page">
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <span className="eyebrow">Machine Learning Web App</span>
            <h1>Titanic Survival Predictor</h1>
            <p className="subtitle">
              Enter passenger details below to generate a live survival prediction
              powered by a trained Scikit-learn Random Forest pipeline.
            </p>
          </div>

          <div className="status-area">
            <button
              type="button"
              className={`status-badge ${statusMeta.className}`}
              onClick={refreshApiStatus}
              title="Click to re-check API status"
              aria-live="polite"
            >
              <span className="status-dot" aria-hidden="true" />
              <span>{statusMeta.label}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="dashboard">
        <section className="card form-card" aria-labelledby="form-heading">
          <div className="card-header">
            <div>
              <h2 id="form-heading">Passenger Profile</h2>
              <p className="card-desc">
                All seven features match the exact training schema of the saved model.
              </p>
            </div>
          </div>

          <div className="presets" aria-label="Sample passenger profiles">
            <span className="presets-label">Try a sample:</span>
            <div className="presets-list">
              {SAMPLE_PROFILES.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  className="preset-btn"
                  onClick={() => applySample(sample.values)}
                  disabled={loading}
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={handleSubmit} noValidate>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="pclass">Passenger Class</label>
                <select
                  id="pclass"
                  name="pclass"
                  value={formData.pclass}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.pclass)}
                >
                  <option value="1">1st Class (Upper)</option>
                  <option value="2">2nd Class (Middle)</option>
                  <option value="3">3rd Class (Lower)</option>
                </select>
                {fieldErrors.pclass && (
                  <span className="field-error">{fieldErrors.pclass}</span>
                )}
              </div>

              <div className="field">
                <label htmlFor="sex">Gender</label>
                <select
                  id="sex"
                  name="sex"
                  value={formData.sex}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.sex)}
                >
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
                {fieldErrors.sex && (
                  <span className="field-error">{fieldErrors.sex}</span>
                )}
              </div>

              <div className="field">
                <label htmlFor="age">Age (years)</label>
                <input
                  id="age"
                  type="number"
                  name="age"
                  min="0"
                  max="120"
                  step="any"
                  value={formData.age}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.age)}
                  required
                />
                {fieldErrors.age && (
                  <span className="field-error">{fieldErrors.age}</span>
                )}
              </div>

              <div className="field">
                <label htmlFor="fare">Ticket Fare (£)</label>
                <input
                  id="fare"
                  type="number"
                  name="fare"
                  min="0"
                  max="10000"
                  step="any"
                  value={formData.fare}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.fare)}
                  required
                />
                {fieldErrors.fare && (
                  <span className="field-error">{fieldErrors.fare}</span>
                )}
              </div>

              <div className="field">
                <label htmlFor="sibsp">Siblings / Spouses Aboard</label>
                <input
                  id="sibsp"
                  type="number"
                  name="sibsp"
                  min="0"
                  max="20"
                  step="1"
                  value={formData.sibsp}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.sibsp)}
                  required
                />
                {fieldErrors.sibsp && (
                  <span className="field-error">{fieldErrors.sibsp}</span>
                )}
              </div>

              <div className="field">
                <label htmlFor="parch">Parents / Children Aboard</label>
                <input
                  id="parch"
                  type="number"
                  name="parch"
                  min="0"
                  max="20"
                  step="1"
                  value={formData.parch}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.parch)}
                  required
                />
                {fieldErrors.parch && (
                  <span className="field-error">{fieldErrors.parch}</span>
                )}
              </div>

              <div className="field field-full">
                <label htmlFor="embarked">Embarkation Port</label>
                <select
                  id="embarked"
                  name="embarked"
                  value={formData.embarked}
                  onChange={handleChange}
                  disabled={loading}
                  aria-invalid={Boolean(fieldErrors.embarked)}
                >
                  <option value="S">Southampton (S)</option>
                  <option value="C">Cherbourg (C)</option>
                  <option value="Q">Queenstown (Q)</option>
                </select>
                {fieldErrors.embarked && (
                  <span className="field-error">{fieldErrors.embarked}</span>
                )}
              </div>
            </div>

            <div className="form-actions">
              <button
                type="submit"
                className="btn-primary"
                disabled={loading}
              >
                {loading && <span className="spinner" aria-hidden="true" />}
                {loading ? "Predicting..." : "Predict Survival"}
              </button>

              <button
                type="button"
                className="btn-secondary"
                onClick={handleReset}
                disabled={loading}
              >
                Reset
              </button>
            </div>
          </form>

          {error && (
            <div className="alert-error" role="alert">
              <strong>Prediction Error:</strong> {error}
            </div>
          )}
        </section>

        <aside className="side-column">
          <section
            className="card result-card"
            aria-labelledby="result-heading"
            aria-live="polite"
          >
            <h2 id="result-heading">Prediction Result</h2>

            {!result && !loading && (
              <div className="result-empty">
                <p>
                  Submit passenger details on the left to view the model&apos;s
                  survival prediction here.
                </p>
              </div>
            )}

            {loading && (
              <div className="result-loading">
                <span className="spinner spinner-dark" aria-hidden="true" />
                <p>Running inference on the saved Random Forest pipeline...</p>
              </div>
            )}

            {result && !loading && (
              <div
                className={`result-panel ${
                  result.prediction === 1 ? "survived" : "not-survived"
                }`}
              >
                <span className="result-tag">
                  {result.prediction === 1 ? "Class 1 — Survived" : "Class 0 — Did Not Survive"}
                </span>
                <h3 className="result-title">{result.result}</h3>
                <p className="result-message">{result.message}</p>

                {hasProbability && (
                  <div className="probability-block">
                    <div className="probability-header">
                      <span>Estimated Survival Probability</span>
                      <strong>{probabilityPercent.toFixed(1)}%</strong>
                    </div>
                    <div
                      className="probability-track"
                      role="progressbar"
                      aria-valuenow={probabilityPercent}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className="probability-fill"
                        style={{ width: `${probabilityPercent}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>

          <section className="card info-card" aria-labelledby="model-heading">
            <h2 id="model-heading">Model Information</h2>
            <dl className="info-list">
              <div className="info-row">
                <dt>Algorithm</dt>
                <dd>Random Forest Classifier (300 trees, max depth 6)</dd>
              </div>
              <div className="info-row">
                <dt>Dataset</dt>
                <dd>Titanic Passenger Dataset (7 input features)</dd>
              </div>
              <div className="info-row">
                <dt>Test Accuracy</dt>
                <dd>81.01% (179 test samples, stratified 80/20 split)</dd>
              </div>
              <div className="info-row">
                <dt>Preprocessing</dt>
                <dd>Median/Mode Imputation, StandardScaler, OneHotEncoder</dd>
              </div>
              <div className="info-row">
                <dt>Serving Stack</dt>
                <dd>FastAPI + Joblib + Scikit-learn Pipeline</dd>
              </div>
            </dl>
            <p className="disclaimer">
              Predictions reflect statistical patterns from historical 1912
              Titanic records and are for educational demonstration only.
            </p>
          </section>
        </aside>
      </main>
    </div>
  );
}

export default App;
