"""Titanic Survival Prediction API (FastAPI + Joblib + Scikit-learn)."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("titanic-api")

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "titanic_model.joblib"
)

EXPECTED_FEATURES = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
]

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def get_allowed_origins() -> list[str]:
    """Parse comma-separated CORS origins from ALLOWED_ORIGINS env var."""
    raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw_origins:
        return DEFAULT_ALLOWED_ORIGINS

    origins = [
        origin.strip().rstrip("/")
        for origin in raw_origins.split(",")
        if origin.strip()
    ]
    return origins or DEFAULT_ALLOWED_ORIGINS


def get_model_path() -> Path:
    """Resolve model path from MODEL_PATH env var or project-relative default."""
    env_path = os.getenv("MODEL_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_MODEL_PATH


# Global model state loaded once on startup
model: Any = None
model_load_error: Optional[str] = None


def load_trained_model(model_path: Optional[Path] = None) -> bool:
    """Load the saved Joblib pipeline once and record status gracefully."""
    global model, model_load_error

    target_path = model_path or get_model_path()
    try:
        if not target_path.exists():
            raise FileNotFoundError(f"Model file not found: {target_path}")

        loaded = joblib.load(target_path)
        model = loaded
        model_load_error = None
        logger.info("Titanic ML model loaded successfully from %s", target_path)
        return True
    except Exception as exc:
        model = None
        model_load_error = str(exc)
        logger.error("Failed to load Titanic ML model from %s: %s", target_path, exc)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_trained_model()
    yield
    logger.info("Titanic Survival Prediction API shutting down...")


app = FastAPI(
    title="Titanic Survival Prediction API",
    description=(
        "Predict Titanic passenger survival using a trained Scikit-learn "
        "Random Forest pipeline."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

allowed_origins = get_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


class PassengerData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pclass: Literal[1, 2, 3] = Field(
        ...,
        description="Passenger ticket class: 1 (First), 2 (Second), or 3 (Third).",
    )
    sex: Literal["male", "female"] = Field(
        ...,
        description="Passenger gender: 'male' or 'female'.",
    )
    age: float = Field(
        ...,
        ge=0,
        le=120,
        allow_inf_nan=False,
        description="Passenger age in years (0 to 120).",
    )
    sibsp: int = Field(
        ...,
        ge=0,
        le=20,
        description="Number of siblings or spouses aboard (0 to 20).",
    )
    parch: int = Field(
        ...,
        ge=0,
        le=20,
        description="Number of parents or children aboard (0 to 20).",
    )
    fare: float = Field(
        ...,
        ge=0,
        le=10000,
        allow_inf_nan=False,
        description="Ticket fare paid in British pounds (0 to 10000).",
    )
    embarked: Literal["C", "Q", "S"] = Field(
        ...,
        description="Port of embarkation: 'C' (Cherbourg), 'Q' (Queenstown), 'S' (Southampton).",
    )

    @field_validator("pclass", "age", "sibsp", "parch", "fare", mode="before")
    @classmethod
    def reject_booleans(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid numeric inputs.")
        return value


class RootResponse(BaseModel):
    success: bool
    name: str
    version: str
    message: str
    model_loaded: bool
    docs_url: str
    health_url: str


class HealthResponse(BaseModel):
    success: bool
    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    success: bool
    prediction: int
    result: Literal["Survived", "Did Not Survive"]
    survival_probability: Optional[float] = None
    message: str


@app.get("/", response_model=RootResponse)
def home() -> RootResponse:
    return RootResponse(
        success=True,
        name="Titanic Survival Prediction API",
        version=app.version,
        message="Titanic Survival Prediction API is running.",
        model_loaded=model is not None,
        docs_url="/docs",
        health_url="/health",
    )


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    if model is None:
        detail = "Machine learning model is not loaded."
        if model_load_error:
            detail = f"{detail} Reason: {model_load_error}"
        raise HTTPException(status_code=503, detail=detail)

    return HealthResponse(
        success=True,
        status="healthy",
        model_loaded=True,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_survival(passenger: PassengerData) -> PredictionResponse:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Machine learning model is not loaded. Service is unavailable.",
        )

    try:
        payload = passenger.model_dump()
        input_data = pd.DataFrame([payload], columns=EXPECTED_FEATURES)

        prediction = int(model.predict(input_data)[0])

        survival_probability: Optional[float] = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = list(getattr(model, "classes_", [0, 1]))
            if 1 in classes:
                survival_probability = round(float(probabilities[classes.index(1)]), 4)

        if prediction == 1:
            result: Literal["Survived", "Did Not Survive"] = "Survived"
            message = "The passenger is predicted to have survived."
        else:
            result = "Did Not Survive"
            message = "The passenger is predicted not to have survived."

        return PredictionResponse(
            success=True,
            prediction=prediction,
            result=result,
            survival_probability=survival_probability,
            message=message,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        ) from exc
