"""TP 5 and TP 6: inference API serving the champion of the MLflow registry.

    uvicorn app.main:app --port 8000
"""

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from app.monitoring import (
    LATENCY,
    MODEL_LOADED,
    MODEL_VERSION,
    PREDICTIONS,
    REQUESTS,
    WINDOW,
    DriftWindow,
    build_logger,
)
from src.config import LABELS, MODEL_NAME, tracking_uri

MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
# Fail fast when the registry is down: the default is several minutes of silent retries.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

logger = build_logger(os.getenv("LOG_LEVEL", "INFO"))
state: dict = {"model": None, "info": None, "drift": None}


def load_model() -> None:
    """Load the model once, at start-up. A failure leaves the API up and answering 503."""
    state.update(model=None, info=None, drift=None)
    MODEL_LOADED.set(0)
    try:
        mlflow.set_tracking_uri(tracking_uri())
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        # The number, not the alias: the alias could move between the two calls.
        path = mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{version.version}")
        model = mlflow.sklearn.load_model(path)  # pyfunc would hide predict_proba
        reference = pd.read_csv(next(Path(path).rglob("reference.csv")))
    except Exception:
        logger.exception("Model loading failed")
        return
    info = {
        "name": MODEL_NAME,
        "version": str(version.version),
        "alias": MODEL_ALIAS,
        "run_id": version.run_id,
    }
    state.update(model=model, info=info, drift=DriftWindow(reference))
    MODEL_LOADED.set(1)
    MODEL_VERSION.set(int(version.version))
    logger.info("Model loaded", extra={"fields": info})


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Breast Cancer Inference API",
    version="1.0.0",
    description="Teaching service. **Not a medical device: do not use it for a diagnosis.**",
    lifespan=lifespan,
)

Measure = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]
EXAMPLE = [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]  # fmt: skip


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {"features": EXAMPLE}})
    features: list[Measure] = Field(
        min_length=30, max_length=30, description="30 measures, in the order of scikit-learn"
    )


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float = Field(description="Estimated probability of the predicted class")
    model_version: str


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.perf_counter()
    request_id = uuid.uuid4().hex
    request.state.model_ms = None
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration = time.perf_counter() - start
        # The route template, not the raw path: unknown URLs must not create endless time series.
        endpoint = getattr(request.scope.get("route"), "path", "unmatched")
        REQUESTS.labels(request.method, endpoint, str(status)).inc()
        LATENCY.labels(endpoint).observe(duration)
        fields = {
            "request_id": request_id,
            "method": request.method,
            "endpoint": endpoint,
            "status": status,
            "latency_ms": round(duration * 1000, 2),
        }
        if request.state.model_ms is not None:  # where the time went: model or HTTP layer
            fields["model_ms"] = request.state.model_ms
        logger.log(40 if status >= 500 else 20, "request", extra={"fields": fields})


@app.exception_handler(RequestValidationError)
async def invalid_input(_: Request, error: RequestValidationError):
    """422 without echoing the input: it may be sensitive, and NaN cannot be written in JSON."""
    details = [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]
    return JSONResponse({"detail": details}, status_code=422)


def loaded_model():
    if state["model"] is None:
        raise HTTPException(503, "Model unavailable")
    return state["model"]


@app.get("/")
def home():
    return {"message": "ML API is running", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    loaded_model()
    return {"status": "healthy", "model": state["info"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    model = loaded_model()
    start = time.perf_counter()
    try:
        row = pd.DataFrame([payload.features], columns=model.feature_names_in_)
        probabilities = model.predict_proba(row)[0]
        prediction = int(model.classes_[probabilities.argmax()])
        state["drift"].add(payload.features)
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed") from error  # details stay in the logs
    request.state.model_ms = round((time.perf_counter() - start) * 1000, 2)
    PREDICTIONS.labels(LABELS[prediction]).inc()
    return PredictionResponse(
        prediction=prediction,
        label=LABELS[prediction],
        probability=float(probabilities.max()),
        model_version=state["info"]["version"],
    )


@app.get("/drift")
def drift():
    """Latest comparison between the live window and the training data."""
    loaded_model()
    window = state["drift"]
    if window.report is None:
        return {"status": "collecting", "rows": len(window.rows), "needed": WINDOW}
    return {"status": "ready", **window.report}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
