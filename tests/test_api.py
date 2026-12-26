"""API tests: availability, valid and invalid inputs, missing model, metrics and live drift."""

import logging

import mlflow
import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import EXAMPLE, app
from app.monitoring import EVERY, WINDOW
from monitoring.simulate_drift import shift_sizes
from src.model import load_data, split_xy


@pytest.fixture(scope="module")
def client(registry):
    with TestClient(app) as test_client:
        yield test_client


def test_health_names_the_model(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["model"]["alias"] == "champion"


def test_valid_prediction(client):
    response = client.post("/predict", json={"features": EXAMPLE})
    assert response.status_code == 200
    body = response.json()
    assert (body["prediction"], body["label"]) == (0, "malignant")
    assert 0.5 <= body["probability"] <= 1
    assert response.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"features": EXAMPLE[:29]},
        {"features": [*EXAMPLE, 1.0]},
        {"features": ["abc", *EXAMPLE[1:]]},
        {"features": ["17.99", *EXAMPLE[1:]]},
        {"features": [None, *EXAMPLE[1:]]},
        {"features": [True, *EXAMPLE[1:]]},
        {"features": [-1.0, *EXAMPLE[1:]]},
        {"features": EXAMPLE, "unknown": 1},
    ],
)
def test_invalid_input_gets_422(client, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999"])
def test_non_finite_numbers_get_422(client, value):
    body = '{"features": [' + ",".join([value] + ["1.0"] * 29) + "]}"
    headers = {"Content-Type": "application/json"}
    assert client.post("/predict", content=body, headers=headers).status_code == 422


def test_missing_model_gives_503_and_not_a_crash(client, monkeypatch):
    monkeypatch.setitem(main.state, "model", None)
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json={"features": EXAMPLE}).status_code == 503


def test_start_without_registry(client, monkeypatch, tmp_path):
    uri = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    before = dict(main.state)
    main.load_model()
    assert main.state["model"] is None
    main.state.update(before)
    main.MODEL_LOADED.set(1)
    mlflow.set_tracking_uri(uri)  # global in MLflow: the other tests need their registry back


def test_internal_error_hides_its_details(client, monkeypatch):
    class Broken:
        feature_names_in_ = [f"f{i}" for i in range(30)]

        def predict_proba(self, _):
            raise ValueError("secret detail")

    monkeypatch.setitem(main.state, "model", Broken())
    response = client.post("/predict", json={"features": EXAMPLE})
    assert response.status_code == 500
    assert "secret" not in response.text


def test_metrics_are_exposed(client):
    client.post("/predict", json={"features": EXAMPLE})
    client.get("/does-not-exist")
    text = client.get("/metrics").text
    assert 'api_requests_total{endpoint="/predict",method="POST",status="200"}' in text
    assert 'endpoint="unmatched"' in text and "does-not-exist" not in text
    assert "api_request_duration_seconds_bucket" in text
    assert 'model_predictions_total{label="malignant"}' in text


def test_logs_are_structured_and_hide_the_input(client):
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    main.logger.addHandler(handler)
    client.post("/predict", json={"features": EXAMPLE})
    main.logger.removeHandler(handler)
    line = main.logger.handlers[0].formatter.format(records[-1])
    assert '"endpoint": "/predict"' in line and '"model_ms"' in line
    assert "1001.0" not in line


def test_live_drift(client):
    features, _ = split_xy(load_data())
    window = main.state["drift"]
    # A full window of distinct rows, ending exactly when the API recomputes the drift.
    size = WINDOW + (-(window.seen + WINDOW)) % EVERY
    sample = features.sample(size, random_state=0)

    for row in sample.to_numpy().tolist():
        client.post("/predict", json={"features": row})
    assert client.get("/drift").json()["drift_detected"] is False

    for row in shift_sizes(sample.head(WINDOW)).to_numpy().tolist():
        client.post("/predict", json={"features": row})
    report = client.get("/drift").json()
    assert report["drift_detected"] is True
    assert "mean radius" in report["drifted_features"]
