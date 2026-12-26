"""Logs, Prometheus metrics and live drift window of the API."""

import json
import logging
import sys
import threading
from collections import deque

import pandas as pd
from prometheus_client import Counter, Gauge, Histogram

from src.drift import SHARE_THRESHOLD, compare, drift_share

WINDOW = 100  # predictions compared with the reference
EVERY = 20  # recompute after this many new predictions

REQUESTS = Counter("api_requests_total", "Total API requests", ["method", "endpoint", "status"])
LATENCY = Histogram(
    "api_request_duration_seconds",
    "Request processing duration",
    ["endpoint"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PREDICTIONS = Counter("model_predictions_total", "Predictions by class", ["label"])
MODEL_LOADED = Gauge("model_loaded", "1 when a model is in memory")
MODEL_VERSION = Gauge("model_version", "Registry version being served")
DRIFT_SHARE = Gauge("data_drift_share", "Share of features in drift over the live window")
DRIFT_PSI = Gauge("data_drift_psi", "Population Stability Index by feature", ["feature"])
DRIFT_ROWS = Gauge("data_drift_window_rows", "Rows in the live window")


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Input features are never logged: in real life they are health data."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def build_logger(level: str) -> logging.Logger:
    logger = logging.getLogger("ml-api")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


class DriftWindow:
    """Last WINDOW inputs, compared with the training data of the served model."""

    def __init__(self, reference: pd.DataFrame):
        self.reference = reference
        self.rows: deque = deque(maxlen=WINDOW)
        self.seen = 0
        self.report: dict | None = None
        self.lock = threading.Lock()  # FastAPI runs the endpoints in several threads

    def add(self, features: list[float]) -> None:
        with self.lock:
            self.rows.append(features)
            self.seen += 1
            DRIFT_ROWS.set(len(self.rows))
            if len(self.rows) < WINDOW or self.seen % EVERY:
                return
            current = pd.DataFrame(list(self.rows), columns=self.reference.columns)
            table = compare(self.reference, current)
            share = drift_share(table)
            self.report = {
                "rows": len(current),
                "drift_share": share,
                "drift_detected": share >= SHARE_THRESHOLD,
                "drifted_features": table.loc[table["drift"], "feature"].tolist(),
            }
            DRIFT_SHARE.set(share)
            for name, value in zip(table["feature"], table["psi"], strict=True):
                DRIFT_PSI.labels(name).set(value)
