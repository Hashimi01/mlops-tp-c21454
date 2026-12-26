"""Paths and settings shared by every step."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/breast_cancer.csv"
TRAIN = ROOT / "data/processed/train.csv"
TEST = ROOT / "data/processed/test.csv"
MODEL = ROOT / "models/model.joblib"
REPORTS = ROOT / "reports"

TARGET = "target"
LABELS = {0: "malignant", 1: "benign"}  # encoding used by scikit-learn
MODEL_NAME = os.getenv("MODEL_NAME", "BreastCancerClassifier")


def load_params(section: str) -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))[section]


def tracking_uri() -> str:
    """MLflow address: a server when the variable is set, a local SQLite file otherwise."""
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
