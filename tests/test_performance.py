"""Quality gate: the CI fails when the trained model is below the acceptance policy."""

import json

import joblib
import pandas as pd
import pytest

from src.config import MODEL, REPORTS, TEST, load_params
from src.model import compute_metrics, split_xy


@pytest.fixture(scope="module")
def metrics():
    return json.loads((REPORTS / "metrics.json").read_text())


def test_metrics_belong_to_the_saved_model(metrics):
    assert compute_metrics(joblib.load(MODEL), *split_xy(pd.read_csv(TEST))) == pytest.approx(
        metrics
    )


@pytest.mark.parametrize(
    ("metric", "threshold"),
    [
        ("accuracy", "min_accuracy"),
        ("f1_score", "min_f1"),
        ("recall_malignant", "min_recall_malignant"),
    ],
)
def test_minimum_performance(metrics, metric, threshold):
    assert metrics[metric] >= load_params("validate")[threshold]
