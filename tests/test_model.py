"""Unit and integration tests of the model."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.config import MODEL, TARGET, TEST, TRAIN, load_params
from src.model import build_model, compute_metrics, load_data, split_data, split_xy
from src.train import train_model


@pytest.fixture(scope="module")
def saved_model():
    return joblib.load(MODEL)


def test_data_shape():
    X, y = split_xy(load_data())
    assert X.shape == (569, 30)
    assert len(y) == 569


def test_split_is_reproducible():
    first = split_data(load_data(), 0.2, 42)
    second = split_data(load_data(), 0.2, 42)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_saved_model_predictions(saved_model):
    X, _ = split_xy(pd.read_csv(TEST))
    predictions = saved_model.predict(X)
    probabilities = saved_model.predict_proba(X)
    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_training_twice_gives_the_same_model(saved_model):
    again = train_model(pd.read_csv(TRAIN), load_params("train"))
    assert np.allclose(again["classifier"].coef_, saved_model["classifier"].coef_)


def test_scaler_learned_from_the_training_set_only(saved_model):
    train = pd.read_csv(TRAIN).drop(columns=TARGET)
    assert np.allclose(saved_model["scaler"].mean_, train.mean())
    assert not np.allclose(saved_model["scaler"].mean_, load_data().drop(columns=TARGET).mean())


def test_regularisation_changes_the_model():
    X, y = split_xy(load_data())
    weak, strong = build_model(C=10).fit(X, y), build_model(C=0.001).fit(X, y)
    assert abs(weak["classifier"].coef_).sum() > abs(strong["classifier"].coef_).sum()


def test_metrics_on_a_known_case():
    X, y = pd.DataFrame({"x": range(4)}), pd.Series([0, 1, 1, 1])
    always_benign = DummyClassifier(strategy="constant", constant=1).fit(X, y)
    metrics = compute_metrics(always_benign, X, y)
    assert metrics["accuracy"] == 0.75
    assert metrics["recall"] == 1  # looks perfect...
    assert metrics["recall_malignant"] == 0  # ...and misses every cancer
    assert metrics["missed_malignant"] == 1
