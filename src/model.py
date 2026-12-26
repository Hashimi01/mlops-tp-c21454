"""Data loading, model definition and metrics. No side effects: everything here is unit tested."""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import TARGET


def load_data() -> pd.DataFrame:
    """Breast Cancer Wisconsin (Diagnostic): 569 rows, 30 numeric features, one target."""
    return load_breast_cancer(as_frame=True).frame


def split_data(df: pd.DataFrame, test_size: float, random_state: int):
    """Stratified split, done before any transformation is fitted."""
    return train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )


def split_xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET]


def build_model(C: float = 1.0, max_iter: int = 1000, random_state: int = 42) -> Pipeline:
    """The scaler lives inside the pipeline, so it only ever learns from training rows."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)),
        ]
    )


def cross_validation_scores(model, X, y, folds: int, random_state: int) -> dict[str, float]:
    """Scores used to compare models. They come from the training set only, never from the test set."""
    splitter = StratifiedKFold(folds, shuffle=True, random_state=random_state)
    scores = cross_validate(model, X, y, cv=splitter, scoring=("f1", "accuracy"))
    return {
        "cv_f1": float(scores["test_f1"].mean()),
        "cv_f1_std": float(scores["test_f1"].std()),
        "cv_accuracy": float(scores["test_accuracy"].mean()),
    }


def compute_metrics(model, X, y) -> dict[str, float]:
    """Course metrics (positive class: benign) plus the ones that matter medically.

    Class 0 is malignant, so `recall` says nothing about missed cancers. `recall_malignant` does.
    """
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions)),
        "f1_score": float(f1_score(y, predictions)),
        "recall_malignant": float(recall_score(y, predictions, pos_label=0)),
        "roc_auc": float(roc_auc_score(y, model.predict_proba(X)[:, 1])),
        "missed_malignant": int(confusion_matrix(y, predictions, labels=[0, 1])[0, 1]),
    }
