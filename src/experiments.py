"""TP 1: compare a trivial baseline and several models, and track every run with MLflow.

python -m src.experiments
"""

import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import load_params, tracking_uri
from src.model import build_model, cross_validation_scores, load_data, split_data, split_xy

EXPERIMENT = "TP1_Experiments"


def candidates(seed: int) -> dict:
    models = {
        "baseline_majority_class": (DummyClassifier(), {}),
        "random_forest": (RandomForestClassifier(200, random_state=seed), {"n_estimators": 200}),
    }
    for c in (0.01, 0.1, 1.0, 10.0):
        models[f"logistic_regression_C={c}"] = (build_model(C=c, random_state=seed), {"C": c})
    return models


def run_experiments() -> list[dict]:
    prepare, train = load_params("prepare"), load_params("train")
    train_df, _ = split_data(load_data(), **prepare)  # the test set is not used to choose a model
    X, y = split_xy(train_df)

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    rows = []
    for name, (model, params) in candidates(train["random_state"]).items():
        scores = cross_validation_scores(model, X, y, train["cv_folds"], train["random_state"])
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name.split("=")[0], "rows": len(X), **params, **prepare})
            mlflow.log_param("cv_folds", train["cv_folds"])
            mlflow.log_metrics(scores)
        rows.append({"model": name, **scores})
    return sorted(rows, key=lambda row: -row["cv_f1"])


if __name__ == "__main__":
    print(f"{'model':32} {'CV F1':>8} {'std':>8} {'CV acc':>8}")
    for row in run_experiments():
        print(
            f"{row['model']:32} {row['cv_f1']:8.4f} "
            f"{row['cv_f1_std']:8.4f} {row['cv_accuracy']:8.4f}"
        )
