"""TP 4, step 1: train a model, log everything needed to trace it, register a new version.

    python -m registry.train_register            # settings of params.yaml
    python -m registry.train_register --C 0.1    # another experiment, so another version
"""

import argparse
import hashlib
import os
import subprocess

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.config import MODEL_NAME, ROOT, load_params, tracking_uri
from src.model import (
    build_model,
    compute_metrics,
    cross_validation_scores,
    load_data,
    split_data,
    split_xy,
)

EXPERIMENT = "Model_Registry_Lab"


def git_commit() -> str:
    """The commit comes from the environment inside a container, where there is no Git folder."""
    if commit := os.getenv("GIT_COMMIT"):
        return commit
    try:
        command = ["git", "rev-parse", "HEAD"]
        return subprocess.run(  # noqa: S603
            command, cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train_and_register(C: float | None = None) -> str:
    prepare, train = load_params("prepare"), load_params("train")
    if C is not None:
        train["C"] = C
    data = load_data()
    train_df, test_df = split_data(data, **prepare)
    X_train, y_train = split_xy(train_df)
    X_test, y_test = split_xy(test_df)
    csv = data.to_csv(index=False, lineterminator="\n").encode()

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"logistic_regression_C={train['C']}"):
        model = build_model(train["C"], train["max_iter"], train["random_state"])
        metrics = cross_validation_scores(
            model, X_train, y_train, train["cv_folds"], train["random_state"]
        )
        model.fit(X_train, y_train)
        metrics |= compute_metrics(model, X_test, y_test)
        mlflow.log_params({"model_type": "LogisticRegression", **prepare, **train})
        mlflow.log_metrics(metrics)
        # The md5 is the one DVC stores for data/raw/breast_cancer.csv in dvc.lock.
        data_md5 = hashlib.md5(csv, usedforsecurity=False).hexdigest()
        mlflow.set_tags({"git_commit": git_commit(), "data_md5": data_md5})
        # Reference distribution for drift detection, stored inside the model it belongs to.
        reference = ROOT / "models/reference.csv"
        reference.parent.mkdir(exist_ok=True)
        X_train.to_csv(reference, index=False, lineterminator="\n")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train.head(2),
            extra_files=[str(reference)],
        )
    version = mlflow.register_model(info.model_uri, MODEL_NAME).version
    MlflowClient().set_model_version_tag(MODEL_NAME, version, "validation_status", "pending")
    print(
        f"Registered {MODEL_NAME} version {version}: C={train['C']}, "
        f"accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
        f"CV F1={metrics['cv_f1']:.4f}"
    )
    return str(version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--C", type=float, help="regularisation, overrides params.yaml")
    train_and_register(parser.parse_args().C)
