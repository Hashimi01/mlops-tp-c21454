"""TP 4, step 2: apply the acceptance policy of params.yaml. Only a passing version becomes candidate.

    python -m registry.validate_model               # latest version
    python -m registry.validate_model --version 2
Exit code 1 when the version is rejected, so a pipeline stops here.
"""

import argparse
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import MODEL_NAME, load_params, tracking_uri


def acceptance_checks(metrics: dict, champion: dict | None, policy: dict) -> dict[str, bool]:
    """Fixed thresholds on the test set, then no regression against the champion in cross-validation.

    Versions are compared on cross-validation scores: choosing the version with the best test score
    would turn the test set into a selection tool.
    """
    checks = {
        "accuracy": metrics["accuracy"] >= policy["min_accuracy"],
        "f1_score": metrics["f1_score"] >= policy["min_f1"],
        "recall_malignant": metrics["recall_malignant"] >= policy["min_recall_malignant"],
    }
    if champion is not None:
        checks["no_regression_vs_champion"] = (
            metrics["cv_f1"] >= champion["cv_f1"] - policy["max_cv_f1_drop"]
        )
    return checks


def version_by_alias(client: MlflowClient, alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as error:
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise  # a server problem must not look like "no champion"


def validate(version: str | None = None) -> bool:
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"No registered version of {MODEL_NAME}")
    if version is None:
        version = max(versions, key=lambda v: int(v.version)).version
    target = client.get_model_version(MODEL_NAME, str(version))
    metrics = client.get_run(target.run_id).data.metrics
    champion = version_by_alias(client, "champion")
    champion_metrics = client.get_run(champion.run_id).data.metrics if champion else None

    policy = load_params("validate")
    checks = acceptance_checks(metrics, champion_metrics, policy)
    print(f"Version {version} against {f'champion {champion.version}' if champion else 'no champion'}")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    accepted = all(checks.values())
    status = "passed" if accepted else "rejected"
    client.set_model_version_tag(MODEL_NAME, str(version), "validation_status", status)
    if accepted:
        client.set_registered_model_alias(MODEL_NAME, "candidate", str(version))
        print(f"Validation passed: alias candidate -> version {version}")
    else:
        print("Validation failed: promotion rejected, aliases unchanged")
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version")
    sys.exit(0 if validate(parser.parse_args().version) else 1)
