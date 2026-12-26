"""Print every version with its metrics, status and aliases (text proof of the registry state)."""

import mlflow
from mlflow import MlflowClient

from src.config import MODEL_NAME, tracking_uri


def show() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    aliases = client.get_registered_model(MODEL_NAME).aliases
    print("| Version | C | Accuracy | F1 | Malignant recall | CV F1 | Status | Aliases |")
    print("|---|---|---|---|---|---|---|---|")
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    for version in sorted(versions, key=lambda v: int(v.version)):
        run = client.get_run(version.run_id).data
        names = ", ".join(sorted(a for a, v in aliases.items() if str(v) == str(version.version)))
        scores = " | ".join(
            f"{run.metrics[m]:.4f}" for m in ("accuracy", "f1_score", "recall_malignant", "cv_f1")
        )
        status = version.tags.get("validation_status", "pending")
        print(f"| {version.version} | {run.params['C']} | {scores} | {status} | {names or '-'} |")


if __name__ == "__main__":
    show()
