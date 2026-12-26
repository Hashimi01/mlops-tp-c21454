"""TP 4, step 3: controlled promotion and rollback.

python -m registry.promote_model --approved-by "name"              # candidate -> champion
python -m registry.promote_model --rollback --approved-by "name"   # previous  -> champion
"""

import argparse
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient

from registry.validate_model import version_by_alias
from src.config import MODEL_NAME, tracking_uri


def promote(approved_by: str, rollback: bool = False) -> str:
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    source = "previous" if rollback else "candidate"
    target = version_by_alias(client, source)
    if target is None:
        raise RuntimeError(f"No version has the alias {source}: nothing to promote")
    if target.tags.get("validation_status") != "passed":
        raise RuntimeError(f"Version {target.version} has not passed validation")
    champion = version_by_alias(client, "champion")
    if champion and champion.version == target.version:
        print(f"Version {target.version} is already the champion")
        return str(target.version)

    if champion:
        client.set_registered_model_alias(MODEL_NAME, "previous", champion.version)
    client.set_registered_model_alias(MODEL_NAME, "champion", target.version)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(MODEL_NAME, target.version, "approved_by", approved_by)
    client.set_model_version_tag(MODEL_NAME, target.version, "promoted_at", now)

    # Prove that the alias points to a model that loads, as the API will do.
    mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    before = f"version {champion.version}" if champion else "none"
    print(
        f"{'Rollback' if rollback else 'Promotion'}: champion {before} -> version {target.version}"
    )
    return str(target.version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-by", required=True, help="who takes responsibility")
    parser.add_argument("--rollback", action="store_true", help="restore the previous champion")
    args = parser.parse_args()
    promote(args.approved_by, args.rollback)
