"""Integration tests of TP 4 against a real MLflow registry."""

import mlflow
import pytest
import yaml
from mlflow import MlflowClient

from registry.promote_model import promote
from registry.train_register import train_and_register
from registry.validate_model import acceptance_checks, validate, version_by_alias
from src.config import MODEL_NAME, ROOT, load_params

GOOD = {"accuracy": 0.95, "f1_score": 0.95, "recall_malignant": 0.95, "cv_f1": 0.95}


@pytest.mark.parametrize("metric", ["accuracy", "f1_score", "recall_malignant"])
def test_policy_rejects_one_weak_metric(metric):
    checks = acceptance_checks({**GOOD, metric: 0.89}, None, load_params("validate"))
    assert [name for name, passed in checks.items() if not passed] == [metric]


def test_policy_rejects_a_regression():
    policy = load_params("validate")
    assert all(acceptance_checks(GOOD, {"cv_f1": 0.954}, policy).values())
    assert not all(acceptance_checks(GOOD, {"cv_f1": 0.97}, policy).values())


def aliases():
    client = MlflowClient()
    found = {a: version_by_alias(client, a) for a in ("candidate", "champion", "previous")}
    return {alias: str(version.version) for alias, version in found.items() if version}


def test_life_cycle(registry):
    assert aliases() == {"candidate": "1", "champion": "1"}

    # A useless model gets a version number, but no alias.
    bad = train_and_register(C=1e-6)
    assert bad == "2"
    assert not validate()
    assert aliases() == {"candidate": "1", "champion": "1"}

    # A good one becomes candidate, then champion only after an explicit promotion.
    good = train_and_register(C=0.5)
    assert validate(good)
    assert aliases() == {"candidate": "3", "champion": "1"}
    promote(approved_by="pytest")
    assert aliases() == {"candidate": "3", "champion": "3", "previous": "1"}
    promote(approved_by="pytest")  # a second promotion must not lose the way back
    assert aliases()["previous"] == "1"

    promote(approved_by="pytest", rollback=True)
    assert aliases()["champion"] == "1"


def test_unvalidated_version_cannot_be_promoted(registry):
    client = MlflowClient()
    version = train_and_register()
    before = version_by_alias(client, "candidate").version
    client.set_registered_model_alias(MODEL_NAME, "candidate", version)
    with pytest.raises(RuntimeError, match="has not passed validation"):
        promote(approved_by="pytest")
    client.set_registered_model_alias(MODEL_NAME, "candidate", before)


def test_run_is_traceable(registry):
    version = version_by_alias(MlflowClient(), "champion")
    run = mlflow.get_run(version.run_id).data
    assert {"C", "random_state", "test_size"} <= set(run.params)
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
    assert run.tags["data_md5"] == lock["stages"]["ingest"]["outs"][0]["md5"]
    assert run.tags["git_commit"]
