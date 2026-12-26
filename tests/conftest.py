import pytest

from registry.promote_model import promote
from registry.train_register import train_and_register
from registry.validate_model import validate
from src.config import MODEL


def pytest_configure():
    if not MODEL.exists():
        pytest.exit("Pipeline outputs are missing. Run `dvc repro` first.", returncode=2)


@pytest.fixture(scope="session")
def registry(tmp_path_factory):
    """A real MLflow registry in a temporary folder, with version 1 as champion."""
    folder = tmp_path_factory.mktemp("mlflow")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
        version = train_and_register()
        assert validate(version)
        promote(approved_by="pytest")
        yield
