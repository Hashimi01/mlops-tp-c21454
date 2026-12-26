"""One-shot Compose service: give an empty registry its first champion, and leave others alone."""

from mlflow import MlflowClient, set_tracking_uri

from registry.promote_model import promote
from registry.train_register import train_and_register
from registry.validate_model import validate, version_by_alias
from src.config import tracking_uri

if __name__ == "__main__":
    set_tracking_uri(tracking_uri())
    if champion := version_by_alias(MlflowClient(), "champion"):
        print(f"Champion already present: version {champion.version}")
    else:
        if not validate(train_and_register()):
            raise SystemExit("The first model does not meet the acceptance policy")
        promote(approved_by="compose-bootstrap")
