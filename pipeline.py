"""TP 7: the whole chain in one command. Any failing step stops the next ones.

    python pipeline.py --approved-by "name"                    # no Docker needed
    python pipeline.py --approved-by "name" --deploy compose   # with the Compose stack running
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time

import httpx

from registry.promote_model import promote
from registry.train_register import train_and_register
from registry.validate_model import validate
from scripts.smoke_test import run_smoke_tests
from src.config import REPORTS, ROOT, load_params


def step(number: int, title: str) -> None:
    print(f"\n=== Step {number}: {title} ===", flush=True)


def run(*command: str) -> None:
    subprocess.run(command, cwd=ROOT, check=True)  # noqa: S603


def wait_until_healthy(url: str, version: str, timeout: int = 90) -> None:
    """Healthy is not enough: the API must serve the version that was just promoted."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/health", timeout=5)
            if response.status_code == 200 and response.json()["model"]["version"] == version:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{url} does not serve version {version} after {timeout} s")


def deploy_and_test(version: str, target: str) -> None:
    if target == "compose":
        run("docker", "compose", "restart", "api")
        url, server = f"http://localhost:{os.getenv('API_PORT', '8000')}", None
    else:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        command = [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)]
        server = subprocess.Popen(  # noqa: S603
            [*command, "--log-level", "warning", "--no-access-log"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
    try:
        wait_until_healthy(url, version)
        if not run_smoke_tests(url):
            raise RuntimeError("Smoke tests failed")
    finally:
        if server:
            server.terminate()
            server.wait(10)


def run_pipeline(approved_by: str, target: str) -> None:
    if target == "compose":
        os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
    step(1, "data, quality gate, training and evaluation (DVC)")
    run(sys.executable, "-m", "dvc", "repro")
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    if metrics["f1_score"] < load_params("validate")["min_f1"]:
        raise RuntimeError("Model validation failed")
    step(2, "automated tests")
    run(sys.executable, "-m", "pytest", "-q")
    step(3, "registration in MLflow")
    version = train_and_register()
    step(4, "acceptance policy")
    if not validate(version):
        raise RuntimeError(f"Version {version} rejected: the champion stays in place")
    step(5, "promotion")
    promote(approved_by)
    step(6, f"deployment ({target}) and smoke tests")
    try:
        deploy_and_test(version, target)
    except Exception:
        print("Deployment failed: restoring the previous champion", flush=True)
        try:
            promote(f"{approved_by} (automatic rollback)", rollback=True)
            if target == "compose":
                run("docker", "compose", "restart", "api")
        except RuntimeError as error:
            print(f"No rollback possible: {error}", flush=True)
        raise
    print("\nPipeline completed successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-by", required=True, help="who approves the promotion")
    parser.add_argument("--deploy", choices=("local", "compose"), default="local")
    args = parser.parse_args()
    run_pipeline(args.approved_by, args.deploy)
