"""TP 6: send normal then drifted traffic to a running API, and check the live detection.

    python -m scripts.simulate_traffic --prometheus http://localhost:9090
"""

import argparse
import sys
import time

import httpx

from monitoring.simulate_drift import shift_sizes
from src.config import load_params
from src.model import load_data, split_data, split_xy


def send(client: httpx.Client, features) -> dict:
    for row in features.to_numpy().tolist():
        client.post("/predict", json={"features": row}).raise_for_status()
    return client.get("/drift").json()


def wait_for_alert(url: str, name: str, timeout: int = 120) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alerts = httpx.get(f"{url}/api/v1/alerts").json()["data"]["alerts"]
        if any(a["labels"]["alertname"] == name and a["state"] == "firing" for a in alerts):
            return True
        time.sleep(3)
    return False


def main(url: str, prometheus: str | None) -> bool:
    _, test = split_data(load_data(), **load_params("prepare"))
    features, _ = split_xy(test)
    features = features.head(100)  # one full window for each phase
    with httpx.Client(base_url=url, timeout=10) as client:
        # Two passes: the window may still hold other requests, and the check runs every 20 rows.
        send(client, features)
        normal = send(client, features)
        print("Normal traffic: ", normal)
        send(client, shift_sizes(features))
        drifted = send(client, shift_sizes(features))
        print("Drifted traffic:", drifted)
    success = not normal["drift_detected"] and drifted["drift_detected"]
    if prometheus:
        firing = wait_for_alert(prometheus, "DataDrift")
        print("Prometheus alert DataDrift:", "firing" if firing else "NOT firing")
        success &= firing
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--prometheus", help="also wait for the DataDrift alert on this server")
    args = parser.parse_args()
    sys.exit(0 if main(args.url, args.prometheus) else 1)
