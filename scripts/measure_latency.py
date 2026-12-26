"""TP 5: measure the latency and the availability of /predict, one request at a time.

    python -m scripts.measure_latency --requests 500
"""

import argparse
import json
import time

import httpx
import numpy as np

from app.main import EXAMPLE


def measure(url: str, requests: int) -> dict:
    durations, errors = [], 0
    with httpx.Client(base_url=url, timeout=10) as client:
        for _ in range(10):  # warm-up, not measured
            client.post("/predict", json={"features": EXAMPLE})
        begin = time.perf_counter()
        for _ in range(requests):
            start = time.perf_counter()
            try:
                errors += client.post("/predict", json={"features": EXAMPLE}).status_code != 200
            except httpx.HTTPError:
                errors += 1
            durations.append((time.perf_counter() - start) * 1000)
        total = time.perf_counter() - begin
    p50, p95, p99 = np.percentile(durations, [50, 95, 99])
    return {
        "requests": requests,
        "mean_ms": round(float(np.mean(durations)), 2),
        "median_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "p99_ms": round(float(p99), 2),
        "requests_per_second": round(requests / total, 1),
        "availability_percent": round(100 * (1 - errors / requests), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(measure(args.url, args.requests), indent=2))
