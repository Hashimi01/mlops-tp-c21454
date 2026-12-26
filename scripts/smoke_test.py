"""TP 5: check a running API from the outside.

    python -m scripts.smoke_test --url http://localhost:8000
"""

import argparse
import sys

import httpx

from app.main import EXAMPLE

CASES = [
    # name, method, path, body, expected status
    ("Health check", "GET", "/health", None, 200),
    ("Documentation", "GET", "/docs", None, 200),
    ("Metrics", "GET", "/metrics", None, 200),
    ("Valid input", "POST", "/predict", {"features": EXAMPLE}, 200),
    ("Too short input", "POST", "/predict", {"features": EXAMPLE[:5]}, 422),
    ("Wrong type", "POST", "/predict", {"features": ["abc", *EXAMPLE[1:]]}, 422),
    ("Negative measure", "POST", "/predict", {"features": [-1.0, *EXAMPLE[1:]]}, 422),
    ("Missing field", "POST", "/predict", {}, 422),
]


def run_smoke_tests(url: str) -> bool:
    print("| Test | Expected | Received | Result |")
    print("|---|---|---|---|")
    success = True
    with httpx.Client(base_url=url, timeout=10) as client:
        for name, method, path, body, expected in CASES:
            response = client.request(method, path, json=body)
            passed = response.status_code == expected
            if name == "Valid input" and passed:
                passed = response.json()["label"] == "malignant"  # known diagnosis of this row
            success &= passed
            result = "PASS" if passed else "FAIL"
            print(f"| {name} | {expected} | {response.status_code} | {result} |")
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    sys.exit(0 if run_smoke_tests(parser.parse_args().url) else 1)
