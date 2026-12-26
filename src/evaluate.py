"""TP 2, stage 5: evaluate the trained model on the held-out test set."""

import json

import joblib
import pandas as pd

from src.config import MODEL, REPORTS, TEST
from src.model import compute_metrics, split_xy

if __name__ == "__main__":
    metrics = compute_metrics(joblib.load(MODEL), *split_xy(pd.read_csv(TEST)))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", newline="\n")
    print(json.dumps(metrics, indent=2))
