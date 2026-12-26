"""TP 6: compare distributions, then measure what the drift costs the model.

python -m monitoring.detect_drift              # tables in reports/
python -m monitoring.detect_drift --evidently  # also an Evidently HTML report
"""

import argparse
import json

import pandas as pd

from monitoring.simulate_drift import FOLDER
from monitoring.simulate_drift import main as simulate
from src.config import REPORTS, TARGET, load_params
from src.drift import SHARE_THRESHOLD, compare, drift_share
from src.model import compute_metrics, split_xy
from src.train import train_model

SCENARIOS = {
    "climate": ("climate_reference", "climate_production"),
    "breast_cancer_stable": ("breast_cancer_reference", "breast_cancer_stable"),
    "breast_cancer_drift": ("breast_cancer_reference", "breast_cancer_production"),
}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(FOLDER / f"{name}.csv")


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path) -> None:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    Report([DataDriftPreset()]).run(current, reference).save_html(str(path))


def main(evidently: bool = False) -> dict:
    simulate()
    REPORTS.mkdir(exist_ok=True)
    summary = {}
    for name, (reference_name, current_name) in SCENARIOS.items():
        reference = read(reference_name).drop(columns=TARGET, errors="ignore")
        current = read(current_name).drop(columns=TARGET, errors="ignore")
        table = compare(reference, current)
        table.round(6).to_csv(REPORTS / f"drift_{name}.csv", index=False, lineterminator="\n")
        share = drift_share(table)
        summary[name] = {
            "drifted_features": int(table["drift"].sum()),
            "features": len(table),
            "drift_share": round(share, 4),
            "max_psi": round(float(table["psi"].max()), 4),
            "drift_detected": share >= SHARE_THRESHOLD,
        }
        if evidently and name != "breast_cancer_stable":
            evidently_report(reference, current, REPORTS / f"evidently_{name}.html")

    # The labels are known here because the drift is simulated. In production they come later.
    model = train_model(read("breast_cancer_reference"), load_params("train"))
    for name, file in (
        ("breast_cancer_stable", "breast_cancer_stable"),
        ("breast_cancer_drift", "breast_cancer_production"),
    ):
        metrics = compute_metrics(model, *split_xy(read(file)))
        summary[name]["performance"] = {k: round(v, 4) for k, v in metrics.items()}
    text = json.dumps(summary, indent=2)
    (REPORTS / "drift_summary.json").write_text(text + "\n", newline="\n")
    print(text)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidently", action="store_true")
    main(parser.parse_args().evidently)
