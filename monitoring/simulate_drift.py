"""TP 6: write reference and simulated production data for two scenarios.

- climate: the example of the course (temperature rises, humidity falls);
- breast_cancer: the data of the served model. A badly calibrated imaging device reads every size
  25% too large. The patients and their diagnoses do not change, only the measures do.

    python -m monitoring.simulate_drift
"""

import numpy as np
import pandas as pd

from src.config import ROOT, load_params
from src.model import load_data, split_data

FOLDER = ROOT / "data/drift"
SIZE_WORDS = ("radius", "perimeter", "area")
FACTOR = 1.25


def shift_sizes(df: pd.DataFrame, factor: float = FACTOR) -> pd.DataFrame:
    shifted = df.copy()
    columns = [c for c in df.columns if c.split()[-1] in SIZE_WORDS or c.split()[0] in SIZE_WORDS]
    shifted[columns] = shifted[columns] * factor
    return shifted


def climate(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    def sample(temperature, humidity):
        return pd.DataFrame(
            {
                "temperature": rng.normal(*temperature, 1000),
                "humidity": rng.normal(*humidity, 1000),
            }
        )

    return sample((28, 3), (60, 8)), sample((35, 4), (48, 10))


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    train, test = split_data(load_data(), **load_params("prepare"))
    reference, production = climate(np.random.default_rng(42))
    files = {
        "climate_reference": reference,
        "climate_production": production,
        "breast_cancer_reference": train,
        "breast_cancer_stable": test,
        "breast_cancer_production": shift_sizes(test),
    }
    for name, frame in files.items():
        frame.to_csv(FOLDER / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
