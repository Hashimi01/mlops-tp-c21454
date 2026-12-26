"""TP 6: justify the 20% alert threshold with random windows of real data.

    python -m scripts.drift_false_alarms
Each trial draws a fresh reference and a fresh window of 100 rows, without overlap.
"""

import numpy as np

from app.monitoring import WINDOW
from monitoring.simulate_drift import shift_sizes
from src.drift import SHARE_THRESHOLD, compare, drift_share
from src.model import load_data, split_xy

TRIALS = 200


def main() -> None:
    features, _ = split_xy(load_data())
    rng = np.random.default_rng(42)
    shares = {"no drift": [], "sizes +25%": []}
    for _ in range(TRIALS):
        shuffled = features.iloc[rng.permutation(len(features))]
        window, reference = shuffled.iloc[:WINDOW], shuffled.iloc[WINDOW:]
        shares["no drift"].append(drift_share(compare(reference, window)))
        shares["sizes +25%"].append(drift_share(compare(reference, shift_sizes(window))))
    print(
        f"{TRIALS} random windows of {WINDOW} rows, alert at {SHARE_THRESHOLD:.0%} of the features"
    )
    for name, values in shares.items():
        alerts = np.mean(np.array(values) >= SHARE_THRESHOLD)
        print(f"{name:11} share: min {min(values):.0%}, max {max(values):.0%}, alerts {alerts:.1%}")


if __name__ == "__main__":
    main()
