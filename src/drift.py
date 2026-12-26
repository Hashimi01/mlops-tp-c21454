"""Drift detection shared by the API (live window) and the offline report."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ALPHA = 0.05
PSI_THRESHOLD = 0.2  # usual convention for a large shift, not a law
SHARE_THRESHOLD = 0.2  # share of drifted features that makes the whole dataset "drifted"


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index on quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    p = np.bincount(np.searchsorted(edges, reference), minlength=len(edges) + 1) / len(reference)
    q = np.bincount(np.searchsorted(edges, current), minlength=len(edges) + 1) / len(current)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)  # an empty bin must not give infinity
    return float(np.sum((p - q) * np.log(p / q)))


def compare(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """One row per feature. A feature drifts when the change is significant AND large.

    With 30 features, a 5% threshold per test would raise 1.5 false alarms on average for each
    comparison. The threshold is therefore divided by the number of tests (Bonferroni).
    """
    rows = []
    for name in reference.columns:
        statistic, p_value = ks_2samp(reference[name], current[name], method="asymp")
        index = psi(reference[name].to_numpy(), current[name].to_numpy())
        rows.append(
            {
                "feature": name,
                "reference_mean": reference[name].mean(),
                "current_mean": current[name].mean(),
                "ks_statistic": statistic,
                "p_value": p_value,
                "psi": index,
                "drift": bool(p_value < ALPHA / reference.shape[1] and index > PSI_THRESHOLD),
            }
        )
    return pd.DataFrame(rows)


def drift_share(table: pd.DataFrame) -> float:
    return float(table["drift"].mean())
