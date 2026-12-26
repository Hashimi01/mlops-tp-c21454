"""TP 2, stage 2: data quality gate. The pipeline stops here when a blocking check fails."""

import json
import sys

import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.config import RAW, REPORTS, TARGET

EXPECTED_FEATURES = [str(name) for name in load_breast_cancer().feature_names]
SIZE_MEASURES = ("radius", "perimeter", "area")


def check_data(df: pd.DataFrame) -> dict[str, bool]:
    """Every check maps to one quality dimension of course 3. True means the check passes."""
    schema = set(df.columns) == {*EXPECTED_FEATURES, TARGET}
    checks = {"schema_columns": schema}
    if not schema:
        return checks  # the other checks need these columns
    features = df[EXPECTED_FEATURES]
    numeric = all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes)
    checks["validity_numeric_types"] = numeric
    checks["completeness_no_missing_value"] = not df.isna().any().any()
    checks["uniqueness_no_duplicate_row"] = not df.duplicated().any()
    checks["validity_target_classes"] = set(df[TARGET].dropna().unique()) == {0, 1}
    checks["sampling_minority_class_over_20_percent"] = bool(
        df[TARGET].value_counts(normalize=True).min() > 0.20
    )
    if numeric:
        checks["validity_no_negative_measure"] = bool((features.fillna(0) >= 0).all().all())
        checks["validity_positive_sizes"] = all(
            (df[f"mean {m}"].dropna() > 0).all() for m in SIZE_MEASURES
        )
        # "worst" is the mean of the three largest values, so it cannot be below the mean.
        checks["consistency_worst_not_below_mean"] = all(
            (df[f"worst {m}"].fillna(0) >= df[f"mean {m}"].fillna(0)).all() for m in SIZE_MEASURES
        )
    return checks


if __name__ == "__main__":
    data = pd.read_csv(RAW)
    results = check_data(data)
    report = {"rows": len(data), "columns": data.shape[1], "checks": results}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "data_quality.json").write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    failed = [name for name, passed in results.items() if not passed]
    print(f"Data quality: {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        sys.exit(f"Blocking data quality failure: {', '.join(failed)}")
