import numpy as np
import pandas as pd
import pytest

from monitoring.simulate_drift import climate, shift_sizes
from src.drift import SHARE_THRESHOLD, compare, drift_share, psi


def test_psi_of_identical_samples_is_zero():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) == pytest.approx(0)


def test_psi_known_value():
    reference = np.repeat([0.0, 1.0], [50, 50])  # half and half
    current = np.repeat([0.0, 1.0], [80, 20])
    expected = 0.3 * np.log(0.8 / 0.5) + -0.3 * np.log(0.2 / 0.5)
    assert psi(reference, current) == pytest.approx(expected)


def test_climate_example_of_the_course_is_detected():
    reference, production = climate(np.random.default_rng(42))
    table = compare(reference, production)
    assert table["drift"].all()
    assert table["p_value"].max() < 0.05


def test_same_distribution_raises_no_alarm():
    rng = np.random.default_rng(1)
    columns = [f"f{i}" for i in range(30)]
    reference = pd.DataFrame(rng.normal(size=(455, 30)), columns=columns)
    alarms = [
        drift_share(compare(reference, pd.DataFrame(rng.normal(size=(100, 30)), columns=columns)))
        for _ in range(50)
    ]
    assert max(alarms) < SHARE_THRESHOLD


def test_shift_touches_sizes_only():
    df = pd.DataFrame({"mean radius": [1.0], "area error": [2.0], "mean texture": [3.0]})
    assert shift_sizes(df, 2).iloc[0].tolist() == [2.0, 4.0, 3.0]
