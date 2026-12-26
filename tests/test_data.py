"""Data tests: the files of the pipeline, then the quality gate on damaged data."""

import json

import pandas as pd
import pytest

from src.config import RAW, REPORTS, TARGET, TEST, TRAIN
from src.model import load_data
from src.validate_data import check_data


@pytest.fixture
def raw():
    return load_data()


@pytest.mark.parametrize("path", [TRAIN, TEST])
def test_prepared_data(path):
    df = pd.read_csv(path)
    assert not df.empty
    assert df.shape[1] == 31
    assert set(df[TARGET].unique()) == {0, 1}
    assert df.isna().sum().sum() == 0


def test_no_row_is_in_both_sets():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert len(train.merge(test, how="inner")) == 0
    assert len(train) + len(test) == len(pd.read_csv(RAW)) == 569


def test_split_keeps_the_class_balance():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.02


def test_quality_gate_accepts_the_dataset(raw):
    assert all(check_data(raw).values())
    assert all(json.loads((REPORTS / "data_quality.json").read_text())["checks"].values())


def drop_column(df):
    return df.drop(columns="mean radius")


def add_missing(df):
    df.loc[3, "mean area"] = None
    return df


def add_duplicate(df):
    return pd.concat([df, df.head(1)])


def add_negative(df):
    df.loc[0, "mean texture"] = -1
    return df


def add_unknown_class(df):
    df.loc[0, TARGET] = 2
    return df


def add_text(df):
    df["mean area"] = "abc"
    return df


def break_worst(df):
    df.loc[0, "worst radius"] = 0.1
    return df


def remove_a_class(df):
    return pd.concat([df[df[TARGET] == 1], df[df[TARGET] == 0].head(20)])


@pytest.mark.parametrize(
    ("damage", "failed_check"),
    [
        (drop_column, "schema_columns"),
        (add_missing, "completeness_no_missing_value"),
        (add_duplicate, "uniqueness_no_duplicate_row"),
        (add_negative, "validity_no_negative_measure"),
        (add_unknown_class, "validity_target_classes"),
        (add_text, "validity_numeric_types"),
        (break_worst, "consistency_worst_not_below_mean"),
        (remove_a_class, "sampling_minority_class_over_20_percent"),
    ],
)
def test_quality_gate_rejects_damaged_data(raw, damage, failed_check):
    failed = [name for name, passed in check_data(damage(raw)).items() if not passed]
    assert failed == [failed_check]
