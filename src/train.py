"""TP 2, stage 4: train the model on the training set."""

import joblib
import pandas as pd

from src.config import MODEL, TRAIN, load_params
from src.model import build_model, split_xy


def train_model(train_df: pd.DataFrame, params: dict):
    X, y = split_xy(train_df)
    model = build_model(params["C"], params["max_iter"], params["random_state"])
    return model.fit(X, y)


if __name__ == "__main__":
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(train_model(pd.read_csv(TRAIN), load_params("train")), MODEL)
    print("Training finished")
