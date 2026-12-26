"""TP 2, stage 3: split the validated data into train and test sets."""

import pandas as pd

from src.config import RAW, TEST, TRAIN, load_params
from src.model import split_data

if __name__ == "__main__":
    train, test = split_data(pd.read_csv(RAW), **load_params("prepare"))
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN, index=False, lineterminator="\n")
    test.to_csv(TEST, index=False, lineterminator="\n")
    print(f"Preparation finished: {len(train)} training rows, {len(test)} test rows")
