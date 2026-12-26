"""TP 2, stage 1: write the raw dataset once, so that DVC can fingerprint it."""

from src.config import RAW
from src.model import load_data

if __name__ == "__main__":
    RAW.parent.mkdir(parents=True, exist_ok=True)
    df = load_data()
    df.to_csv(RAW, index=False, lineterminator="\n")  # same bytes on Windows and Linux
    print(f"Raw data written: {df.shape[0]} rows, {df.shape[1]} columns")
