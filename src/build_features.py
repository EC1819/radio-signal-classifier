"""Build data/features_v2.csv from the raw dataset.

Run from the project root: python -m src.build_features
"""
import pandas as pd

from src.features import extract_all_features
from src.load_data import load_radioml

RAW_PATH = "data/RML2016.10a_dict.pkl"
FEATURES_PATH = "data/features_v2.csv"
CHUNK_SIZE = 10000  # work in chunks so memory use stays small


def build_features(X, mods, snrs):
    chunks = [
        extract_all_features(X[start:start + CHUNK_SIZE])
        for start in range(0, len(X), CHUNK_SIZE)
    ]
    df = pd.concat(chunks, ignore_index=True)
    df["mod"] = mods
    df["snr"] = snrs
    return df


if __name__ == "__main__":
    X, mods, snrs = load_radioml(RAW_PATH)
    df = build_features(X, mods, snrs)
    df.to_csv(FEATURES_PATH, index=False)
    print(f"Saved {df.shape[0]} rows and {df.shape[1] - 2} features to {FEATURES_PATH}")
