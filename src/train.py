"""Fit the chosen v2 model and save it for the API.

The model was picked in src/compare_models.py. It is fitted on the training
rows only: validation rows stay out so the "uncertain" threshold stays honest.

Run from the project root: python -m src.train
"""
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.build_features import FEATURES_PATH
from src.split import SEED, split_indices

MODEL_PATH = "models/model.joblib"


def make_final_model():
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_leaf=3,
            random_state=SEED, n_jobs=-1,
        ),
    )


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_PATH)
    train = df.iloc[split_indices(df["mod"], df["snr"])["train"]]

    model = make_final_model().fit(train.drop(columns=["mod", "snr"]), train["mod"])

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Fitted on {len(train)} rows and saved to {MODEL_PATH}")
