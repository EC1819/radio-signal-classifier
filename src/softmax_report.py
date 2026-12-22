"""How closely does the scratch softmax model match scikit-learn?

Uses only the tuning sample (training data): 16,000 rows to fit, 4,000 to check.
Run from the project root: python -m src.softmax_report
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.build_features import FEATURES_PATH
from src.softmax_scratch import ScratchSoftmaxRegression
from src.split import SEED, split_indices


def load_scaled_sample():
    df = pd.read_csv(FEATURES_PATH)
    tune = df.iloc[split_indices(df["mod"], df["snr"])["tune"]]
    X = tune.drop(columns=["mod", "snr"]).to_numpy()
    y = tune["mod"].to_numpy()
    X_fit, X_check, y_fit, y_check = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    scaler = StandardScaler().fit(X_fit)
    return scaler.transform(X_fit), scaler.transform(X_check), y_fit, y_check


def compare(data, C, n_iters):
    X_fit, X_check, y_fit, y_check = data
    # scikit-learn: C * (sum of losses) + 0.5 * |W|^2. Ours: mean loss + 0.5 * l2 * |W|^2.
    # Dividing scikit-learn's version by C * n shows that l2 = 1 / (C * n).
    scratch = ScratchSoftmaxRegression(
        learning_rate=0.4, n_iters=n_iters, l2=1 / (C * len(X_fit))
    ).fit(X_fit, y_fit)
    sklearn_model = LogisticRegression(C=C, max_iter=5000).fit(X_fit, y_fit)

    scratch_predictions = scratch.predict(X_check)
    sklearn_predictions = sklearn_model.predict(X_check)
    return {
        "C": C,
        "n_iters": n_iters,
        "agreement": np.mean(scratch_predictions == sklearn_predictions),
        "scratch_accuracy": np.mean(scratch_predictions == y_check),
        "sklearn_accuracy": np.mean(sklearn_predictions == y_check),
        "starting_loss": scratch.losses[0],
        "final_loss": scratch.losses[-1],
    }


if __name__ == "__main__":
    data = load_scaled_sample()
    report = pd.DataFrame([
        compare(data, C, n_iters) for C in [0.01, 1.0] for n_iters in [1000, 3000]
    ])
    report.to_csv("figures/softmax_agreement.csv", index=False)
    print(report.to_string(index=False))
