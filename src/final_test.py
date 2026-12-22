"""The one v2 run on the test set: v1 and v2 on exactly the same rows.

This is the test set's second use (the first was v1). Nothing may be tuned
afterwards, so the script refuses to run again once its results exist.

Run from the project root: python -m src.final_test
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.build_features import FEATURES_PATH
from src.entropy import UNCERTAIN_THRESHOLD_BITS, entropy_bits
from src.split import SEED, split_indices
from src.train import MODEL_PATH

V1_FEATURES_PATH = "data/features.csv"
V1_MODEL_PATH = "models/model_v1.joblib"
N_BOOTSTRAP = 10000


def predict_rows(rows):
    """Both models' answers for the given row numbers, one line per signal."""
    v1_df = pd.read_csv(V1_FEATURES_PATH).iloc[rows]
    v2_df = pd.read_csv(FEATURES_PATH).iloc[rows]
    assert (v1_df[["mod", "snr"]] == v2_df[["mod", "snr"]]).all(axis=None)

    v1, v2 = joblib.load(V1_MODEL_PATH), joblib.load(MODEL_PATH)
    probabilities = v2.predict_proba(v2_df[v2.feature_names_in_])
    entropy = entropy_bits(probabilities)
    results = pd.DataFrame({
        "row": rows,
        "mod": v1_df["mod"].to_numpy(),
        "snr": v1_df["snr"].to_numpy(),
        "v1_prediction": v1.predict(v1_df[v1.feature_names_in_]),
        "v2_prediction": v2.classes_[probabilities.argmax(axis=1)],
        "entropy_bits": entropy,
        "answered": entropy <= UNCERTAIN_THRESHOLD_BITS,
    })
    results["v1_correct"] = results["v1_prediction"] == results["mod"]
    results["v2_correct"] = results["v2_prediction"] == results["mod"]
    return results


def bootstrap_difference(v1_correct, v2_correct):
    """95% interval for (v2 accuracy - v1 accuracy).

    Each round draws rows with replacement and scores both models on those
    same rows, so the comparison is paired.
    """
    v1, v2 = np.asarray(v1_correct, dtype=float), np.asarray(v2_correct, dtype=float)
    rng = np.random.default_rng(SEED)
    differences = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        sample = rng.integers(len(v1), size=len(v1))
        differences[i] = v2[sample].mean() - v1[sample].mean()
    return np.percentile(differences, [2.5, 97.5])


def summarize(results):
    answered = results[results["answered"]]
    high = results[results["snr"] >= 10]
    low, up = bootstrap_difference(results["v1_correct"], results["v2_correct"])
    v1, v2 = results["v1_correct"].mean(), results["v2_correct"].mean()
    return pd.DataFrame(
        [
            ("rows", len(results)),
            ("v1_accuracy", v1),
            ("v2_accuracy", v2),
            ("difference", v2 - v1),
            ("difference_ci95_low", low),
            ("difference_ci95_high", up),
            ("v1_accuracy_snr_ge10", high["v1_correct"].mean()),
            ("v2_accuracy_snr_ge10", high["v2_correct"].mean()),
            ("v2_coverage", results["answered"].mean()),
            ("v2_accuracy_answered", answered["v2_correct"].mean()),
            ("v1_accuracy_same_answered_rows", answered["v1_correct"].mean()),
        ],
        columns=["metric", "value"],
    )


def summarize_by(results, column):
    table = results.groupby(column).agg(
        v1_accuracy=("v1_correct", "mean"),
        v2_accuracy=("v2_correct", "mean"),
        v2_coverage=("answered", "mean"),
    )
    answered = results[results["answered"]]
    table["v2_accuracy_answered"] = answered.groupby(column)["v2_correct"].mean()
    return table


def plot_results(results, by_snr, folder):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(by_snr.index, by_snr["v1_accuracy"], marker="s", color="#F59E0B", label="v1")
    ax.plot(by_snr.index, by_snr["v2_accuracy"], marker="o", color="#3B82F6", label="v2")
    ax.axhline(1 / 11, linestyle="--", color="#9CA3AF", label="Guessing (1/11)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Test accuracy vs. SNR")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{folder}/final_accuracy_vs_snr.png", dpi=150)
    plt.close(fig)

    for rows, title, name in [
        (results, "all SNRs", "all_snr"),
        (results[results["snr"] >= 10], "SNR >= 10 dB", "snr_ge10"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            rows["mod"], rows["v2_prediction"], normalize="true",
            cmap="Blues", xticks_rotation=45, values_format=".2f", ax=ax,
        )
        ax.set_title(f"v2 confusion matrix (test, {title})")
        fig.tight_layout()
        fig.savefig(f"{folder}/final_confusion_{name}.png", dpi=150)
        plt.close(fig)


def report(results, folder):
    summary = summarize(results)
    by_snr, by_class = summarize_by(results, "snr"), summarize_by(results, "mod")
    summary.to_csv(f"{folder}/final_summary.csv", index=False)
    by_snr.to_csv(f"{folder}/final_by_snr.csv")
    by_class.to_csv(f"{folder}/final_by_class.csv")
    plot_results(results, by_snr, folder)
    for table in (summary.set_index("metric"), by_snr, by_class):
        print(table.round(4).to_string(), "\n")


if __name__ == "__main__":
    if os.path.exists("figures/final_summary.csv"):
        raise SystemExit("The final test was already run. See figures/final_summary.csv")

    df = pd.read_csv(FEATURES_PATH, usecols=["mod", "snr"])
    results = predict_rows(split_indices(df["mod"], df["snr"])["test"])
    results.to_csv("data/final_test_predictions.csv", index=False)
    report(results, "figures")
