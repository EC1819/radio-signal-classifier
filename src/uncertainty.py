"""Study the fitted model on VALIDATION data: when does it not know?

Run from the project root, after src.train: python -m src.uncertainty
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.build_features import FEATURES_PATH
from src.entropy import choose_threshold, entropy_bits
from src.split import split_indices
from src.train import MODEL_PATH

TARGET_ACCURACY = 0.80  # close to v1's best accuracy on clean signals
HIGH_SNR = 10
BLUE = "#3B82F6"


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=150)
    plt.close(fig)


def study_coverage(entropy, correct, threshold):
    limits = np.arange(5, 351, 5) / 100
    curve = pd.DataFrame([
        {"entropy_limit": limit, "coverage": np.mean(entropy <= limit),
         "accuracy_answered": correct[entropy <= limit].mean()}
        for limit in limits if np.any(entropy <= limit)
    ])
    curve.to_csv("figures/coverage_curve.csv", index=False)

    answered = entropy <= threshold
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve["coverage"], curve["accuracy_answered"], color=BLUE)
    ax.plot(answered.mean(), correct[answered].mean(), "o", color="#F59E0B",
            label=f"Threshold {threshold:.2f} bits")
    ax.set_xlabel("Share of signals answered")
    ax.set_ylabel("Accuracy on answered signals")
    ax.set_title("Answering fewer signals makes the answers better (validation)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, "coverage_curve")


def study_calibration(confidence, correct):
    """Group signals by confidence and compare it with real accuracy."""
    bins = np.minimum((confidence * 10).astype(int), 9)
    table = (
        pd.DataFrame({"bin": bins, "confidence": confidence, "accuracy": correct})
        .groupby("bin")
        .agg(count=("accuracy", "size"), confidence=("confidence", "mean"),
             accuracy=("accuracy", "mean"))
    )
    table.to_csv("figures/calibration.csv")
    gap = (table["confidence"] - table["accuracy"]).abs()
    print("\nCalibration\n", table.round(3))
    print("Average calibration gap:", round(np.average(gap, weights=table["count"]), 4))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="#9CA3AF", label="Perfect calibration")
    ax.plot(table["confidence"], table["accuracy"], marker="o", color=BLUE, label="v2 model")
    ax.set_xlabel("Confidence (top probability)")
    ax.set_ylabel("Actual accuracy")
    ax.set_title("Calibration (validation)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, "calibration")


def study_by_snr(val):
    table = val.groupby("snr").agg(
        accuracy=("correct", "mean"),
        coverage=("answered", "mean"),
        share_called_am_ssb=("prediction", lambda p: (p == "AM-SSB").mean()),
    )
    table["accuracy_answered"] = val[val["answered"]].groupby("snr")["correct"].mean()
    table.to_csv("figures/validation_by_snr.csv")
    print("\nBy SNR\n", table.round(3))


def study_high_snr_errors(val, classes):
    high = val[val["snr"] >= HIGH_SNR]
    matrix = confusion_matrix(high["mod"], high["prediction"], labels=classes, normalize="true")
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        "figures/validation_confusion_snr_ge10.csv", index_label="true"
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format=".2f"
    )
    ax.set_title("v2 confusion matrix (validation, SNR >= 10 dB)")
    save_figure(fig, "validation_confusion_snr_ge10")

    print("\nHigh-SNR accuracy:", round(high["correct"].mean(), 4), "on", len(high), "signals")
    table = pd.DataFrame(matrix, index=classes, columns=classes)
    for true, wrong in [("QAM16", "QAM64"), ("QAM64", "QAM16"), ("8PSK", "QPSK"),
                        ("QPSK", "8PSK"), ("WBFM", "AM-DSB"), ("AM-DSB", "WBFM")]:
        print(f"  {true} called {wrong}: {table.loc[true, wrong]:.3f}")

    # A pure tone puts all its power in one FFT peak, so fft_peak_z1 is near 1
    groups = {
        "WBFM called AM-DSB": high[(high["mod"] == "WBFM") & (high["prediction"] == "AM-DSB")],
        "WBFM called WBFM": high[(high["mod"] == "WBFM") & high["correct"]],
        "all AM-DSB": high[high["mod"] == "AM-DSB"],
    }
    tones = pd.DataFrame([
        {"group": name, "count": len(g),
         "median_fft_peak_z1": g["fft_peak_z1"].median(),
         "share_near_tone": (g["fft_peak_z1"] >= 0.9).mean(),
         "median_frequency_std": g["frequency_std"].median()}
        for name, g in groups.items()
    ])
    tones.to_csv("figures/wbfm_tone_check.csv", index=False)
    print("\nAre misread WBFM signals nearly constant tones?\n", tones.round(3).to_string(index=False))
    return matrix


def study_class_tree(train, scaler, features, classes, matrix):
    """Ward tree of the class averages, built from high-SNR TRAINING rows."""
    high = train[train["snr"] >= HIGH_SNR]
    scaled = pd.DataFrame(scaler.transform(high[features]), columns=features)
    means = scaled.groupby(high["mod"].to_numpy()).mean().loc[classes]
    tree = linkage(means, method="ward")

    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(tree, labels=list(classes), ax=ax)
    ax.set_ylabel("Ward distance")
    ax.set_title("Which class averages are alike? (training, SNR >= 10 dB)")
    save_figure(fig, "class_dendrogram")

    merge_height = squareform(cophenet(tree))
    pairs = pd.DataFrame([
        {"pair": f"{classes[i]} / {classes[j]}", "merge_height": merge_height[i, j],
         "confusion": (matrix[i, j] + matrix[j, i]) / 2}
        for i in range(len(classes)) for j in range(i + 1, len(classes))
    ]).sort_values("merge_height")
    pairs.to_csv("figures/dendrogram_vs_confusion.csv", index=False)
    print("\nClosest pairs in the tree\n", pairs.head(8).round(3).to_string(index=False))
    print("Most confused pairs\n",
          pairs.nlargest(5, "confusion").round(3).to_string(index=False))
    rho = spearmanr(pairs["merge_height"], pairs["confusion"])[0]
    print("Spearman correlation, merge height vs confusion:", round(rho, 3))


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_PATH)
    parts = split_indices(df["mod"], df["snr"])
    train, val = df.iloc[parts["train"]], df.iloc[parts["val"]].copy()
    features = df.columns.drop(["mod", "snr"])

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(val[features])
    entropy = entropy_bits(probabilities)
    val["prediction"] = model.classes_[probabilities.argmax(axis=1)]
    val["correct"] = val["prediction"] == val["mod"]
    correct = val["correct"].to_numpy()

    threshold = choose_threshold(entropy, correct, TARGET_ACCURACY)
    val["answered"] = entropy <= threshold
    print(f"Validation accuracy: {correct.mean():.4f}")
    for target in (0.70, 0.75, 0.80, 0.85, 0.90):
        limit = choose_threshold(entropy, correct, target)
        answered = entropy <= limit
        print(f"  target {target:.2f}: threshold {limit:.2f} bits, "
              f"coverage {answered.mean():.3f}, accuracy {correct[answered].mean():.4f}")
    print(f"Proposed threshold: {threshold:.2f} bits")

    study_coverage(entropy, correct, threshold)
    study_calibration(probabilities.max(axis=1), correct)
    study_by_snr(val)
    matrix = study_high_snr_errors(val, model.classes_)
    study_class_tree(train, model[0], features, model.classes_, matrix)
