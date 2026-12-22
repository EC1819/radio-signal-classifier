"""Which feature groups help? Uses only the tuning sample (training data).

Run from the project root: python -m src.ablation
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.build_features import FEATURES_PATH
from src.features import FEATURE_GROUPS
from src.split import SEED, split_indices

HIGH_SNR = 10


def make_v1_forest():
    return make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=200, max_depth=20, random_state=SEED, n_jobs=-1),
    )


def score_columns(tune, columns):
    """5-fold CV: accuracy in each fold, overall and at high SNR."""
    y, snr = tune["mod"].to_numpy(), tune["snr"].to_numpy()
    overall, high = [], []
    for fit_rows, check_rows in StratifiedKFold(5).split(tune, y):
        model = make_v1_forest().fit(tune[columns].iloc[fit_rows], y[fit_rows])
        correct = model.predict(tune[columns].iloc[check_rows]) == y[check_rows]
        overall.append(correct.mean())
        high.append(correct[snr[check_rows] >= HIGH_SNR].mean())
    return overall, high


def run_ablation(tune):
    v1 = FEATURE_GROUPS["v1"]
    feature_sets = {"v1": v1}
    for group in list(FEATURE_GROUPS)[1:]:
        feature_sets[f"v1 + {group}"] = v1 + FEATURE_GROUPS[group]
    feature_sets["all"] = [name for names in FEATURE_GROUPS.values() for name in names]

    rows = []
    for name, columns in feature_sets.items():
        overall, high = score_columns(tune, columns)
        rows.append({
            "features": name,
            "n_features": len(columns),
            "cv_mean": np.mean(overall),
            "cv_std": np.std(overall),
            "snr_ge10_mean": np.mean(high),
            "snr_ge10_std": np.std(high),
        })
        print(rows[-1])
    return pd.DataFrame(rows)


def rank_features(tune):
    X = tune.drop(columns=["mod", "snr"])
    forest = make_v1_forest().fit(X, tune["mod"])
    ranking = pd.DataFrame({
        "feature": X.columns,
        "mutual_information": mutual_info_classif(X, tune["mod"], random_state=SEED, n_jobs=-1),
        "forest_importance": forest[-1].feature_importances_,
    })
    ranking["mi_rank"] = ranking["mutual_information"].rank(ascending=False).astype(int)
    ranking["forest_rank"] = ranking["forest_importance"].rank(ascending=False).astype(int)
    return ranking.sort_values("mi_rank")


def plot_ranking(ranking):
    ordered = ranking.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True)
    for ax, column, title in [
        (axes[0], "mutual_information", "Mutual information (nats)"),
        (axes[1], "forest_importance", "Random forest importance"),
    ]:
        ax.barh(ordered["feature"], ordered[column], color="#3B82F6")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/feature_ranking.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_PATH)
    tune = df.iloc[split_indices(df["mod"], df["snr"])["tune"]].reset_index(drop=True)

    run_ablation(tune).to_csv("figures/ablation.csv", index=False)
    ranking = rank_features(tune)
    ranking.to_csv("figures/feature_ranking.csv", index=False)
    plot_ranking(ranking)
    print(ranking.to_string(index=False))
    print("Spearman correlation of the two rankings:",
          round(ranking["mi_rank"].corr(ranking["forest_rank"], method="spearman"), 3))
