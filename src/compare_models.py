"""Model bake-off on all features. Uses only the tuning sample (training data).

Run from the project root: python -m src.compare_models
"""
import time

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.build_features import FEATURES_PATH
from src.split import SEED, split_indices

PCA_SIZES = [10, 20, None]  # None keeps every component


def pipeline(model, use_pca=False):
    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(random_state=SEED)))
    return Pipeline(steps + [("model", model)])


# name: (pipeline, settings to try)
MODELS = {
    "Majority baseline": (pipeline(DummyClassifier(strategy="most_frequent")), {}),
    "k-NN": (
        pipeline(KNeighborsClassifier(), use_pca=True),
        {"pca__n_components": PCA_SIZES, "model__n_neighbors": [15, 31, 61]},
    ),
    "Softmax regression (L2)": (
        pipeline(LogisticRegression(max_iter=5000)),
        {"model__C": [0.1, 1, 10, 100]},
    ),
    "LDA": (
        pipeline(LinearDiscriminantAnalysis(), use_pca=True),
        {"pca__n_components": PCA_SIZES},
    ),
    "QDA": (
        pipeline(QuadraticDiscriminantAnalysis(), use_pca=True),
        {"pca__n_components": PCA_SIZES, "model__reg_param": [0.0, 0.01, 0.1]},
    ),
    "RBF SVM": (
        pipeline(SVC()),
        {"model__C": [1, 10, 100], "model__gamma": [0.01, "scale"]},
    ),
    "Random forest": (
        pipeline(RandomForestClassifier(n_estimators=200, random_state=SEED)),
        {"model__max_depth": [20, None], "model__min_samples_leaf": [1, 3]},
    ),
    "HistGradientBoosting": (
        pipeline(HistGradientBoostingClassifier(max_iter=300, random_state=SEED)),
        {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]},
    ),
}


def tune_model(model, grid, X, y):
    scoring = {"accuracy": "accuracy"}
    if hasattr(model[-1], "predict_proba"):
        scoring["log_loss"] = "neg_log_loss"
    search = GridSearchCV(
        model, grid, cv=StratifiedKFold(5), scoring=scoring, refit=False, n_jobs=-1
    ).fit(X, y)

    cv = pd.DataFrame(search.cv_results_)
    best = cv.loc[cv["mean_test_accuracy"].idxmax()]
    return {
        "cv_accuracy": best["mean_test_accuracy"],
        "cv_std": best["std_test_accuracy"],
        # Blank for the SVM, which has no probabilities
        "log_loss": -best["mean_test_log_loss"] if "log_loss" in scoring else None,
        "best_params": best["params"],
    }


def time_model(model, X, y):
    """Seconds to fit 16,000 rows and to predict 4,000, using all CPU cores."""
    if isinstance(model[-1], (RandomForestClassifier, KNeighborsClassifier)):
        model.set_params(model__n_jobs=-1)
    X_fit, X_check, y_fit, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    fitted = time.perf_counter()
    model.predict(X_check)
    return fitted - start, time.perf_counter() - fitted


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_PATH)
    tune = df.iloc[split_indices(df["mod"], df["snr"])["tune"]]
    X, y = tune.drop(columns=["mod", "snr"]), tune["mod"]

    results = {}
    for name, (model, grid) in MODELS.items():
        start = time.perf_counter()
        results[name] = tune_model(model, grid, X, y)
        print(f"{name}: {results[name]} ({time.perf_counter() - start:.0f}s)", flush=True)

    # Timed one at a time after tuning, so models don't slow each other down
    for name, (model, _) in MODELS.items():
        model.set_params(**results[name]["best_params"])
        results[name]["fit_seconds"], results[name]["predict_seconds"] = time_model(model, X, y)

    table = pd.DataFrame(results).T.sort_values("cv_accuracy", ascending=False)
    table.to_csv("figures/model_comparison.csv", index_label="model")
    print(table.to_string())
