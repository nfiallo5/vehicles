#!/usr/bin/env python3
"""Train and evaluate the truck-assignment classifiers (Bloque B, Tarea #4).

data/episodes/episode_vehicles.parquet + episodes.parquet
        -> join per-episode fleet features (n_trucks, cap_truck_1..4)
        -> group split by episode_id (src/loading/dataset.py, no leakage)
        -> one-hot encode `clase` + `canton`, scale fleet features
           (drop `cu`: collinear with `clase`)
        -> fit LogisticRegression and/or RandomForestClassifier
           (hyperparameters per reports/03_proposals/fleet_routing/10_hyperparameters.md)
        -> print accuracy / F1 macro / confusion matrix
        -> save model + metrics to models/loading/

Usage (from repo root):
    python3 scripts/loading/train_truck_classifiers.py --model logreg
    python3 scripts/loading/train_truck_classifiers.py --model rf
    python3 scripts/loading/train_truck_classifiers.py --model both
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.loading.dataset import (
    FLEET_CAP_SLOTS,
    RANDOM_STATE,
    TEST_SIZE,
    add_fleet_features,
    train_test_split_by_episode,
)

DATA_PATH = REPO_ROOT / "data" / "episodes" / "episode_vehicles.parquet"
EPISODES_PATH = REPO_ROOT / "data" / "episodes" / "episodes.parquet"
MODELS_DIR = REPO_ROOT / "models" / "loading"

CATEGORICAL_COLS = ["clase", "canton"]
NUMERIC_COLS = ["n_trucks"] + [f"cap_truck_{i + 1}" for i in range(FLEET_CAP_SLOTS)]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "truck"

MODEL_BUILDERS = {
    "logreg": lambda: LogisticRegression(
        solver="lbfgs",
        l1_ratio=0.0,
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "rf": lambda: RandomForestClassifier(
        # Adopted from RandomizedSearchCV + GroupKFold, see
        # reports/03_proposals/fleet_routing/13_hyperparameter_search.md
        # (test f1_macro 0.4986 vs. 0.4623 for the A.3 conceptual defaults).
        n_estimators=107,
        max_depth=47,
        min_samples_leaf=1,
        max_features="log2",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}


def build_preprocessor() -> ColumnTransformer:
    # handle_unknown="ignore": canton values seen only in test map to an
    # all-zero row instead of raising -- expected for a 194-category feature.
    # StandardScaler on the fleet columns: harmless for RandomForest (scale
    # invariant) but keeps LogisticRegression's C=1.0 regularization fair
    # across features of different natural scale (n_trucks in [1,4] vs.
    # cap_truck_i in roughly [0,9]).
    return ColumnTransformer(
        transformers=[
            ("clase", OneHotEncoder(handle_unknown="ignore"), ["clase"]),
            ("canton", OneHotEncoder(handle_unknown="ignore"), ["canton"]),
            ("fleet", StandardScaler(), NUMERIC_COLS),
        ]
    )


def train_and_evaluate(model_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", MODEL_BUILDERS[model_name]()),
        ]
    )

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_s = time.perf_counter() - start

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)

    print(f"\n=== {model_name} (fit {fit_s:.1f}s) ===")
    print(f"accuracy      : {acc:.4f}")
    print(f"f1_macro      : {f1_macro:.4f}")
    print(f"labels        : {labels}")
    print("confusion_matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=labels, columns=labels))
    print(report)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)

    metrics = {
        "model": model_name,
        "fit_seconds": fit_s,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    metrics_path = MODELS_DIR / f"{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"saved model -> {model_path}")
    print(f"saved metrics -> {metrics_path}")
    return metrics


def load_dataset() -> pd.DataFrame:
    vehicles_df = pd.read_parquet(DATA_PATH)
    episodes_df = pd.read_parquet(EPISODES_PATH)
    return add_fleet_features(vehicles_df, episodes_df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf", "both"], default="both")
    args = parser.parse_args()

    df = load_dataset()
    train_df, test_df = train_test_split_by_episode(df)
    print(f"train: {len(train_df)} filas / {train_df['episode_id'].nunique()} episodios")
    print(f"test : {len(test_df)} filas / {test_df['episode_id'].nunique()} episodios")

    models = ["logreg", "rf"] if args.model == "both" else [args.model]
    for name in models:
        train_and_evaluate(name, train_df, test_df)


if __name__ == "__main__":
    main()
