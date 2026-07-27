#!/usr/bin/env python3
"""Randomized hyperparameter search for the truck-assignment classifiers.

Empirical companion to the conceptual choices in A.2/A.3
(reports/03_proposals/fleet_routing/10_hyperparameters.md). Only refines
what A.2/A.3 left as a magnitude decision (C, max_depth, min_samples_leaf,
n_estimators, max_features); `class_weight` stays fixed at the
already-justified 'balanced' / 'balanced_subsample' -- this search is not
re-litigating the imbalance-handling choice, just tuning around it.

CV must be grouped by episode_id, same reason as the train/test split
(src/loading/dataset.py): vehicles in an episode share one fleet/labeling,
so a plain KFold would leak an episode's context between a search fold's
"train" and "validation" rows.

Usage (from repo root):
    python3 scripts/loading/search_hyperparameters.py --model logreg
    python3 scripts/loading/search_hyperparameters.py --model rf
    python3 scripts/loading/search_hyperparameters.py --model both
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
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from scripts.loading.train_truck_classifiers import (
    FEATURE_COLS,
    TARGET_COL,
    build_preprocessor,
    load_dataset,
)
from src.loading.dataset import RANDOM_STATE, train_test_split_by_episode

MODELS_DIR = REPO_ROOT / "models" / "loading"
N_SPLITS = 5

SEARCH_SPACES = {
    "logreg": {
        "estimator": lambda: LogisticRegression(
            solver="lbfgs",
            l1_ratio=0.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "param_distributions": {
            "clf__C": loguniform(1e-3, 1e2),
        },
        "n_iter": 25,
    },
    "rf": {
        "estimator": lambda: RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,  # outer RandomizedSearchCV parallelizes across fits instead
        ),
        "param_distributions": {
            "clf__n_estimators": randint(50, 251),
            "clf__max_depth": randint(10, 51),
            "clf__min_samples_leaf": randint(1, 21),
            "clf__max_features": ["sqrt", "log2", 0.5, None],
        },
        "n_iter": 12,
    },
}


def run_search(model_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    spec = SEARCH_SPACES[model_name]
    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", spec["estimator"]()),
        ]
    )

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]
    groups = train_df["episode_id"]

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=spec["param_distributions"],
        n_iter=spec["n_iter"],
        scoring="f1_macro",
        cv=GroupKFold(n_splits=N_SPLITS),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=2,
    )

    print(f"\n=== searching {model_name}: {spec['n_iter']} candidates x {N_SPLITS} folds "
          f"= {spec['n_iter'] * N_SPLITS} fits ===")
    start = time.perf_counter()
    search.fit(X_train, y_train, groups=groups)
    search_s = time.perf_counter() - start

    print(f"best CV f1_macro: {search.best_score_:.4f}")
    print(f"best params: {search.best_params_}")

    y_pred = search.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)

    print(f"\n=== {model_name} search result (search {search_s:.1f}s) ===")
    print(f"test accuracy : {acc:.4f}")
    print(f"test f1_macro : {f1_macro:.4f}")
    print("confusion_matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=labels, columns=labels))
    print(report)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{model_name}_search_best.joblib"
    joblib.dump(search.best_estimator_, model_path)

    results = {
        "model": model_name,
        "n_candidates": spec["n_iter"],
        "n_splits": N_SPLITS,
        "search_seconds": search_s,
        "best_params": {k: (v if not hasattr(v, "item") else v.item()) for k, v in search.best_params_.items()},
        "best_cv_f1_macro": search.best_score_,
        "test_accuracy": acc,
        "test_f1_macro": f1_macro,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "random_state": RANDOM_STATE,
    }
    results_path = MODELS_DIR / f"{model_name}_search_results.json"
    results_path.write_text(json.dumps(results, indent=2))

    cv_results_path = MODELS_DIR / f"{model_name}_search_cv_results.csv"
    pd.DataFrame(search.cv_results_).to_csv(cv_results_path, index=False)

    print(f"saved best model -> {model_path}")
    print(f"saved results -> {results_path}")
    print(f"saved cv_results -> {cv_results_path}")
    return results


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
        run_search(name, train_df, test_df)


if __name__ == "__main__":
    main()
