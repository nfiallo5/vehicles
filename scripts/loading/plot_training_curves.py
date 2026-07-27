#!/usr/bin/env python3
"""Convergence/learning curves for the truck-assignment classifiers (Bloque B).

Neither model trains in "epochs": RandomForest grows trees (n_estimators),
LogisticRegression(lbfgs) runs solver iterations (max_iter). This script uses
`warm_start=True` to fit each model incrementally and records train/test
metrics at each step, producing the closest analogue to an epoch curve for
each model -- useful evidence before trying hyperparameter search.

Usage (from repo root):
    python3 scripts/loading/plot_training_curves.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

from src.loading.dataset import RANDOM_STATE, train_test_split_by_episode
from scripts.loading.train_truck_classifiers import FEATURE_COLS, TARGET_COL, build_preprocessor, load_dataset

IMG_DIR = REPO_ROOT / "reports" / "03_proposals" / "fleet_routing" / "img"

# dataviz reference palette: slot 1 (blue) = train, slot 2 (orange) = test.
COLOR_TRAIN = "#2a78d6"
COLOR_TEST = "#eb6834"
COLOR_GRID = "#e1e0d9"
COLOR_AXIS = "#c3c2b7"
COLOR_TEXT = "#0b0b0b"
COLOR_MUTED = "#898781"


def _style_axes(ax) -> None:
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COLOR_AXIS)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)
    ax.xaxis.label.set_color(COLOR_TEXT)
    ax.yaxis.label.set_color(COLOR_TEXT)


def _line_chart(x, y_train, y_test, *, title, xlabel, ylabel, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    _style_axes(ax)
    ax.plot(x, y_train, color=COLOR_TRAIN, linewidth=2, label="train", zorder=3)
    ax.plot(x, y_test, color=COLOR_TEST, linewidth=2, label="test", zorder=3)
    ax.set_title(title, color=COLOR_TEXT, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    legend = ax.legend(frameon=False, loc="best", fontsize=9)
    for text in legend.get_texts():
        text.set_color(COLOR_TEXT)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"saved {out_path}")


def logreg_curve(X_train, y_train, X_test, y_test, labels: list[str]) -> None:
    steps = 20
    step_iters = 25
    model = LogisticRegression(
        solver="lbfgs",
        l1_ratio=0.0,
        C=1.0,
        class_weight="balanced",
        max_iter=step_iters,
        random_state=RANDOM_STATE,
        warm_start=True,
    )

    iters, train_loss, test_loss, train_acc, test_acc = [], [], [], [], []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.max_iter = step_iters
        model.fit(X_train, y_train)
        total_iter = step * step_iters
        p_train = model.predict_proba(X_train)
        p_test = model.predict_proba(X_test)
        train_loss.append(log_loss(y_train, p_train, labels=labels))
        test_loss.append(log_loss(y_test, p_test, labels=labels))
        train_acc.append(accuracy_score(y_train, np.array(labels)[p_train.argmax(axis=1)]))
        test_acc.append(accuracy_score(y_test, np.array(labels)[p_test.argmax(axis=1)]))
        iters.append(total_iter)
    print(f"logreg curve: {time.perf_counter() - start:.1f}s total, {steps} steps")

    _line_chart(
        iters, train_loss, test_loss,
        title="Regresión Logística — log-loss vs. iteración (lbfgs)",
        xlabel="iteraciones acumuladas", ylabel="log-loss",
        out_path=IMG_DIR / "logreg_loss_curve.png",
    )
    _line_chart(
        iters, train_acc, test_acc,
        title="Regresión Logística — accuracy vs. iteración (lbfgs)",
        xlabel="iteraciones acumuladas", ylabel="accuracy",
        out_path=IMG_DIR / "logreg_accuracy_curve.png",
    )


def rf_curve(X_train, y_train, X_test, y_test) -> None:
    # max_depth/min_samples_leaf/max_features per the adopted search result,
    # see reports/03_proposals/fleet_routing/13_hyperparameter_search.md.
    tree_steps = list(range(10, 161, 10))
    model = RandomForestClassifier(
        max_depth=47,
        min_samples_leaf=1,
        max_features="log2",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        warm_start=True,
    )

    train_acc, test_acc, train_f1, test_f1 = [], [], [], []
    start = time.perf_counter()
    for n in tree_steps:
        model.n_estimators = n
        model.fit(X_train, y_train)
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        train_acc.append(accuracy_score(y_train, pred_train))
        test_acc.append(accuracy_score(y_test, pred_test))
        train_f1.append(f1_score(y_train, pred_train, average="macro"))
        test_f1.append(f1_score(y_test, pred_test, average="macro"))
    print(f"rf curve: {time.perf_counter() - start:.1f}s total, {len(tree_steps)} steps")

    _line_chart(
        tree_steps, train_acc, test_acc,
        title="RandomForest — accuracy vs. número de árboles",
        xlabel="n_estimators", ylabel="accuracy",
        out_path=IMG_DIR / "rf_accuracy_curve.png",
    )
    _line_chart(
        tree_steps, train_f1, test_f1,
        title="RandomForest — F1 macro vs. número de árboles",
        xlabel="n_estimators", ylabel="F1 macro",
        out_path=IMG_DIR / "rf_f1_curve.png",
    )


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train_df, test_df = train_test_split_by_episode(df)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLS])
    X_test = preprocessor.transform(test_df[FEATURE_COLS])
    y_train, y_test = train_df[TARGET_COL], test_df[TARGET_COL]
    labels = sorted(y_train.unique())

    logreg_curve(X_train, y_train, X_test, y_test, labels)
    rf_curve(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
