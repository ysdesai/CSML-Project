"""
Phase 3b/4: Evaluation, visualisation, and learning-curve analysis.

Reads results produced by train.py and generates:
  results/confusion_matrices/   — one PNG per (feature_set, model) combination
  results/metrics_summary.csv   — test metrics table
  results/plots/f1_heatmap.png  — F1 heatmap (feature set × model)
  results/plots/learning_curves.png  — learning curves (if run with --learning-curves)
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from joblib import load as jload

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR     = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
CM_DIR       = os.path.join(RESULTS_DIR, "confusion_matrices")
PLOTS_DIR    = os.path.join(RESULTS_DIR, "plots")
MODELS_DIR   = os.path.join(RESULTS_DIR, "models")

for d in [RESULTS_DIR, CM_DIR, PLOTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_feature_set(name: str):
    if name == "tfidf":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_tfidf.npz"))
        y = np.load(os.path.join(DATA_DIR, "tfidf_labels.npy"))
    elif name == "metrics":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_metrics.npz"))
        y = np.load(os.path.join(DATA_DIR, "metrics_labels.npy"))
    elif name == "ast":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_ast.npz"))
        y = np.load(os.path.join(DATA_DIR, "ast_labels.npy"))
    elif name == "combined":
        X_t = sparse.load_npz(os.path.join(DATA_DIR, "features_tfidf.npz"))
        X_m = sparse.load_npz(os.path.join(DATA_DIR, "features_metrics.npz"))
        X_a = sparse.load_npz(os.path.join(DATA_DIR, "features_ast.npz"))
        X = sparse.hstack([X_t, X_m, X_a], format="csr")
        y = np.load(os.path.join(DATA_DIR, "tfidf_labels.npy"))
    else:
        raise ValueError(f"Unknown feature set: {name}")
    return X, y


def _get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", n_jobs=-1,
        ),
        "LinearSVM": LinearSVC(
            max_iter=2000, C=1.0, class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            n_jobs=-1, random_state=42,
        ),
    }


# ── confusion matrices ────────────────────────────────────────────────────────

def plot_confusion_matrices(feature_sets=None, random_state=42):
    if feature_sets is None:
        feature_sets = ["tfidf", "metrics", "ast"]

    for fs_name in feature_sets:
        try:
            X, y = _load_feature_set(fs_name)
        except FileNotFoundError:
            print(f"[SKIP] {fs_name} features not found")
            continue

        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )
        scaler = MaxAbsScaler()

        # Check if saved models exist; otherwise retrain quickly
        for model_name, model in _get_models().items():
            model_path = os.path.join(MODELS_DIR, f"{fs_name}_{model_name}.joblib")
            if os.path.exists(model_path):
                obj = jload(model_path)
                clf = obj["model"]
                sc  = obj["scaler"]
                X_test_s = sc.transform(X_test)
            else:
                X_train, X_test_s, y_train, _ = train_test_split(
                    X, y, test_size=0.2, stratify=y, random_state=random_state
                )
                scaler.fit(X_train)
                X_train_s = scaler.transform(X_train)
                X_test_s = scaler.transform(X_test_s)
                clf = model
                clf.fit(X_train_s, y_train)

            preds = clf.predict(X_test_s)
            cm = confusion_matrix(y_test, preds)

            fig, ax = plt.subplots(figsize=(5, 4))
            disp = ConfusionMatrixDisplay(cm, display_labels=["Non-buggy", "Buggy"])
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"{fs_name} / {model_name}")
            fig.tight_layout()

            out = os.path.join(CM_DIR, f"cm_{fs_name}_{model_name}.png")
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"Saved: {out}")


# ── F1 heatmap ────────────────────────────────────────────────────────────────

def plot_f1_heatmap():
    test_csv = os.path.join(RESULTS_DIR, "test_results.csv")
    if not os.path.exists(test_csv):
        print("[SKIP] test_results.csv not found — run train.py first")
        return

    df = pd.read_csv(test_csv)
    pivot = df.pivot_table(
        index="feature_set", columns="model", values="f1", aggfunc="first"
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd",
        vmin=0.5, vmax=1.0, ax=ax, linewidths=0.5,
    )
    ax.set_title("F1-Score Heatmap: Feature Set × Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Feature Set")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "f1_heatmap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ── learning curves ───────────────────────────────────────────────────────────

def plot_learning_curves(feature_set: str = "tfidf", random_state: int = 42):
    try:
        X, y = _load_feature_set(feature_set)
    except FileNotFoundError:
        print(f"[SKIP] {feature_set} not found")
        return

    scaler = MaxAbsScaler()
    X_s = scaler.fit_transform(X)

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            n_jobs=-1, random_state=random_state,
        ),
    }

    train_sizes = np.linspace(0.1, 1.0, 8)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    fig, axes = plt.subplots(1, len(models), figsize=(12, 5), sharey=True)
    for ax, (mname, model) in zip(axes, models.items()):
        sizes, train_sc, val_sc = learning_curve(
            model, X_s, y,
            train_sizes=train_sizes,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )
        ax.plot(sizes, train_sc.mean(axis=1), "o-", label="Train F1")
        ax.fill_between(sizes,
                        train_sc.mean(1) - train_sc.std(1),
                        train_sc.mean(1) + train_sc.std(1), alpha=0.15)
        ax.plot(sizes, val_sc.mean(axis=1), "s--", label="Val F1")
        ax.fill_between(sizes,
                        val_sc.mean(1) - val_sc.std(1),
                        val_sc.mean(1) + val_sc.std(1), alpha=0.15)
        ax.set_title(f"{mname}\n(features: {feature_set})")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("F1-Score")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Learning Curves — {feature_set} features", fontsize=13)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "learning_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


# ── metrics summary ───────────────────────────────────────────────────────────

def generate_summary():
    test_csv = os.path.join(RESULTS_DIR, "test_results.csv")
    if not os.path.exists(test_csv):
        print("[SKIP] test_results.csv not found — run train.py first")
        return

    df = pd.read_csv(test_csv)
    out = os.path.join(RESULTS_DIR, "metrics_summary.csv")
    df.to_csv(out, index=False)
    print(f"\n--- Metrics Summary ---")
    print(df.to_string(index=False))
    print(f"\nSaved: {out}")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning-curves", action="store_true",
                        help="Generate learning curve plots (slow)")
    parser.add_argument("--feature-set", default="tfidf",
                        help="Feature set for learning curves (default: tfidf)")
    parser.add_argument(
        "--feature-sets", nargs="+",
        default=["tfidf", "metrics", "ast"],
        help="Feature sets to plot confusion matrices for"
    )
    args = parser.parse_args()

    print("Generating confusion matrices …")
    plot_confusion_matrices(feature_sets=args.feature_sets)

    print("\nGenerating F1 heatmap …")
    plot_f1_heatmap()

    print("\nGenerating metrics summary …")
    generate_summary()

    if args.learning_curves:
        print(f"\nGenerating learning curves for '{args.feature_set}' …")
        plot_learning_curves(feature_set=args.feature_set)


if __name__ == "__main__":
    main()
