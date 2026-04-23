"""
Leave-One-Project-Out (LOPO) cross-project generalisation experiment.

Protocol:
  For each project P in {Closure, Lang, Math, Time}:
    - Train on all D4J samples NOT from P  (+ CodeSearchNet non-buggy)
    - Test  on all D4J samples from P

This evaluates whether models trained on some projects generalise to unseen
projects — a much harder and more realistic evaluation than random splits.

Expected finding: F1 will be lower than the random-split baseline, and will
vary by project (Closure tends to be the hardest due to JS-interop code).

Outputs:
  results/cross_project_results.csv
  results/plots/cross_project_f1.png
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.preprocessing import MaxAbsScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_DIR     = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR    = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

D4J_PROJECTS = ["Closure", "Lang", "Math", "Time"]


def _load_full_feature_set(name: str):
    if name == "tfidf":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_tfidf.npz"))
        y = np.load(os.path.join(DATA_DIR, "tfidf_labels.npy"))
    elif name == "metrics":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_metrics.npz"))
        y = np.load(os.path.join(DATA_DIR, "metrics_labels.npy"))
    elif name == "ast":
        X = sparse.load_npz(os.path.join(DATA_DIR, "features_ast.npz"))
        y = np.load(os.path.join(DATA_DIR, "ast_labels.npy"))
    else:
        raise ValueError(f"Unknown feature set: {name}")
    return X, y


def _get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", n_jobs=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42,
        ),
        "HistGBM": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=6,
            min_samples_leaf=20, class_weight="balanced", random_state=42,
        ),
    }


def _score(y_true, y_pred):
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def run(feature_sets=None):
    if feature_sets is None:
        feature_sets = ["tfidf", "metrics", "ast"]

    df_meta = pd.read_csv(os.path.join(DATA_DIR, "dataset.csv"))

    print("=" * 60)
    print("Cross-Project (LOPO) Experiment")
    print(f"Hold-out projects: {D4J_PROJECTS}")

    # Print project sizes
    for proj in D4J_PROJECTS:
        mask = df_meta["project"] == proj
        buggy = df_meta.loc[mask, "label"].sum()
        total = mask.sum()
        print(f"  {proj:10s}: {total:4d} samples ({buggy} buggy)")

    rows = []

    for fs_name in feature_sets:
        try:
            X, y = _load_full_feature_set(fs_name)
        except FileNotFoundError:
            print(f"[SKIP] {fs_name} not found")
            continue

        print(f"\nFeature set: {fs_name}")

        for hold_out in D4J_PROJECTS:
            test_mask  = (df_meta["project"] == hold_out).values
            # Train: everything that is NOT the held-out project
            # (includes other D4J projects + CodeSearchNet)
            train_mask = ~test_mask

            if test_mask.sum() == 0:
                print(f"  [SKIP] No samples for project {hold_out}")
                continue

            X_tr, y_tr = X[train_mask], y[train_mask]
            X_te, y_te = X[test_mask],  y[test_mask]

            # Check that test set has both classes
            if len(np.unique(y_te)) < 2:
                print(f"  [SKIP] {hold_out} test set has only one class")
                continue

            scaler = MaxAbsScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

            for model_name, model in _get_models().items():
                needs_dense = isinstance(model, HistGradientBoostingClassifier)
                def _prep(mat):
                    return mat.toarray() if needs_dense and sparse.issparse(mat) else mat
                try:
                    model.fit(_prep(X_tr), y_tr)
                    preds = model.predict(_prep(X_te))
                    s = _score(y_te, preds)
                except Exception as e:
                    print(f"  ERROR {model_name} on {hold_out}: {e}")
                    continue

                rows.append({
                    "feature_set": fs_name,
                    "model": model_name,
                    "held_out_project": hold_out,
                    "test_samples": int(test_mask.sum()),
                    "test_buggy": int(y_te.sum()),
                    **s,
                })
                print(f"  held-out={hold_out:8s} | {model_name:20s} | "
                      f"F1={s['f1']:.4f}  prec={s['precision']:.4f}  rec={s['recall']:.4f}")

    result_df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "cross_project_results.csv")
    result_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    # Mean LOPO F1 per (feature_set, model)
    if not result_df.empty:
        print("\n--- Mean LOPO F1 (averaged across held-out projects) ---")
        summary = result_df.groupby(["feature_set", "model"])["f1"].agg(["mean", "std"]).round(4)
        print(summary.to_string())

    _plot_results(result_df)
    return result_df


def _plot_results(df: pd.DataFrame):
    if df.empty:
        return

    projects  = D4J_PROJECTS
    features  = df["feature_set"].unique().tolist()
    models    = df["model"].unique().tolist()
    short_m   = {"LogisticRegression": "LR", "RandomForest": "RF",
                 "HistGBM": "GBM", "LinearSVM": "SVM"}

    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4.5), sharey=False)
    if len(features) == 1:
        axes = [axes]

    colors = ["#990000", "#FFCC00", "#2E4057", "#33AA66"]

    for ax, fs in zip(axes, features):
        sub = df[df["feature_set"] == fs]
        x = np.arange(len(projects))
        width = 0.8 / max(len(models), 1)

        for mi, model in enumerate(models):
            msub = sub[sub["model"] == model]
            vals = [float(msub[msub["held_out_project"] == p]["f1"].values[0])
                    if len(msub[msub["held_out_project"] == p]) else 0
                    for p in projects]
            offset = (mi - len(models)/2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width,
                          label=short_m.get(model, model),
                          color=colors[mi % len(colors)], alpha=0.85)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(projects)
        ax.set_title(f"Feature: {fs}", fontsize=12, fontweight="bold")
        ax.set_ylabel("F1 Score")
        ax.set_ylim(0, 1.1)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)

        # Also draw the random-split F1 baseline as a dashed line
        rnd_path = os.path.join(RESULTS_DIR, "test_results.csv")
        if os.path.exists(rnd_path):
            rnd = pd.read_csv(rnd_path)
            rnd_sub = rnd[rnd["feature_set"] == fs]
            if not rnd_sub.empty:
                baseline = rnd_sub["f1"].mean()
                ax.axhline(baseline, color="gray", lw=1.2, ls="--",
                           label=f"Random-split avg ({baseline:.3f})")
                ax.legend(fontsize=8)

    fig.suptitle("Leave-One-Project-Out F1\n"
                 "(Dashed = random-split baseline avg)", fontsize=13)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "cross_project_f1.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    run()
