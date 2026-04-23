"""
Same-source experiment: train and test on Defects4J samples only.

Motivation: the main pipeline's 0.957 F1 may be inflated because the two
data sources (D4J = buggy-heavy, CodeSearchNet = all non-buggy) have very
different lexical distributions. A classifier can achieve high accuracy by
learning "which source is this from?" rather than "is this code buggy?"

This experiment isolates D4J data (4169 buggy + 117 non-buggy) and re-runs
the same feature sets and models under the same protocol.

Findings to report:
  - If F1 drops significantly → original result was inflated by source shift
  - If F1 holds → original result is genuinely about code patterns

Outputs:
  results/same_source_results.csv
  results/plots/same_source_comparison.png
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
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


def _load_feature_set(name: str, d4j_mask: np.ndarray):
    """Load a feature set and filter to D4J-only rows."""
    if name == "tfidf":
        X_full = sparse.load_npz(os.path.join(DATA_DIR, "features_tfidf.npz"))
        y_full = np.load(os.path.join(DATA_DIR, "tfidf_labels.npy"))
    elif name == "metrics":
        X_full = sparse.load_npz(os.path.join(DATA_DIR, "features_metrics.npz"))
        y_full = np.load(os.path.join(DATA_DIR, "metrics_labels.npy"))
    elif name == "ast":
        X_full = sparse.load_npz(os.path.join(DATA_DIR, "features_ast.npz"))
        y_full = np.load(os.path.join(DATA_DIR, "ast_labels.npy"))
    else:
        raise ValueError(f"Unknown feature set: {name}")
    return X_full[d4j_mask], y_full[d4j_mask]


def _get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", n_jobs=-1,
        ),
        "LinearSVM": LinearSVC(max_iter=2000, C=1.0, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42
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


def run(feature_sets=None, n_splits=5, random_state=42):
    if feature_sets is None:
        feature_sets = ["tfidf", "metrics", "ast"]

    # Build D4J-only mask from dataset.csv
    df = pd.read_csv(os.path.join(DATA_DIR, "dataset.csv"))
    d4j_mask = (df["source"] == "defects4j").values
    d4j_df = df[d4j_mask]

    print("=" * 60)
    print("Same-Source Experiment: Defects4J only")
    print(f"  Samples : {d4j_mask.sum()}")
    print(f"  Buggy   : {d4j_df['label'].sum()}")
    print(f"  Non-buggy: {(d4j_df['label'] == 0).sum()}")
    print(f"  Buggy ratio: {d4j_df['label'].mean():.3f}  ← note severe imbalance")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []

    for fs_name in feature_sets:
        try:
            X, y = _load_feature_set(fs_name, d4j_mask)
        except FileNotFoundError:
            print(f"[SKIP] {fs_name} features not found")
            continue

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )
        scaler = MaxAbsScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        for model_name, model in _get_models().items():
            needs_dense = isinstance(model, HistGradientBoostingClassifier)
            def _prep(mat):
                return mat.toarray() if needs_dense and sparse.issparse(mat) else mat

            cv_f1s = []
            for tr_idx, val_idx in skf.split(X_tr, y_tr):
                try:
                    model.fit(_prep(X_tr[tr_idx]), y_tr[tr_idx])
                    preds = model.predict(_prep(X_tr[val_idx]))
                    cv_f1s.append(f1_score(y_tr[val_idx], preds, zero_division=0))
                except Exception:
                    cv_f1s.append(0.0)

            model.fit(_prep(X_tr), y_tr)
            test_preds = model.predict(_prep(X_te))
            s = _score(y_te, test_preds)

            rows.append({
                "feature_set": fs_name, "model": model_name,
                "cv_f1_mean": round(np.mean(cv_f1s), 4),
                "cv_f1_std": round(np.std(cv_f1s), 4),
                **s,
                "experiment": "same_source_d4j",
            })
            print(f"  {fs_name:8s} | {model_name:20s} | "
                  f"CV F1={np.mean(cv_f1s):.4f}±{np.std(cv_f1s):.4f} | "
                  f"Test F1={s['f1']:.4f}")

    result_df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "same_source_results.csv")
    result_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    _plot_comparison(result_df)
    return result_df


def _plot_comparison(same_df: pd.DataFrame):
    """Compare same-source vs mixed-source F1."""
    mixed_path = os.path.join(RESULTS_DIR, "test_results.csv")
    if not os.path.exists(mixed_path):
        return
    mixed_df = pd.read_csv(mixed_path)

    features = [f for f in ["tfidf", "metrics", "ast"] if f in same_df["feature_set"].values]
    models   = [m for m in ["LogisticRegression", "LinearSVM", "RandomForest", "HistGBM"]
                if m in same_df["model"].values]

    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4.5), sharey=True)
    if len(features) == 1:
        axes = [axes]

    for ax, fs in zip(axes, features):
        x = np.arange(len(models))
        w = 0.38
        mixed_vals = []
        same_vals  = []
        for m in models:
            mr = mixed_df[(mixed_df["feature_set"] == fs) & (mixed_df["model"] == m)]
            sr = same_df[(same_df["feature_set"] == fs)   & (same_df["model"] == m)]
            mixed_vals.append(float(mr["f1"].values[0]) if len(mr) else 0)
            same_vals.append(float(sr["f1"].values[0])  if len(sr) else 0)

        bars1 = ax.bar(x - w/2, mixed_vals, w, label="Mixed (D4J + CSN)", color="#990000", alpha=0.85)
        bars2 = ax.bar(x + w/2, same_vals,  w, label="D4J Only",          color="#2E4057", alpha=0.85)
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        short = [m.replace("LogisticRegression","LR")
                  .replace("LinearSVM","SVM")
                  .replace("RandomForest","RF")
                  .replace("HistGBM","GBM") for m in models]
        ax.set_xticks(x)
        ax.set_xticklabels(short)
        ax.set_title(f"Feature: {fs}", fontsize=12, fontweight="bold")
        ax.set_ylabel("F1 Score")
        ax.set_ylim(0, 1.08)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Mixed-Source vs D4J-Only F1\n"
                 "(Drop = evidence of source-shift inflation)", fontsize=13)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "same_source_comparison.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    run()
