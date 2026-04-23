"""
Phase 3: Model Training and Cross-Validation

For each feature set (tfidf, metrics, ast, combined) × each model (LR, SVM, RF, HistGBM):
  - 80/20 stratified train/test split
  - 5-fold stratified cross-validation on train set
  - Final evaluation on held-out test set

Outputs:
  results/cv_results.csv        — fold-level CV scores
  results/test_results.csv      — test-set scores per configuration
  results/models/               — saved .joblib model files
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MaxAbsScaler
from joblib import dump

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── feature loaders ──────────────────────────────────────────────────────────

def _load_feature_set(name: str):
    """Return (X, y) for a given feature set name."""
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
        # tfidf + metrics + ast concatenated
        X_t = sparse.load_npz(os.path.join(DATA_DIR, "features_tfidf.npz"))
        X_m = sparse.load_npz(os.path.join(DATA_DIR, "features_metrics.npz"))
        X_a = sparse.load_npz(os.path.join(DATA_DIR, "features_ast.npz"))
        X = sparse.hstack([X_t, X_m, X_a], format="csr")
        y = np.load(os.path.join(DATA_DIR, "tfidf_labels.npy"))
    else:
        raise ValueError(f"Unknown feature set: {name}")
    return X, y


# ── model definitions ────────────────────────────────────────────────────────

def _get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", n_jobs=-1,
        ),
        "LinearSVM": LinearSVC(
            max_iter=2000, C=1.0,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=None,
            class_weight="balanced", n_jobs=-1, random_state=42,
        ),
        "HistGBM": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05,
            max_depth=6, min_samples_leaf=20,
            class_weight="balanced", random_state=42,
        ),
    }


# ── evaluation helper ────────────────────────────────────────────────────────

def _score(y_true, y_pred) -> dict:
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


# ── main training loop ───────────────────────────────────────────────────────

def run(
    feature_sets: list = None,
    n_splits: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
):
    if feature_sets is None:
        feature_sets = ["tfidf", "metrics", "ast", "combined"]

    # Check which feature sets are available
    available = []
    for fs in feature_sets:
        try:
            _load_feature_set(fs)
            available.append(fs)
        except FileNotFoundError:
            print(f"[SKIP] Feature set '{fs}' not found — run feature extraction first.")
    feature_sets = available

    cv_rows = []
    test_rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for fs_name in feature_sets:
        print(f"\n{'='*60}")
        print(f"Feature set: {fs_name}")
        X, y = _load_feature_set(fs_name)
        print(f"  Shape: {X.shape}  Buggy: {y.sum()}  Non-buggy: {(y==0).sum()}")

        # 80/20 split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        # Scale sparse matrices (MaxAbsScaler preserves sparsity)
        scaler = MaxAbsScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        for model_name, model in _get_models().items():
            print(f"\n  Model: {model_name}")

            # HistGBM does not accept sparse matrices — densify for it
            needs_dense = isinstance(model, HistGradientBoostingClassifier)
            def _prep(mat):
                return mat.toarray() if needs_dense and sparse.issparse(mat) else mat

            # CV on train set
            fold_scores = []
            for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
                Xtr  = _prep(X_train[tr_idx])
                Xval = _prep(X_train[val_idx])
                ytr, yval = y_train[tr_idx], y_train[val_idx]
                try:
                    model.fit(Xtr, ytr)
                    preds = model.predict(Xval)
                    s = _score(yval, preds)
                    fold_scores.append(s)
                    cv_rows.append({
                        "feature_set": fs_name,
                        "model": model_name,
                        "fold": fold + 1,
                        **s,
                    })
                    print(f"    fold {fold+1}: acc={s['accuracy']:.4f}  f1={s['f1']:.4f}")
                except Exception as e:
                    print(f"    fold {fold+1}: FAILED ({e})")

            if fold_scores:
                mean_f1 = np.mean([s["f1"] for s in fold_scores])
                print(f"  CV mean F1: {mean_f1:.4f}")

            # Final test evaluation (retrain on full train set)
            try:
                model.fit(_prep(X_train), y_train)
                test_preds = model.predict(_prep(X_test))
                ts = _score(y_test, test_preds)
                test_rows.append({
                    "feature_set": fs_name,
                    "model": model_name,
                    **ts,
                })
                print(f"  Test:  acc={ts['accuracy']:.4f}  prec={ts['precision']:.4f}"
                      f"  rec={ts['recall']:.4f}  f1={ts['f1']:.4f}")

                # Save fitted model
                model_path = os.path.join(MODELS_DIR, f"{fs_name}_{model_name}.joblib")
                dump({"model": model, "scaler": scaler}, model_path)
            except Exception as e:
                print(f"  Test eval FAILED: {e}")

    # Save results
    cv_df = pd.DataFrame(cv_rows)
    test_df = pd.DataFrame(test_rows)

    cv_path = os.path.join(RESULTS_DIR, "cv_results.csv")
    test_path = os.path.join(RESULTS_DIR, "test_results.csv")
    cv_df.to_csv(cv_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n{'='*60}")
    print(f"CV results saved:   {cv_path}")
    print(f"Test results saved: {test_path}")

    # Print summary table
    if not test_df.empty:
        print("\n--- Test Results Summary ---")
        pivot = test_df.pivot_table(
            index="feature_set", columns="model", values="f1", aggfunc="first"
        ).round(4)
        print(pivot.to_string())

    return cv_df, test_df


if __name__ == "__main__":
    # Optionally pass feature set names as CLI args
    fs = sys.argv[1:] if len(sys.argv) > 1 else None
    run(feature_sets=fs)
