"""
Statistical significance testing across model × feature-set configurations.

For every pair of configurations we run:
  - Wilcoxon signed-rank test on the 5 paired CV F1 scores
    (non-parametric; does not assume normality; appropriate for small n=5)
  - Paired t-test for cross-validation (as a second reference)
  - Bonferroni correction applied to all p-values (family-wise error control)

Outputs:
  results/significance_wilcoxon.csv  — pairwise p-values (raw + corrected)
  results/plots/significance_heatmap.png
"""

import os
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon, ttest_rel

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR    = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def _load_cv_f1(cv_csv: str) -> pd.DataFrame:
    """
    Load cv_results.csv and return a DataFrame with columns:
      config, fold_1, fold_2, …, fold_k
    where config = f"{feature_set}__{model}".
    """
    df = pd.read_csv(cv_csv)
    configs = []
    for (fs, model), grp in df.groupby(["feature_set", "model"]):
        row = {"config": f"{fs}__{model}"}
        for i, f1 in enumerate(sorted(grp["f1"].values)):
            row[f"fold_{i+1}"] = f1
        configs.append(row)
    return pd.DataFrame(configs).set_index("config")


def run(cv_csv: str = None, alpha: float = 0.05) -> pd.DataFrame:
    if cv_csv is None:
        cv_csv = os.path.join(RESULTS_DIR, "cv_results.csv")
    if not os.path.exists(cv_csv):
        raise FileNotFoundError(f"Run src/train.py first to generate {cv_csv}")

    cv = _load_cv_f1(cv_csv)
    configs = cv.index.tolist()
    n_configs = len(configs)
    n_comparisons = n_configs * (n_configs - 1) // 2

    print(f"Configurations: {n_configs}")
    print(f"Pairwise comparisons: {n_comparisons}")
    print(f"Bonferroni-corrected α = {alpha / n_comparisons:.5f}")

    records = []
    for a, b in itertools.combinations(configs, 2):
        scores_a = cv.loc[a].values.astype(float)
        scores_b = cv.loc[b].values.astype(float)
        diff = scores_a - scores_b

        # Wilcoxon requires at least one non-zero difference
        if np.all(diff == 0):
            w_stat, w_p = np.nan, 1.0
        else:
            try:
                w_stat, w_p = wilcoxon(scores_a, scores_b, alternative="two-sided")
            except ValueError:
                w_stat, w_p = np.nan, 1.0

        # Paired t-test (parametric reference)
        try:
            t_stat, t_p = ttest_rel(scores_a, scores_b)
        except Exception:
            t_stat, t_p = np.nan, 1.0

        mean_diff = np.mean(diff)
        records.append({
            "config_a": a,
            "config_b": b,
            "mean_f1_a": round(np.mean(scores_a), 5),
            "mean_f1_b": round(np.mean(scores_b), 5),
            "mean_diff": round(mean_diff, 5),
            "wilcoxon_stat": round(w_stat, 4) if not np.isnan(w_stat) else np.nan,
            "wilcoxon_p_raw": round(w_p, 6),
            "ttest_p_raw": round(t_p, 6),
        })

    results = pd.DataFrame(records)

    # Bonferroni correction
    results["wilcoxon_p_bonf"] = np.minimum(
        results["wilcoxon_p_raw"] * n_comparisons, 1.0
    ).round(6)
    results["ttest_p_bonf"] = np.minimum(
        results["ttest_p_raw"] * n_comparisons, 1.0
    ).round(6)
    results["significant"] = results["wilcoxon_p_bonf"] < alpha

    out_csv = os.path.join(RESULTS_DIR, "significance_wilcoxon.csv")
    results.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    sig_pairs = results[results["significant"]]
    print(f"\nSignificantly different pairs (Bonferroni-corrected α={alpha}): "
          f"{len(sig_pairs)} / {n_comparisons}")
    if len(sig_pairs):
        print(sig_pairs[["config_a", "config_b", "mean_diff",
                          "wilcoxon_p_bonf"]].to_string(index=False))

    _plot_heatmap(cv, results, configs)
    return results


def _plot_heatmap(cv: pd.DataFrame, results: pd.DataFrame, configs: list):
    n = len(configs)
    p_matrix  = np.ones((n, n))
    sig_matrix = np.zeros((n, n), dtype=bool)
    idx = {c: i for i, c in enumerate(configs)}

    for _, row in results.iterrows():
        i, j = idx[row["config_a"]], idx[row["config_b"]]
        p_matrix[i, j] = row["wilcoxon_p_bonf"]
        p_matrix[j, i] = row["wilcoxon_p_bonf"]
        sig_matrix[i, j] = sig_matrix[j, i] = row["significant"]

    # Shorten config labels for readability
    short = [c.replace("LogisticRegression", "LR")
              .replace("LinearSVM", "SVM")
              .replace("RandomForest", "RF")
              .replace("HistGBM", "GBM")
              .replace("__", "\n")
              for c in configs]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # p-value heatmap (log scale)
    log_p = -np.log10(np.clip(p_matrix, 1e-10, 1))
    np.fill_diagonal(log_p, 0)
    sns.heatmap(log_p, xticklabels=short, yticklabels=short,
                cmap="Blues", ax=axes[0], linewidths=0.3,
                cbar_kws={"label": "−log₁₀(p_bonf)"})
    axes[0].set_title("Pairwise Significance\n(Wilcoxon, Bonferroni-corrected)", fontsize=12)

    # Mean F1 bar chart
    mean_f1 = cv.mean(axis=1).sort_values(ascending=True)
    short_sorted = [c.replace("LogisticRegression", "LR")
                     .replace("LinearSVM", "SVM")
                     .replace("RandomForest", "RF")
                     .replace("HistGBM", "GBM")
                     .replace("__", " / ")
                    for c in mean_f1.index]
    colors = ["#990000" if v > 0.9 else "#FFCC00" if v > 0.8 else "#cccccc"
              for v in mean_f1.values]
    axes[1].barh(short_sorted, mean_f1.values, color=colors, edgecolor="white")
    axes[1].set_xlabel("Mean CV F1")
    axes[1].set_title("CV F1 by Configuration", fontsize=12)
    axes[1].axvline(0.9, color="gray", lw=0.8, ls="--", alpha=0.6)
    for i, v in enumerate(mean_f1.values):
        axes[1].text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "significance_heatmap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    run()
