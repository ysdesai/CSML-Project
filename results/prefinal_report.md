# CSCI 567 — Code Quality Prediction: Pre-Final Check-in Report

**Team**: Saurav Sharma, Yash Desai, Shubham Wani  
**Course**: CSCI 567 (Spring 2026, USC)  
**Date**: April 22, 2026

---

## 1. Dataset Description

| Property | Value |
|---|---|
| Total samples | 9,284 |
| Buggy (label=1) | 4,169 (44.9%) |
| Non-buggy (label=0) | 5,115 (55.1%) |
| Class balance | ~45/55 — no aggressive resampling needed |

**Sources:**

- **Buggy methods (4,169)**: Extracted from Defects4J v3 projects (`Lang`, `Math`, `Time`, `Closure`) using `git show` on bug-inducing commits. Method boundaries detected via brace-counting heuristic.
- **Non-buggy methods (5,115)**: 4,998 from CodeSearchNet Java (HuggingFace streaming) + 117 fixed-version methods from Defects4J.

The dataset covers diverse Java bug types: string/numeric parsing errors (`Lang`), algorithmic errors (`Math`), time-zone handling (`Time`), and JavaScript-interop bugs (`Closure`).

---

## 2. Feature Extraction Methodology

Three independent feature sets were extracted from each code snippet:

### 2a. TF-IDF Features (Token-based)
- Java-specific tokenizer: collapses string/char literals, numeric literals, and inline comments; splits camelCase identifiers
- `TfidfVectorizer` with `max_features=3000`, unigrams + bigrams, `sublinear_tf=True`, `min_df=2`
- **Output**: `data/processed/features_tfidf.npz` — sparse matrix, shape `(9284, 3000)`

### 2b. Static Code Metrics (15 features)
| Feature | Description |
|---|---|
| `loc` | Total lines of code |
| `blank_lines` | Blank line count |
| `comment_lines` | Single-line comment (`//`) lines |
| `code_lines` | `loc - blank - comment` |
| `char_count` | Total character count |
| `avg_line_len` | Mean chars per non-blank line |
| `num_params` | Estimated parameter count (comma heuristic) |
| `num_variables` | Local variable declarations (regex) |
| `num_operators` | Arithmetic + comparison + logical operators |
| `cyclomatic` | McCabe complexity (1 + decision points) |
| `max_nesting` | Maximum brace nesting depth |
| `num_return` | `return` statement count |
| `num_exceptions` | `throw/catch/throws` count |
| `num_loops` | `for/while/do` count |
| `num_conditions` | `if/else/switch` count |

**Output**: `data/processed/features_metrics.npz` + `features_metrics.csv`, shape `(9284, 15)`

### 2c. AST Structural Features (36 features)
- Parsed with `javalang` library; bare method snippets wrapped in synthetic class/method bodies for valid parse entry
- Counts 36 AST node types: declarations, control-flow, exception handling, expressions, type references
- **Parse failure rate**: 39/9,284 (0.4%) — failed snippets assigned zero vectors
- **Output**: `data/processed/features_ast.npz`, shape `(9284, 36)`

---

## 3. Model Training Setup

- **Models**: Logistic Regression, Linear SVM (`LinearSVC`), Random Forest (200 trees)
- **Cross-validation**: 5-fold stratified CV on 80% train split
- **Test set**: 20% stratified held-out split (fixed `random_state=42`)
- **Scaling**: `MaxAbsScaler` (preserves sparse structure)
- **Class weighting**: `class_weight='balanced'` on all models

---

## 4. Results

### 4a. Test-Set Performance

| Feature Set | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **TF-IDF** | **Logistic Regression** | **0.9612** | **0.9461** | **0.9688** | **0.9573** |
| TF-IDF | Linear SVM | 0.9585 | 0.9490 | 0.9592 | 0.9541 |
| TF-IDF | Random Forest | 0.9515 | 0.9515 | 0.9400 | 0.9457 |
| Metrics | Logistic Regression | 0.7275 | 0.6794 | 0.7446 | 0.7105 |
| Metrics | Linear SVM | 0.7329 | 0.6829 | 0.7566 | 0.7179 |
| Metrics | **Random Forest** | **0.8670** | **0.8898** | **0.8034** | **0.8444** |
| AST | Logistic Regression | 0.7442 | 0.6581 | 0.8957 | 0.7588 |
| AST | Linear SVM | 0.7846 | 0.7039 | 0.8981 | 0.7893 |
| AST | **Random Forest** | **0.8912** | **0.9191** | **0.8309** | **0.8728** |

### 4b. 5-Fold CV Mean F1 (on training split)

| Feature Set | LR | LinearSVM | RandomForest |
|---|---|---|---|
| TF-IDF | 0.9603 | 0.9563 | 0.9524 |
| Metrics | 0.7181 | 0.7183 | 0.8499 |
| AST | 0.7452 | 0.7758 | 0.8817 |

---

## 5. Key Findings

**1. TF-IDF dominates all other feature sets.**  
Token-level patterns (variable names, operators, keywords) are by far the strongest predictor of bugs. LR + TF-IDF achieves F1 = 0.957 — near-ceiling on this dataset. This suggests that lexical patterns specific to buggy code (unusual variable names, error-prone API calls) are highly discriminative.

**2. Random Forest is best for structured features (Metrics, AST).**  
LR and SVM struggle with the 15-dim metrics and 36-dim AST features (F1 ≈ 0.71–0.79), while RF achieves F1 = 0.844 on metrics and 0.873 on AST. This is consistent with RF's ability to capture non-linear feature interactions (e.g., high cyclomatic complexity AND deep nesting together are more predictive than either alone).

**3. AST features outperform raw metrics for all models.**  
Despite metrics (15-dim) being simpler, AST (36-dim) provides richer structural signal. RF on AST (0.873) beats RF on metrics (0.844), suggesting that node-type frequency captures important structural complexity that scalar metrics miss.

**4. Linear models need lexical context.**  
LR and SVM on metrics/AST show high recall but low precision (LR+AST: recall=0.896, precision=0.658), meaning they over-predict bugs. This false-positive bias likely reflects that bug-prone structural patterns (deep nesting, many conditions) appear in complex but correct code too.

**5. Excellent generalization — no overfitting.**  
CV F1 and test F1 are within 0.5–1% for all configurations, indicating the 9,284-sample dataset is sufficient for stable models at this feature dimension.

---

## 6. What Worked / What Didn't

| | What worked | Limitation |
|---|---|---|
| **TF-IDF** | Very high F1; fast; no parsing needed | Sensitive to variable naming conventions across projects |
| **Metrics** | Interpretable; fast; no dependencies | Too coarse — 15 scalars lose intra-method structure |
| **AST** | Captures control-flow structure; RF works well | `javalang` struggles with snippets not in class context; slow (~4 min for 9K samples) |
| **Dataset** | Balanced, diverse, two independent sources | D4J method extraction is heuristic (brace-counting); some snippets may be malformed |

---

## 7. Limitations & Next Steps

**Current limitations:**
- Method-level labeling: all methods from a buggy commit are labeled 1, not just the changed lines. This may introduce false positives (methods in the same file that weren't actually buggy).
- `Closure` project contains JavaScript-interop Java, which may not generalize to pure Java bugs.
- No combined feature set tested yet (TF-IDF + Metrics + AST).

**Next steps (Week 2):**
1. Train models on combined feature set (TF-IDF + Metrics + AST)
2. Learning curve analysis to understand data efficiency
3. Error analysis: inspect false positives/negatives per project (`Lang`, `Math`, `Closure`)
4. Feature importance from Random Forest (top AST node types and TF-IDF tokens driving predictions)

---

## 8. Artifacts

| File | Description |
|---|---|
| `data/processed/dataset.csv` | 9,284 labeled Java snippets |
| `data/processed/features_tfidf.npz` | TF-IDF matrix (9284 × 3000) |
| `data/processed/features_metrics.npz` | Metrics matrix (9284 × 15) |
| `data/processed/features_ast.npz` | AST matrix (9284 × 36) |
| `results/test_results.csv` | Test-set scores for all 9 configs |
| `results/cv_results.csv` | Fold-level CV scores |
| `results/metrics_summary.csv` | Full metrics table |
| `results/plots/f1_heatmap.png` | F1 heatmap (feature × model) |
| `results/plots/learning_curves.png` | Learning curves for TF-IDF features |
| `results/confusion_matrices/` | 9 confusion matrix plots |
| `results/models/` | Saved `.joblib` model files |
