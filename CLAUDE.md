# CSCI 567 Code Quality Prediction Project — Development Guide

## Project Overview

**Goal**: Predict buggy vs non-buggy Java code using machine learning.

**Team**: Saurav Sharma, Yash Desai, Shubham Wani  
**Course**: CSCI 567 (Spring 2026, USC)  
**Deadline**: Pre-final check-in **April 20–24, 2026** (~11 days from April 9)

### Key Research Questions

1. Can ML detect buggy code using static features?
2. Which feature types work best: tokens (TF-IDF), code metrics (LOC, complexity), or AST patterns?
3. How do Logistic Regression, SVM, and Random Forest compare?
4. How does performance scale with dataset size?

---

## Development Status

### ✅ Phase 1: Data Collection (COMPLETED)

**Output**: `data/processed/dataset.csv` — 9,284 Java code snippets, labeled buggy (1) or non-buggy (0)

**Sources**:
- **Buggy methods** (4,169): Extracted from Defects4J repository `Lang`, `Math`, `Time`, `Closure` projects using plain git (no Perl CLI)
- **Non-buggy methods** (5,115): 4,998 from CodeSearchNet Java + 117 from Defects4J fixed versions

**Class Balance**: 45% buggy, 55% non-buggy (good — no aggressive weighting needed)

**Key Files**:
- `src/data_loader.py` — loads & combines datasets
- `src/defects4j_extractor.py` — extracts Java methods from D4J repos via git
- `data/raw/defects4j/` — cloned D4J repo with project_repos and metadata
- `data/raw/d4j_cli_extracted.csv` — D4J extracts
- `data/processed/dataset.csv` — final combined dataset

---

### ✅ Phase 2: Feature Extraction (COMPLETED — April 22, 2026)

**All 3 feature sets extracted and saved to `data/processed/`.**

#### 2a. TF-IDF Features — `src/features/tfidf.py`
- Custom Java tokenizer: collapses string/char/numeric literals, strips comments, splits camelCase
- `TfidfVectorizer(max_features=3000, ngram_range=(1,2), sublinear_tf=True, min_df=2)`
- **Output**: `data/processed/features_tfidf.npz` — shape `(9284, 3000)`, `tfidf_labels.npy`, `tfidf_vectorizer.joblib`

#### 2b. Static Code Metrics — `src/features/metrics.py`
15 features extracted via regex (no Java runtime needed):
`loc`, `blank_lines`, `comment_lines`, `code_lines`, `char_count`, `avg_line_len`,
`num_params`, `num_variables`, `num_operators`, `cyclomatic`, `max_nesting`,
`num_return`, `num_exceptions`, `num_loops`, `num_conditions`
- **Output**: `data/processed/features_metrics.npz` + `features_metrics.csv` — shape `(9284, 15)`

#### 2c. AST Structural Features — `src/features/ast_features.py`
- Parsed with `javalang`; bare snippets wrapped in synthetic class/method bodies for valid parse
- Counts 36 AST node types (MethodDeclaration, IfStatement, ForStatement, CatchClause, etc.)
- Parse failure rate: **39/9284 (0.4%)** — failed snippets get zero vectors
- **Output**: `data/processed/features_ast.npz` — shape `(9284, 36)`, `ast_labels.npy`

**Feature files**:
```
src/features/
├── __init__.py
├── tfidf.py         ✅ implemented
├── metrics.py       ✅ implemented
└── ast_features.py  ✅ implemented
```

---

### ✅ Phase 3: Model Training & Evaluation (COMPLETED — April 22, 2026)

#### Setup — `src/train.py`
- **Models**: Logistic Regression, LinearSVM, Random Forest (200 trees), **HistGradientBoosting** (300 iters, lr=0.05)
- **Feature sets**: tfidf, metrics, ast, **combined** (TF-IDF + Metrics + AST concatenated, 3051-dim)
- **Split**: 80/20 stratified train/test (`random_state=42`)
- **CV**: 5-fold `StratifiedKFold` on train set
- **Scaling**: `MaxAbsScaler` (preserves sparse structure); HistGBM receives `.toarray()` dense conversion
- **Outputs**: `results/cv_results.csv`, `results/test_results.csv`, `results/models/*.joblib`

#### Results — Test-Set F1 (16 configurations)

| Feature Set | LogReg | LinearSVM | RandomForest | HistGBM |
|---|---|---|---|---|
| **TF-IDF** | **0.9573** | 0.9541 | 0.9457 | 0.9405 |
| Metrics | 0.7105 | 0.7179 | 0.8444 | 0.8328 |
| AST | 0.7588 | 0.7893 | 0.8728 | 0.8683 |
| **Combined** | **0.9580** | 0.9553 | 0.9460 | 0.9499 |

**Best random-split F1**: Combined + Logistic Regression at **0.9580**  
**Key finding**: Combined barely beats TF-IDF alone (0.958 vs 0.957) — TF-IDF features dominate the combined representation.

#### Evaluate — `src/evaluate.py`
- Confusion matrices: `results/confusion_matrices/cm_{feature}_{model}.png` (12 plots)
- F1 heatmap: `results/plots/f1_heatmap.png`
- Learning curves (AST features): `results/plots/learning_curves.png`
- Metrics summary CSV: `results/metrics_summary.csv`

---

### ✅ Phase 4: Additional Analysis (COMPLETED — April 22, 2026)

#### 4a. Learning Curves ✅
- Generated for AST features with LR and Random Forest (chosen as most generalizable)
- Output: `results/plots/learning_curves.png`
- Run: `python3 src/evaluate.py --learning-curves --feature-set ast`

#### 4b. Feature Ablation ✅
- Combined feature set (TF-IDF + Metrics + AST, 3051-dim) trained and evaluated
- Finding: Combined (F1=0.958) barely beats TF-IDF alone (F1=0.957) — TF-IDF dominates
- This is itself an important finding: structural features add no signal beyond lexical ones in random-split evaluation

#### 4c. Statistical Significance Testing ✅ — `src/experiments/significance.py`
- Pairwise Wilcoxon signed-rank test across all 16 configs (120 comparisons)
- Bonferroni correction applied (family-wise α = 0.05 / 120 = 0.00042)
- **Finding**: 0/120 pairs are significantly different after correction
- **Interpretation**: With only n=5 CV folds, Wilcoxon has minimal statistical power — this is a known limitation of 5-fold CV for significance testing; 10-fold or repeated CV would be needed
- Output: `results/significance_wilcoxon.csv`, `results/plots/significance_heatmap.png`

#### 4d. Same-Source Experiment ✅ — `src/experiments/same_source.py`
- Isolates D4J samples only (4169 buggy + 117 non-buggy = 97.3% buggy)
- **Critical finding**: Same-source F1 is *higher* (RF+Metrics=0.985, RF+AST=0.974) but this is largely a trivial result — the all-buggy baseline on D4J-only has F1=0.986 due to severe imbalance
- **Conclusion**: Same-source evaluation is confounded by class imbalance; the deeper source confound issue is captured by the smoking-gun test below
- Output: `results/same_source_results.csv`, `results/plots/same_source_comparison.png`

#### 4f. Source Confound / Dataset Artifact (Discovered April 22, 2026)
- **Root cause of the inflated 0.957 F1**: Source and label are **97.5% correlated** — CodeSearchNet is 100% non-buggy; Defects4J is 97.3% buggy
- **Smoking gun**: A TF-IDF + LR model predicts *which dataset a sample came from* (D4J vs CSN) with F1 = **0.9726**, which is *higher* than predicting the bug label (F1 = 0.9554)
- **Implication**: TF-IDF learned project-specific token distributions (Apache Commons/Closure vocabulary vs diverse open-source Java), not generalizable bug patterns
- **This is NOT classical overfitting** — the CV-to-test gap is < 1% everywhere; the problem is shortcut learning from a confounded dataset
- **Secondary issue**: The TF-IDF vectorizer is fit on the full 9,284-row dataset before the train/test split in `train.py` (features pre-extracted in `src/features/tfidf.py`) — minor vocabulary/IDF leakage into the test set
- **The LOPO experiment is the correct response**: by holding out entire projects, it removes the source-confound signal and measures genuine generalisation (TF-IDF collapses to 0.276; AST holds at 0.830)

#### 4e. Cross-Project Generalisation (LOPO) ✅ — `src/experiments/cross_project.py`
- Leave-One-Project-Out: train on 3 projects + CodeSearchNet, test on held-out project
- **Most important finding of the project** — ranking completely reverses:

| Feature Set | LR (LOPO) | RF (LOPO) | HistGBM (LOPO) |
|---|---|---|---|
| TF-IDF | **0.276** | 0.252 | 0.283 |
| Metrics | 0.675 | 0.483 | 0.544 |
| **AST** | **0.830** | 0.633 | 0.721 |

- TF-IDF collapses from 0.957 → 0.27 under cross-project eval (was memorising project-specific token distributions, not learning generalizable bug patterns)
- AST + LR is the best *generalizable* model (mean LOPO F1 = 0.830)
- Closure is the hardest project to predict (TF-IDF F1=0.06 when held out)
- Output: `results/cross_project_results.csv`, `results/plots/cross_project_f1.png`

---

### ✅ Pre-Final Check-in Deliverables (April 20–24) — ALL DONE

1. ✅ Dataset (`data/processed/dataset.csv`) — 9,284 samples with `project` column
2. ✅ All 3 feature sets extracted and saved (`features_tfidf.npz`, `features_metrics.npz`, `features_ast.npz`)
3. ✅ 16 configs trained (4 features × 4 models) with 5-fold CV and held-out test set
4. ✅ Results tables — `results/test_results.csv` + `results/plots/f1_heatmap.png`
5. ✅ Statistical significance tests — Wilcoxon + Bonferroni across 120 pairs
6. ✅ Same-source experiment — validates/investigates the high random-split F1
7. ✅ Cross-project LOPO — reveals TF-IDF does not generalise; AST+LR is the robust model
8. ✅ Pre-final report — `results/prefinal_report.md`
9. ✅ Presentation — `results/csci567_prefinal_presentation.pptx`

---

## Environment & Setup

### Python Environment
```bash
# Already initialized
source venv/bin/activate

# Requirements installed
pip install -r requirements.txt
```

**Key packages**:
- `scikit-learn` — models & metrics
- `javalang` — Java AST parsing
- `pandas`, `numpy` — data handling
- `matplotlib`, `seaborn` — visualization
- `datasets` — HuggingFace for CodeSearchNet

### Java & Defects4J

**Java 11** (local, no sudo):
- Path: `/Users/yash/projects/567Project/.jdk11/Contents/Home/bin/java`
- Already downloaded & extracted

**Defects4J** v3 (initialized):
- Path: `/Users/yash/projects/567Project/data/raw/defects4j/`
- Key dirs:
  - `project_repos/` — git clones of 17 projects
  - `framework/projects/{Lang,Math,Chart,...}/commit-db` — metadata
  - `framework/projects/{Lang,Math,...}/modified_classes/` — which files changed

**wget shim** (curl-based):
- Path: `/Users/yash/projects/567Project/bin/wget`
- Used by Defects4J init (no sudo/brew needed)

### Directory Structure

```
567Project/
├── data/
│   ├── raw/
│   │   ├── defects4j/                    # D4J repo (17 projects)
│   │   ├── d4j_cli_extracted.csv         # D4J extracted snippets
│   │   └── csn_java_train_0.jsonl.gz     # CodeSearchNet (optional)
│   └── processed/
│       ├── dataset.csv                   # ✅ 9,284 samples [snippet, label, source, project]
│       ├── features_tfidf.npz            # ✅ (9284, 3000) sparse TF-IDF matrix
│       ├── tfidf_labels.npy              # ✅ label array for TF-IDF rows
│       ├── tfidf_vectorizer.joblib       # ✅ fitted TfidfVectorizer
│       ├── features_metrics.npz          # ✅ (9284, 15) metrics matrix
│       ├── features_metrics.csv          # ✅ human-readable metrics
│       ├── metrics_labels.npy            # ✅ label array for metrics rows
│       ├── metrics_columns.txt           # ✅ feature names
│       ├── features_ast.npz              # ✅ (9284, 36) AST node-count matrix
│       ├── ast_labels.npy                # ✅ label array for AST rows
│       └── ast_columns.txt               # ✅ AST node-type names
├── src/
│   ├── data_loader.py                    # ✅ Load & combine D4J + CodeSearchNet
│   ├── defects4j_extractor.py            # ✅ Extract Java methods from D4J repos
│   ├── add_project_labels.py             # ✅ Adds `project` column to dataset.csv
│   ├── features/
│   │   ├── __init__.py                   # ✅
│   │   ├── tfidf.py                      # ✅ Java tokenizer + TF-IDF extraction
│   │   ├── metrics.py                    # ✅ 15 static code metrics
│   │   └── ast_features.py               # ✅ 36 AST node-type counts
│   ├── train.py                          # ✅ 5-fold CV + test eval for 16 configs (4×4)
│   ├── evaluate.py                       # ✅ confusion matrices, heatmap, learning curves
│   ├── make_presentation.py              # ✅ Generates PPTX from results
│   └── experiments/
│       ├── __init__.py                   # ✅
│       ├── significance.py               # ✅ Wilcoxon signed-rank + Bonferroni correction
│       ├── same_source.py                # ✅ D4J-only experiment (validates F1 claims)
│       └── cross_project.py              # ✅ Leave-One-Project-Out generalisation test
├── notebooks/
│   └── exploration.ipynb                 # optional EDA
├── results/
│   ├── test_results.csv                  # ✅ test metrics for all 16 configs
│   ├── cv_results.csv                    # ✅ fold-level CV scores (16 configs × 5 folds)
│   ├── metrics_summary.csv               # ✅ full metrics table
│   ├── same_source_results.csv           # ✅ D4J-only experiment results
│   ├── cross_project_results.csv         # ✅ LOPO results per held-out project
│   ├── significance_wilcoxon.csv         # ✅ Wilcoxon p-values (120 pairs, Bonferroni-corrected)
│   ├── prefinal_report.md                # ✅ 2-page pre-final report
│   ├── csci567_prefinal_presentation.pptx # ✅ 10-slide PPTX presentation
│   ├── confusion_matrices/               # ✅ 12 PNG confusion matrix plots
│   ├── plots/
│   │   ├── f1_heatmap.png                # ✅ F1 heatmap (feature × model)
│   │   ├── learning_curves.png           # ✅ learning curves (AST features)
│   │   ├── significance_heatmap.png      # ✅ Wilcoxon significance heatmap
│   │   ├── same_source_comparison.png    # ✅ Mixed vs D4J-only F1 comparison
│   │   └── cross_project_f1.png          # ✅ LOPO F1 by held-out project
│   └── models/                           # ✅ 16 saved .joblib model files
├── requirements.txt
├── CLAUDE.md                             # This file
└── venv/                                 # Virtual environment
```

---

## Important Notes & Constraints

### Java Code Parsing

- **Tokenization**: Use regex for simplicity (`\w+`, operators, punctuation)
  - Don't need perfect parsing — approximate token splitting works fine
- **AST parsing**: `javalang` is slower (~0.1s per snippet) but accurate
  - Consider caching parsed ASTs if re-using
  - Handle syntax errors: skip malformed snippets with try/except

### Class Imbalance

- Dataset is relatively balanced (45/55)
- No aggressive resampling needed
- Use `stratified=True` in cross-validation
- Optional: test `class_weight='balanced'` in models

### Timeline Pressure

- **Pre-final due**: April 20–24 (~11 days)
- **Must prioritize**: feature extraction + at least one working model comparison
- **Can defer**: advanced feature engineering, learning curves, error analysis
- **Quick wins**: TF-IDF is fast, metrics extraction is trivial, get one model result ASAP

### Dataset Notes

- Buggy samples from different projects have different characteristics
  - `Lang` bugs are often string/numeric parsing issues
  - `Math` bugs are often algorithm errors
  - `Closure` bugs are JavaScript → may not be representative of Java
- Consider project-level analysis in report (e.g., "performance varies by project")

---

## Workflow for Next Steps

### ✅ Week 1 (April 9–16): Features + Baseline Models — DONE
1. ✅ `src/features/tfidf.py` — Java tokenizer + TF-IDF (3000 features, 1–2 grams)
2. ✅ `src/features/metrics.py` — 15 static metrics via regex
3. ✅ `src/features/ast_features.py` — 36 AST node-type counts via javalang
4. ✅ `src/train.py` — 5-fold CV + test eval for 9 configurations
5. ✅ `src/evaluate.py` — confusion matrices, F1 heatmap, learning curves

### ✅ Week 2 (April 17–22): Analysis, Experiments & Reporting — DONE
1. ✅ All 16 configs trained (4 features × 4 models incl. HistGBM)
2. ✅ Combined feature set run — TF-IDF dominates, adding AST/Metrics gains <0.1%
3. ✅ Statistical significance (Wilcoxon + Bonferroni) — n=5 folds insufficient power; reported as limitation
4. ✅ Same-source experiment — D4J-only F1 is inflated by 97% class imbalance, not genuine signal
5. ✅ Cross-project LOPO — key finding: TF-IDF collapses (0.28), AST+LR is the generalizable model (0.83)
6. ✅ `results/prefinal_report.md` — updated with all experiments
7. ✅ 10-slide PPTX presentation generated
8. ✅ Ready for pre-final check-in (April 20–24)

### Remaining Optional Work (Post Check-in)
- Hyperparameter tuning for AST+LR (C, max_iter) — most impactful given LOPO result
- Feature importance: which AST node types are most discriminative across projects
- Repeated k-fold CV (e.g., 10×10) to improve statistical power for Wilcoxon tests
- McNemar's test on predictions as an alternative significance test (requires fewer folds)
- Fix TF-IDF leakage: re-run `src/features/tfidf.py` to fit vectorizer on train split only (minor fix but academically correct)
- Add non-buggy D4J samples as negatives to break the source-label confound (would require re-extracting fixed-version methods)

---

## Quick Start Commands

```bash
# Activate environment
source venv/bin/activate

# ── Phase 1 (already done) ───────────────────────────────────────────────────
python3 src/data_loader.py             # builds data/processed/dataset.csv
python3 src/add_project_labels.py      # adds 'project' column to dataset.csv

# ── Phase 2: Feature Extraction (already done, ~5 min total) ────────────────
python3 -m src.features.tfidf          # ~5s  → features_tfidf.npz  (9284×3000)
python3 -m src.features.metrics        # ~10s → features_metrics.npz (9284×15)
python3 -m src.features.ast_features   # ~4min→ features_ast.npz    (9284×36)

# ── Phase 3: Training (4 models × 4 feature sets = 16 configs, ~5 min) ──────
python3 src/train.py                   # all feature sets (tfidf, metrics, ast, combined)
python3 src/train.py tfidf metrics     # specific feature sets only

# ── Phase 4a: Standard Evaluation ────────────────────────────────────────────
python3 src/evaluate.py                             # confusion matrices + heatmap + summary
python3 src/evaluate.py --learning-curves --feature-set ast   # + learning curves

# ── Phase 4b: Advanced Experiments ───────────────────────────────────────────
python3 -m src.experiments.significance             # Wilcoxon + Bonferroni (120 pairs)
python3 -m src.experiments.same_source              # D4J-only validation experiment
python3 -m src.experiments.cross_project            # Leave-One-Project-Out (LOPO)

# ── Presentation ─────────────────────────────────────────────────────────────
python3 src/make_presentation.py       # → results/csci567_prefinal_presentation.pptx
```

---

## Design Decisions & Rationale

### Why Plain Git + No Perl CLI?

- Defects4J's `init.sh` requires wget (Perl + Xcode dependencies)
- Instead: parsed D4J metadata (commit-db) and used plain `git show` to extract methods
- **Benefit**: Faster, no OS dependencies, easier to debug
- **Trade-off**: Method extraction is heuristic-based (brace counting), not AST-aware, so some snippets may be malformed

### Why CodeSearchNet + Defects4J Together?

- **CodeSearchNet** (5,000 samples): diverse, real-world Java functions, guaranteed non-buggy
- **Defects4J** (4,286 samples): authentic bugs from real projects, but imbalanced
- **Combined**: Good coverage of both buggy and normal code
- **⚠️ Critical caveat**: Source and label are 97.5% correlated (CSN=100% non-buggy, D4J=97.3% buggy). TF-IDF models learn to distinguish data sources, not bug patterns. This inflates random-split F1 to 0.957. The LOPO experiment corrects for this — use LOPO results as the primary evaluation metric.

### Why These 3 Feature Types?

- **TF-IDF** (token-based): simple, fast, captures lexical patterns (variable names, operators)
- **Static metrics**: interpretable, well-studied in defect prediction literature
- **AST patterns**: captures structural code properties (control flow complexity, nesting)
- These represent the progression from simple to complex — answers "which features matter?"

---

## Grading Criteria (Inferred from Proposal & Course Syllabus)

Pre-final check-in will assess:

1. **Dataset quality** — diverse, labeled correctly, sufficient size
2. **Feature engineering** — multiple feature types, reasonable extraction logic
3. **Model comparison** — tested ≥ 2 models × ≥ 2 feature sets
4. **Evaluation rigor** — proper train/test split, CV, evaluation metrics
5. **Analysis & insights** — what works, why, limitations
6. **Code quality** — readable, modular, reproducible

**Negative results are OK** — as long as you analyze *why* something didn't work.

---

## References in Code

Key data files (created by Phase 1):
- `data/processed/dataset.csv` — 9,284 samples with [snippet, label, source]

Key metadata:
- `data/raw/defects4j/framework/projects/{Project}/commit-db` — bug metadata
- `data/raw/defects4j/framework/projects/{Project}/modified_classes/{bug_id}.src` — affected classes

Next Phase dependencies:
- `sklearn.feature_extraction.text.TfidfVectorizer`
- `javalang` AST parser
- `sklearn` models (LogisticRegression, SVC, RandomForestClassifier)

---

## Tips for Success

1. **Get one model working ASAP** — even if just TF-IDF + Logistic Regression
   - This unblocks downstream analysis (metrics, plots, reports)
   - Then iterate on feature quality

2. **Test feature extraction on a small subset first** — load 100 samples, extract features, verify shapes
   - Don't try to process all 9,284 until you're confident in the logic

3. **Use stratified CV** — data has class imbalance in some folds
   - `StratifiedKFold(n_splits=5)` ensures each fold has ~45% buggy

4. **Save everything to disk** — features, models, results
   - Use `.joblib` for sklearn models, `.npz` for sparse matrices, CSVs for metrics
   - Makes it easy to reload and iterate without re-training

5. **Document assumptions** — e.g., "methods extracted via brace-counting heuristic, may include malformed snippets"
   - Helps in error analysis / pre-final discussion

---

## Questions for TA Mentor (Pre-Final Check-in)

1. Is file-level labeling (all methods from a buggy file → label=1) reasonable, or should we do method-level (only changed methods)?
2. Should we filter out test code more aggressively?
3. The Closure project has many more bugs than Lang/Math — should we balance the datasets by project?
4. Any suggestions on feature engineering beyond TF-IDF, metrics, AST?

---

## Contact & Collaboration Notes

- **Git commits**: Once a model is working, commit with message like "Add TF-IDF feature extraction" or "Train baseline LR model"
- **Notebook for exploration**: Keep `notebooks/exploration.ipynb` for ad-hoc EDA, loading/plotting results
- **Code style**: No strict linting required, but keep it readable (PEP 8-ish)

---

**Status**: Phases 1–4 complete as of April 22, 2026. Pre-final check-in ready.
