# How to Run the Project

## Setup (once)

```bash
cd /Users/yash/projects/567Project
source venv/bin/activate
```

---

## Phase 2 — Feature Extraction

Run each independently. TF-IDF and metrics are fast; AST takes ~4 minutes.

```bash
python3 -m src.features.tfidf
python3 -m src.features.metrics
python3 -m src.features.ast_features
```

Check outputs:

```bash
ls data/processed/features_*.npz
```

---

## Phase 3 — Train Models

```bash
# All 3 feature sets (tfidf + metrics + ast)
python3 src/train.py

# Or specific ones only
python3 src/train.py tfidf
python3 src/train.py tfidf metrics
```

Check outputs:

```bash
cat results/test_results.csv
```

---

## Phase 4 — Evaluation & Plots

```bash
# Confusion matrices + F1 heatmap + metrics summary
python3 src/evaluate.py

# Also generate learning curves (~5 min extra)
python3 src/evaluate.py --learning-curves

# Learning curves for a specific feature set
python3 src/evaluate.py --learning-curves --feature-set ast
```

Check outputs:

```bash
ls results/confusion_matrices/
ls results/plots/
```

---

## Generate Presentation

```bash
python3 src/make_presentation.py
# → results/csci567_prefinal_presentation.pptx
```

---

## Run Everything End-to-End

```bash
source venv/bin/activate
python3 -m src.features.tfidf
python3 -m src.features.metrics
python3 -m src.features.ast_features
python3 src/train.py
python3 src/evaluate.py --learning-curves
python3 src/make_presentation.py
```

> Each step reads from and writes to files on disk, so any step can be re-run independently. Order only matters if the required input file doesn't exist yet.
