"""
Static code metrics feature extraction for Java snippets.

Features extracted per snippet (15 total):
  loc                 — total lines of code
  blank_lines         — blank line count
  comment_lines       — single-line comment lines (//)
  code_lines          — loc - blank_lines - comment_lines
  char_count          — total characters
  avg_line_len        — mean chars per non-blank line
  num_params          — estimated method parameter count
  num_variables       — local variable declarations
  num_operators       — arithmetic/comparison/logical operators
  cyclomatic          — McCabe complexity (1 + branches)
  max_nesting         — max brace nesting depth
  num_return          — return statements
  num_exceptions      — throw / catch / throws keywords
  num_loops           — for / while / do occurrences
  num_conditions      — if / else / switch occurrences

Outputs:
  data/processed/features_metrics.npz  — float32 matrix
  data/processed/metrics_labels.npy    — int32 labels
  data/processed/metrics_columns.txt   — feature name list
"""

import os
import re

import numpy as np
import pandas as pd
from scipy import sparse

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

FEATURE_NAMES = [
    "loc", "blank_lines", "comment_lines", "code_lines",
    "char_count", "avg_line_len",
    "num_params", "num_variables", "num_operators",
    "cyclomatic", "max_nesting",
    "num_return", "num_exceptions", "num_loops", "num_conditions",
]


def _extract_one(code: str) -> list:
    lines = code.split("\n")
    loc = len(lines)
    blank = sum(1 for l in lines if not l.strip())
    comment = sum(1 for l in lines if l.strip().startswith("//"))
    code_lines = loc - blank - comment
    char_count = len(code)
    non_blank = [l for l in lines if l.strip()]
    avg_line_len = np.mean([len(l) for l in non_blank]) if non_blank else 0.0

    # Strip string/char literals to avoid false matches inside them
    clean = re.sub(r'"(?:[^"\\]|\\.)*"', '""', code)
    clean = re.sub(r"'(?:[^'\\]|\\.)'", "''", clean)
    # Strip comments
    clean = re.sub(r'//[^\n]*', "", clean)
    clean = re.sub(r'/\*.*?\*/', "", clean, flags=re.DOTALL)

    # Parameters: count commas inside first parentheses after method sig
    # Heuristic: first ( … ) block at the top of the snippet
    param_match = re.search(r'\(([^)]*)\)', clean)
    num_params = 0
    if param_match:
        inner = param_match.group(1).strip()
        if inner:
            num_params = inner.count(",") + 1

    # Local variable declarations: type varName = ... ;  or  Type varName;
    num_vars = len(re.findall(
        r'\b(?:int|long|double|float|boolean|char|byte|short|String|var)'
        r'\s+[a-zA-Z_]\w*\s*[=;,)]',
        clean
    ))

    # Operators (arithmetic + comparison + logical)
    num_ops = len(re.findall(r'[+\-*/]=?|==|!=|<=|>=|&&|\|\||!(?!=)', clean))

    # Cyclomatic complexity: 1 + decision points
    decisions = len(re.findall(
        r'\b(?:if|else\s+if|for|while|case|catch|&&|\|\|)\b', clean
    ))
    cyclomatic = 1 + decisions

    # Max nesting depth via brace counting
    depth, max_depth = 0, 0
    for ch in clean:
        if ch == "{":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == "}":
            depth = max(0, depth - 1)

    num_return = len(re.findall(r'\breturn\b', clean))
    num_exc = len(re.findall(r'\b(?:throw|catch|throws)\b', clean))
    num_loops = len(re.findall(r'\b(?:for|while|do)\b', clean))
    num_cond = len(re.findall(r'\b(?:if|else|switch)\b', clean))

    return [
        loc, blank, comment, code_lines,
        char_count, avg_line_len,
        num_params, num_vars, num_ops,
        cyclomatic, max_depth,
        num_return, num_exc, num_loops, num_cond,
    ]


def extract(
    dataset_csv: str = None,
    output_dir: str = None,
) -> tuple:
    """
    Compute static metrics for every snippet and save outputs.

    Returns (X, y).
    """
    if dataset_csv is None:
        dataset_csv = os.path.join(PROCESSED_DIR, "dataset.csv")
    if output_dir is None:
        output_dir = PROCESSED_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset …")
    df = pd.read_csv(dataset_csv)
    print(f"  {len(df)} samples")

    print("Extracting static metrics …")
    rows = []
    for i, snippet in enumerate(df["snippet"].fillna("")):
        try:
            rows.append(_extract_one(snippet))
        except Exception:
            rows.append([0.0] * len(FEATURE_NAMES))
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{len(df)}")

    X = np.array(rows, dtype=np.float32)
    y = df["label"].values.astype(np.int32)

    npz_path = os.path.join(output_dir, "features_metrics.npz")
    sparse.save_npz(npz_path, sparse.csr_matrix(X))

    lbl_path = os.path.join(output_dir, "metrics_labels.npy")
    np.save(lbl_path, y)

    col_path = os.path.join(output_dir, "metrics_columns.txt")
    with open(col_path, "w") as f:
        f.write("\n".join(FEATURE_NAMES))

    # Also save a readable CSV for inspection
    metrics_df = pd.DataFrame(X, columns=FEATURE_NAMES)
    metrics_df["label"] = y
    metrics_df.to_csv(os.path.join(output_dir, "features_metrics.csv"), index=False)

    print(f"Saved: {npz_path}  shape={X.shape}")
    print(f"Saved: features_metrics.csv")
    return X, y


def load():
    """Load previously saved metrics features."""
    X = sparse.load_npz(os.path.join(PROCESSED_DIR, "features_metrics.npz")).toarray()
    y = np.load(os.path.join(PROCESSED_DIR, "metrics_labels.npy"))
    return X.astype(np.float32), y


if __name__ == "__main__":
    extract()
