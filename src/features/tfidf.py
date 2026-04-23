"""
TF-IDF feature extraction for Java code snippets.

Tokenizes Java source using a regex tokenizer that captures:
  - identifiers / keywords
  - numeric / string literals (collapsed to <NUM> / <STR>)
  - operators and punctuation

Outputs:
  data/processed/features_tfidf.npz   — sparse float32 matrix (n_samples × vocab)
  data/processed/tfidf_vectorizer.joblib — fitted TfidfVectorizer
  data/processed/tfidf_labels.npy       — int array of labels (same row order)
"""

import os
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from joblib import dump

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

# Java keywords to preserve as atomic tokens
_JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new",
    "package", "private", "protected", "public", "return", "short", "static",
    "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "try", "void", "volatile", "while", "true", "false", "null",
}


def java_tokenize(code: str) -> str:
    """Convert a Java snippet into a whitespace-separated token string."""
    # Collapse string literals
    code = re.sub(r'"(?:[^"\\]|\\.)*"', " <STR> ", code)
    # Collapse char literals
    code = re.sub(r"'(?:[^'\\]|\\.)'", " <CHAR> ", code)
    # Collapse numeric literals
    code = re.sub(r'\b\d+(?:\.\d+)?(?:[eElLfFdD])?\b', " <NUM> ", code)
    # Strip comments
    code = re.sub(r'//[^\n]*', " ", code)
    code = re.sub(r'/\*.*?\*/', " ", code, flags=re.DOTALL)
    # Split camelCase / PascalCase identifiers into sub-tokens
    # e.g. "getMaxValue" → "get Max Value"
    code = re.sub(r'(?<=[a-z])(?=[A-Z])', " ", code)
    # Tokenise: keep alphanumeric runs + operators as individual characters
    tokens = re.findall(r'[a-zA-Z_]\w*|<\w+>|\d+|[+\-*/=<>!&|^~%?:;,.()\[\]{}]', code)
    return " ".join(t.lower() for t in tokens)


def extract(
    dataset_csv: str = None,
    output_dir: str = None,
    max_features: int = 3000,
    ngram_range: tuple = (1, 2),
) -> tuple:
    """
    Load dataset, vectorize with TF-IDF, save outputs.

    Returns (X, y, vectorizer).
    """
    if dataset_csv is None:
        dataset_csv = os.path.join(PROCESSED_DIR, "dataset.csv")
    if output_dir is None:
        output_dir = PROCESSED_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset …")
    df = pd.read_csv(dataset_csv)
    print(f"  {len(df)} samples (buggy={df['label'].sum()})")

    print("Tokenizing …")
    token_docs = df["snippet"].fillna("").apply(java_tokenize).tolist()

    print(f"Fitting TF-IDF (max_features={max_features}, ngram={ngram_range}) …")
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2,
        dtype=np.float32,
    )
    X = vec.fit_transform(token_docs)
    y = df["label"].values.astype(np.int32)

    npz_path = os.path.join(output_dir, "features_tfidf.npz")
    sparse.save_npz(npz_path, X)

    lbl_path = os.path.join(output_dir, "tfidf_labels.npy")
    np.save(lbl_path, y)

    vec_path = os.path.join(output_dir, "tfidf_vectorizer.joblib")
    dump(vec, vec_path)

    print(f"Saved: {npz_path}  shape={X.shape}")
    print(f"Saved: {lbl_path}")
    print(f"Saved: {vec_path}")
    return X, y, vec


def load():
    """Load previously saved TF-IDF features."""
    X = sparse.load_npz(os.path.join(PROCESSED_DIR, "features_tfidf.npz"))
    y = np.load(os.path.join(PROCESSED_DIR, "tfidf_labels.npy"))
    return X, y


if __name__ == "__main__":
    extract()
