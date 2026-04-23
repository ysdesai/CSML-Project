"""
AST-based structural feature extraction for Java snippets.

Uses the `javalang` library to parse each snippet and count occurrences of
each AST node type. Snippets that fail to parse fall back to all-zero vectors.

Node types tracked (36 features):
  MethodDeclaration, ClassDeclaration, FieldDeclaration,
  LocalVariableDeclaration, VariableDeclarator,
  IfStatement, ForStatement, WhileStatement, DoStatement,
  SwitchStatement, SwitchStatementCase,
  TryStatement, CatchClause, ThrowStatement,
  ReturnStatement, BreakStatement, ContinueStatement,
  AssertStatement, SynchronizedStatement,
  MethodInvocation, ClassCreator, ArrayCreator,
  MemberReference, Assignment,
  BinaryOperation, TernaryExpression, Cast,
  Annotation,
  BasicType, ReferenceType,
  Literal, This,
  ArrayAccess, ArrayInitializer,
  StatementExpression, BlockStatement

Outputs:
  data/processed/features_ast.npz    — sparse float32 matrix
  data/processed/ast_labels.npy      — int32 labels
  data/processed/ast_columns.txt     — node-type names
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

AST_NODE_TYPES = [
    "MethodDeclaration", "ClassDeclaration", "FieldDeclaration",
    "LocalVariableDeclaration", "VariableDeclarator",
    "IfStatement", "ForStatement", "WhileStatement", "DoStatement",
    "SwitchStatement", "SwitchStatementCase",
    "TryStatement", "CatchClause", "ThrowStatement",
    "ReturnStatement", "BreakStatement", "ContinueStatement",
    "AssertStatement", "SynchronizedStatement",
    "MethodInvocation", "ClassCreator", "ArrayCreator",
    "MemberReference", "Assignment",
    "BinaryOperation", "TernaryExpression", "Cast",
    "Annotation",
    "BasicType", "ReferenceType",
    "Literal", "This",
    "ArrayAccess", "ArrayInitializer",
    "StatementExpression", "BlockStatement",
]

_NODE_INDEX = {name: i for i, name in enumerate(AST_NODE_TYPES)}
_N_FEATURES = len(AST_NODE_TYPES)


def _extract_one(code: str) -> np.ndarray:
    """
    Parse `code` with javalang and return a count vector over AST node types.
    Returns zero vector on parse failure.
    """
    import javalang  # local import so the module is importable without javalang

    vec = np.zeros(_N_FEATURES, dtype=np.float32)

    # javalang expects a full compilation unit or a class body.
    # Wrap bare methods/blocks so the parser has a valid entry point.
    wrappers = [
        code,
        f"class __W__ {{ {code} }}",
        f"class __W__ {{ void __m__() {{ {code} }} }}",
    ]

    tree = None
    for attempt in wrappers:
        try:
            tree = javalang.parse.parse(attempt)
            break
        except Exception:
            continue

    if tree is None:
        return vec

    for path, node in tree:
        node_type = type(node).__name__
        idx = _NODE_INDEX.get(node_type)
        if idx is not None:
            vec[idx] += 1

    return vec


def extract(
    dataset_csv: str = None,
    output_dir: str = None,
) -> tuple:
    """
    Extract AST features for every snippet and save outputs.

    Returns (X, y).
    """
    if dataset_csv is None:
        dataset_csv = os.path.join(PROCESSED_DIR, "dataset.csv")
    if output_dir is None:
        output_dir = PROCESSED_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset …")
    df = pd.read_csv(dataset_csv)
    n = len(df)
    print(f"  {n} samples")

    print("Extracting AST features (this may take a few minutes) …")
    rows = []
    failed = 0
    for i, snippet in enumerate(df["snippet"].fillna("")):
        vec = _extract_one(snippet)
        if vec.sum() == 0:
            failed += 1
        rows.append(vec)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{n}  (parse failures so far: {failed})")

    X = np.array(rows, dtype=np.float32)
    y = df["label"].values.astype(np.int32)

    print(f"\nParse failures (all-zero vectors): {failed}/{n} ({100*failed/n:.1f}%)")

    npz_path = os.path.join(output_dir, "features_ast.npz")
    sparse.save_npz(npz_path, sparse.csr_matrix(X))

    lbl_path = os.path.join(output_dir, "ast_labels.npy")
    np.save(lbl_path, y)

    col_path = os.path.join(output_dir, "ast_columns.txt")
    with open(col_path, "w") as f:
        f.write("\n".join(AST_NODE_TYPES))

    print(f"Saved: {npz_path}  shape={X.shape}")
    print(f"Saved: {lbl_path}")
    return X, y


def load():
    """Load previously saved AST features."""
    X = sparse.load_npz(os.path.join(PROCESSED_DIR, "features_ast.npz")).toarray()
    y = np.load(os.path.join(PROCESSED_DIR, "ast_labels.npy"))
    return X.astype(np.float32), y


if __name__ == "__main__":
    extract()
