"""
Phase 1: Data Collection and Labeling
--------------------------------------
Sources:
  Non-buggy (label=0): CodeSearchNet Java via HuggingFace datasets library
  Buggy     (label=1): Defects4J via one of:
                         A) defects4j_extractor.py (CLI, recommended)
                         B) A pre-extracted CSV placed at data/raw/d4j_methods.csv
                            with columns: buggy_method, fixed_method
                            (or: code, label)

Output: data/processed/dataset.csv  →  columns [snippet, label]
"""

import os
import json
import gzip
import pandas as pd
from tqdm import tqdm

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


# ---------------------------------------------------------------------------
# Source 1: CodeSearchNet Java  (non-buggy, label=0)
#   Uses HuggingFace `datasets` library — no manual URL needed.
# ---------------------------------------------------------------------------

def load_codesearchnet_java(max_samples: int = 5000) -> pd.DataFrame:
    """
    Stream Java functions from CodeSearchNet (train split).
    All samples are labeled 0 (non-buggy).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    print(f"Streaming CodeSearchNet Java (up to {max_samples} samples)...")
    ds = load_dataset(
        "code_search_net", "java",
        split="train",
        streaming=True,
    )

    records = []
    for row in tqdm(ds, total=max_samples, desc="CSN Java"):
        code = row.get("func_code_string") or row.get("whole_func_string", "")
        if code and len(code.strip()) > 20:
            records.append({"snippet": code.strip(), "label": 0,
                            "source": "codesearchnet"})
        if len(records) >= max_samples:
            break

    df = pd.DataFrame(records)
    print(f"CodeSearchNet Java: {len(df)} non-buggy samples loaded.")
    return df


# ---------------------------------------------------------------------------
# Source 2: Defects4J  (buggy label=1, fixed label=0)
#   Option A: load from CSV extracted by defects4j_extractor.py
#   Option B: load from a manually placed d4j_methods.csv
# ---------------------------------------------------------------------------

def load_defects4j() -> pd.DataFrame:
    """
    Load Defects4J buggy/fixed method pairs.

    Checks for (in order):
      1. data/raw/d4j_cli_extracted.csv  — output of defects4j_extractor.py
      2. data/raw/d4j_methods.csv        — manually downloaded CSV
    """
    candidates = [
        os.path.join(RAW_DIR, "d4j_cli_extracted.csv"),
        os.path.join(RAW_DIR, "d4j_methods.csv"),
    ]

    csv_path = None
    for path in candidates:
        if os.path.exists(path):
            csv_path = path
            break

    if csv_path is None:
        print(
            "\n[ACTION REQUIRED] No Defects4J data found.\n"
            "To extract it, run:\n"
            "  python src/defects4j_extractor.py\n"
            "(requires defects4j CLI — see defects4j_extractor.py for setup)\n"
            "\nAlternatively, place a CSV at data/raw/d4j_methods.csv with\n"
            "columns: buggy_method, fixed_method  (or: code, label)\n"
            "\nContinuing with CodeSearchNet only for now.\n"
        )
        return pd.DataFrame(columns=["snippet", "label", "source"])

    df_raw = pd.read_csv(csv_path)
    print(f"Defects4J raw: {df_raw.shape}  columns={list(df_raw.columns)}")

    records = []

    # Schema A: separate buggy_method / fixed_method columns
    if "buggy_method" in df_raw.columns and "fixed_method" in df_raw.columns:
        for _, row in df_raw.iterrows():
            for col, lbl in [("buggy_method", 1), ("fixed_method", 0)]:
                code = str(row[col]).strip()
                if code and code != "nan" and len(code) > 10:
                    records.append({"snippet": code, "label": lbl,
                                    "source": "defects4j"})

    # Schema B: code + label columns (already processed)
    elif "code" in df_raw.columns and "label" in df_raw.columns:
        for _, row in df_raw.iterrows():
            code = str(row["code"]).strip()
            if code and code != "nan" and len(code) > 10:
                records.append({"snippet": code, "label": int(row["label"]),
                                "source": "defects4j"})

    # Schema C: snippet + label (output of defects4j_extractor.py)
    elif "snippet" in df_raw.columns and "label" in df_raw.columns:
        for _, row in df_raw.iterrows():
            code = str(row["snippet"]).strip()
            if code and code != "nan" and len(code) > 10:
                records.append({"snippet": code, "label": int(row["label"]),
                                "source": "defects4j"})

    else:
        raise ValueError(
            f"Unknown CSV schema. Columns: {list(df_raw.columns)}\n"
            "Expected one of:\n"
            "  - buggy_method, fixed_method\n"
            "  - code, label\n"
            "  - snippet, label\n"
        )

    df = pd.DataFrame(records)
    print(
        f"Defects4J loaded: {len(df)} samples  "
        f"(buggy={df['label'].sum()}, fixed={(df['label']==0).sum()})"
    )
    return df


# ---------------------------------------------------------------------------
# Combine & save
# ---------------------------------------------------------------------------

def build_dataset(
    csn_max: int = 5000,
    output_csv: str = None,
) -> pd.DataFrame:
    """
    Combine Defects4J (buggy) + CodeSearchNet Java (non-buggy).
    Saves to data/processed/dataset.csv.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("=" * 50)
    print("Step 1: Load Defects4J (buggy + fixed methods)")
    df_d4j = load_defects4j()

    print("\nStep 2: Load CodeSearchNet Java (non-buggy)")
    df_csn = load_codesearchnet_java(max_samples=csn_max)

    print("\nStep 3: Combine & clean")
    df = pd.concat([df_d4j, df_csn], ignore_index=True)

    before = len(df)
    df = df.drop_duplicates(subset=["snippet"]).reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicates.")

    # Drop very short snippets (likely noise)
    df = df[df["snippet"].str.len() >= 30].reset_index(drop=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if output_csv is None:
        output_csv = os.path.join(PROCESSED_DIR, "dataset.csv")

    df.to_csv(output_csv, index=False)

    print(f"\n{'='*50}")
    print(f"Dataset saved: {output_csv}")
    print(f"Total samples  : {len(df)}")
    print(f"  Buggy  (1)   : {df['label'].sum()}")
    print(f"  Non-buggy (0): {(df['label']==0).sum()}")
    imbalance = df['label'].mean()
    print(f"  Buggy ratio  : {imbalance:.3f}")
    if imbalance < 0.1 or imbalance > 0.9:
        print("  [WARN] High class imbalance — use class_weight='balanced' in models.")

    return df


def load_processed_dataset(csv_path: str = None) -> pd.DataFrame:
    """Load the already-built processed dataset."""
    if csv_path is None:
        csv_path = os.path.join(PROCESSED_DIR, "dataset.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"No processed dataset at {csv_path}. Run build_dataset() first."
        )
    df = pd.read_csv(csv_path)
    print(f"Loaded: {len(df)} samples  (buggy={df['label'].sum()})")
    return df


def dataset_stats(df: pd.DataFrame) -> None:
    """Print EDA stats."""
    df = df.copy()
    df["char_len"] = df["snippet"].str.len()
    df["lines"] = df["snippet"].str.count("\n") + 1

    print("\n--- Dataset Statistics ---")
    print(f"Total  : {len(df)}")
    print(f"Buggy  : {df['label'].sum()}")
    print(f"Non-buggy: {(df['label']==0).sum()}")
    print("\nChar length by class:")
    print(df.groupby("label")["char_len"].describe().round(1).to_string())
    print("\nLine count by class:")
    print(df.groupby("label")["lines"].describe().round(1).to_string())
    if "source" in df.columns:
        print("\nSamples by source:")
        print(df.groupby(["source", "label"]).size().to_string())


if __name__ == "__main__":
    df = build_dataset(csn_max=5000)
    dataset_stats(df)
