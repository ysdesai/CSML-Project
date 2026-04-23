"""
Adds a `project` column to data/processed/dataset.csv.

D4J snippets get their project name (Lang, Math, Time, Closure) parsed from the
raw source string in d4j_cli_extracted.csv via snippet matching.
CodeSearchNet rows get project = 'codesearchnet'.

Overwrites dataset.csv in place (safe — only adds a column).
"""

import os
import re
import pandas as pd

RAW_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def run():
    dataset_path = os.path.join(PROC_DIR, "dataset.csv")
    d4j_path     = os.path.join(RAW_DIR,  "d4j_cli_extracted.csv")

    print("Loading dataset …")
    df = pd.read_csv(dataset_path)
    if "project" in df.columns:
        print("  'project' column already present — refreshing.")

    print("Building snippet → project map from d4j_cli_extracted.csv …")
    d4j_raw = pd.read_csv(d4j_path)
    # source format: defects4j_Lang_1_buggy  or  defects4j_Closure_2_fixed  etc.
    d4j_raw["project"] = d4j_raw["source"].str.extract(r"defects4j_([A-Za-z]+)_")[0]
    snippet_to_project = dict(zip(d4j_raw["snippet"], d4j_raw["project"]))
    print(f"  D4J project distribution:\n{d4j_raw['project'].value_counts().to_string()}")

    def _lookup(row):
        if row["source"] == "codesearchnet":
            return "codesearchnet"
        return snippet_to_project.get(row["snippet"], "defects4j_unknown")

    df["project"] = df.apply(_lookup, axis=1)

    unknown = (df["project"] == "defects4j_unknown").sum()
    if unknown:
        print(f"  [WARN] {unknown} D4J snippets not matched to a project (kept as 'defects4j_unknown')")

    df.to_csv(dataset_path, index=False)
    print(f"\nSaved updated dataset: {dataset_path}")
    print(df["project"].value_counts().to_string())


if __name__ == "__main__":
    run()
