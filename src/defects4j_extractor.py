"""
Defects4J extractor using plain git — no Perl CLI required.

How it works:
  1. Reads commit-db files to get (buggy_commit, fixed_commit) pairs
  2. Uses git show to extract the Java files that changed
  3. Parses methods from those files using a brace-counting heuristic
  4. Labels buggy version → 1, fixed version → 0

Output: data/raw/d4j_cli_extracted.csv  (columns: snippet, label, source)
"""

import os
import re
import csv
import subprocess
import pandas as pd
from tqdm import tqdm

D4J_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "defects4j")
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# Map project name → git repo path under project_repos/
REPO_MAP = {
    "Chart":           "jfreechart.git",
    "Cli":             "commons-cli.git",
    "Closure":         "closure-compiler.git",
    "Codec":           "commons-codec.git",
    "Collections":     "commons-collections.git",
    "Compress":        "commons-compress.git",
    "Csv":             "commons-csv.git",
    "Gson":            "gson.git",
    "JacksonCore":     "jackson-core.git",
    "JacksonDatabind": "jackson-databind.git",
    "JacksonXml":      "jackson-dataformat-xml.git",
    "Jsoup":           "jsoup.git",
    "JxPath":          "commons-jxpath.git",
    "Lang":            "commons-lang.git",
    "Math":            "commons-math.git",
    "Mockito":         "mockito.git",
    "Time":            "joda-time.git",
}


def _git(cmd: str, repo: str) -> tuple[int, str]:
    """Run a git command in the given repo directory."""
    result = subprocess.run(
        f"git {cmd}",
        shell=True,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.returncode, result.stdout


def _get_changed_java_files(repo: str, buggy_commit: str, fixed_commit: str) -> list[str]:
    """Return list of .java source files changed between buggy and fixed commits."""
    code, out = _git(
        f"diff --name-only {buggy_commit} {fixed_commit}", repo
    )
    if code != 0:
        return []
    files = [f.strip() for f in out.splitlines()
             if f.strip().endswith(".java")
             and "/test" not in f.lower()]
    return files


def _get_file_at_commit(repo: str, commit: str, filepath: str) -> str:
    """Return contents of a file at a specific commit."""
    code, out = _git(f"show {commit}:{filepath}", repo)
    if code != 0:
        return ""
    return out


def _extract_methods(java_source: str) -> list[str]:
    """
    Heuristic method extractor using brace counting.
    Finds method-like constructs and extracts their full bodies.
    Returns list of method strings.
    """
    METHOD_RE = re.compile(
        r'(?:(?:public|private|protected|static|final|synchronized|abstract|native|default)\s+)+'
        r'(?:(?:<[^>]+>\s+)?[\w\[\]<>,.? ]+\s+)'  # return type
        r'(\w+)\s*\('                               # method name + (
        r'[^)]*\)\s*'                               # params
        r'(?:throws\s+[\w\s,]+)?\s*\{',            # throws + opening brace
        re.MULTILINE
    )

    methods = []
    for match in METHOD_RE.finditer(java_source):
        start = match.start()
        brace_pos = java_source.rindex('{', match.start(), match.end())
        depth = 0
        i = brace_pos
        while i < len(java_source):
            c = java_source[i]
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    snippet = java_source[start:i + 1].strip()
                    # Filter: must have some minimum content
                    if len(snippet) >= 30 and snippet.count('\n') >= 1:
                        methods.append(snippet)
                    break
            i += 1

    return methods


def extract_project(
    project: str,
    max_bugs: int = 10,
) -> list[dict]:
    """
    Extract buggy/fixed method pairs for a given Defects4J project.
    """
    repo_name = REPO_MAP.get(project)
    if not repo_name:
        print(f"  [SKIP] {project}: no repo mapping")
        return []

    repo_path = os.path.join(D4J_ROOT, "project_repos", repo_name)
    if not os.path.isdir(repo_path):
        print(f"  [SKIP] {project}: repo not found at {repo_path}")
        return []

    commit_db = os.path.join(D4J_ROOT, "framework", "projects", project, "commit-db")
    if not os.path.exists(commit_db):
        print(f"  [SKIP] {project}: no commit-db found")
        return []

    records = []
    with open(commit_db) as f:
        rows = [line.strip().split(",") for line in f if line.strip()]

    for row in rows[:max_bugs]:
        if len(row) < 3:
            continue
        bug_id, buggy_commit, fixed_commit = row[0], row[1], row[2]

        java_files = _get_changed_java_files(repo_path, buggy_commit, fixed_commit)
        if not java_files:
            continue

        for jf in java_files:
            buggy_src = _get_file_at_commit(repo_path, buggy_commit, jf)
            fixed_src = _get_file_at_commit(repo_path, fixed_commit, jf)

            if not buggy_src or not fixed_src:
                continue

            buggy_methods = _extract_methods(buggy_src)
            fixed_methods = _extract_methods(fixed_src)

            for m in buggy_methods:
                records.append({
                    "snippet": m,
                    "label": 1,
                    "source": f"defects4j_{project}_{bug_id}_buggy",
                })
            for m in fixed_methods:
                records.append({
                    "snippet": m,
                    "label": 0,
                    "source": f"defects4j_{project}_{bug_id}_fixed",
                })

    return records


def extract_all(
    projects: list[str] = None,
    max_bugs_per_project: int = 10,
    output_csv: str = None,
) -> pd.DataFrame:
    """
    Extract from all (or specified) projects and save to CSV.
    """
    if projects is None:
        projects = list(REPO_MAP.keys())

    if output_csv is None:
        output_csv = os.path.join(RAW_DIR, "d4j_cli_extracted.csv")

    all_records = []
    for proj in tqdm(projects, desc="D4J projects"):
        records = extract_project(proj, max_bugs=max_bugs_per_project)
        all_records.extend(records)
        print(f"  {proj}: {len(records)} method snippets")

    df = pd.DataFrame(all_records)
    if df.empty:
        print("No records extracted.")
        return df

    df = df.drop_duplicates(subset=["snippet"]).reset_index(drop=True)
    df.to_csv(output_csv, index=False)

    print(f"\nSaved {len(df)} snippets to {output_csv}")
    print(f"  Buggy  (1): {df['label'].sum()}")
    print(f"  Fixed  (0): {(df['label'] == 0).sum()}")
    return df


if __name__ == "__main__":
    # Extract from 5 core projects, 15 bugs each — fast enough for a first run
    df = extract_all(
        projects=["Lang", "Math", "Chart", "Time", "Closure"],
        max_bugs_per_project=15,
    )
    print(df.head())
