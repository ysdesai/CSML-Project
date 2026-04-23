"""
Generate a PPTX presentation for the CSCI 567 pre-final check-in.

Slides (14 total):
  1  Title
  2  Agenda
  3  Problem Statement
  4  Dataset
  5  Feature Extraction
  6  Training Setup (4 models × 4 feature sets)
  7  Random-Split Results (16 configs)
  8  THE KEY REVEAL — Cross-Project Ranking Reversal
  9  Cross-Project LOPO Detail
  10 Same-Source Experiment
  11 Statistical Significance
  12 Key Findings
  13 Visualisations
  14 Limitations & Next Steps

Output: results/csci567_prefinal_presentation.pptx
"""

import os, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

# ── paths ──────────────────────────────────────────────────────────────────
ROOT        = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR = os.path.join(ROOT, "results")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
CM_DIR      = os.path.join(RESULTS_DIR, "confusion_matrices")
OUT_PATH    = os.path.join(RESULTS_DIR, "csci567_prefinal_presentation.pptx")

# ── palette ────────────────────────────────────────────────────────────────
USC_CARDINAL = RGBColor(0x99, 0x00, 0x00)
USC_GOLD     = RGBColor(0xFF, 0xCC, 0x00)
DARK_BG      = RGBColor(0x1A, 0x1A, 0x2E)
NAVY         = RGBColor(0x2E, 0x40, 0x57)
GREEN        = RGBColor(0x2D, 0x6A, 0x4F)
ORANGE       = RGBColor(0xCC, 0x66, 0x00)
WHITE        = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY   = RGBColor(0xF5, 0xF5, 0xF5)
MID_GRAY     = RGBColor(0x88, 0x88, 0x88)
TEXT_DARK    = RGBColor(0x22, 0x22, 0x22)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)
TOTAL   = 14  # total slide count


# ── primitive helpers ──────────────────────────────────────────────────────

def add_slide(prs):
    layout = prs.slide_layouts[6]
    sl = prs.slides.add_slide(layout)
    for ph in sl.placeholders:
        ph._element.getparent().remove(ph._element)
    return sl


def fill_bg(sl, color):
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = color


def rect(sl, l, t, w, h, fill=None, line=None, lw=0):
    sh = sl.shapes.add_shape(1, l, t, w, h)
    sh.fill.solid() if fill else sh.fill.background()
    if fill:
        sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    if line and lw:
        sh.line.color.rgb = line
        sh.line.width = lw
    return sh


def txt(sl, text, l, t, w, h, size=16, bold=False, italic=False,
        color=TEXT_DARK, align=PP_ALIGN.LEFT):
    box = sl.shapes.add_textbox(l, t, w, h)
    tf  = box.text_frame
    tf.word_wrap = True
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def slide_num(sl, n):
    txt(sl, f"{n} / {TOTAL}",
        SLIDE_W - Inches(1.2), SLIDE_H - Inches(0.38),
        Inches(1.0), Inches(0.28),
        size=10, color=MID_GRAY, align=PP_ALIGN.RIGHT)


def header(sl, title, subtitle=None):
    rect(sl, 0, 0, SLIDE_W, Inches(0.08), fill=USC_CARDINAL)
    txt(sl, title, Inches(0.6), Inches(0.15), SLIDE_W - Inches(1.2), Inches(0.68),
        size=28, bold=True)
    if subtitle:
        txt(sl, subtitle, Inches(0.6), Inches(0.82), SLIDE_W - Inches(1.2), Inches(0.38),
            size=14, italic=True, color=USC_CARDINAL)
    rect(sl, Inches(0.6), Inches(1.1), SLIDE_W - Inches(1.2), Inches(0.025),
         fill=USC_CARDINAL)


def fig_to_stream(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf


# ── chart helpers ──────────────────────────────────────────────────────────

def chart_random_split(df):
    features = ["tfidf", "metrics", "ast", "combined"]
    models   = ["LogisticRegression", "LinearSVM", "RandomForest", "HistGBM"]
    flabels  = {"tfidf": "TF-IDF", "metrics": "Metrics", "ast": "AST", "combined": "Combined"}
    mlabels  = {"LogisticRegression": "Log.Reg", "LinearSVM": "SVM",
                "RandomForest": "RF", "HistGBM": "GBM"}
    colors   = ["#990000", "#cc6600", "#2E4057", "#FFCC00"]

    x = np.arange(len(models))
    w = 0.18
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, fs in enumerate(features):
        vals = [float(df[(df.feature_set==fs)&(df.model==m)]["f1"].values[0])
                if len(df[(df.feature_set==fs)&(df.model==m)]) else 0 for m in models]
        bars = ax.bar(x + (i-1.5)*w, vals, w, label=flabels[fs],
                      color=colors[i], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([mlabels[m] for m in models], fontsize=11)
    ax.set_ylabel("F1 Score"); ax.set_ylim(0.6, 1.05)
    ax.set_title("Random-Split Test-Set F1 (16 configurations)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9); ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.axhline(0.9, color="gray", lw=0.8, ls="--", alpha=0.5)
    fig.tight_layout()
    return fig


def chart_lopo(lopo_df):
    features = [f for f in ["tfidf", "metrics", "ast"] if f in lopo_df.feature_set.values]
    models   = [m for m in ["LogisticRegression", "RandomForest", "HistGBM"]
                if m in lopo_df.model.values]
    mlabels  = {"LogisticRegression": "Log.Reg", "RandomForest": "RF", "HistGBM": "GBM"}
    flabels  = {"tfidf": "TF-IDF", "metrics": "Metrics", "ast": "AST"}
    colors   = ["#990000", "#2E4057", "#FFCC00"]

    summary = lopo_df.groupby(["feature_set", "model"])["f1"].agg(["mean","std"]).reset_index()

    x = np.arange(len(features))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    for mi, model in enumerate(models):
        sub = summary[summary.model == model]
        vals = [float(sub[sub.feature_set==fs]["mean"].values[0])
                if len(sub[sub.feature_set==fs]) else 0 for fs in features]
        errs = [float(sub[sub.feature_set==fs]["std"].values[0])
                if len(sub[sub.feature_set==fs]) else 0 for fs in features]
        bars = ax.bar(x + (mi-1)*w, vals, w, label=mlabels[model],
                      color=colors[mi], alpha=0.88, yerr=errs,
                      error_kw=dict(ecolor="gray", capsize=3))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([flabels[f] for f in features], fontsize=12)
    ax.set_ylabel("Mean LOPO F1 (±std)"); ax.set_ylim(0, 1.05)
    ax.set_title("Cross-Project LOPO Mean F1 (error bars = std across projects)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def chart_ranking_reversal(rand_df, lopo_df):
    """Side-by-side ranking comparison: random split vs LOPO."""
    configs = [
        ("TF-IDF\n+ Log.Reg",  "tfidf",   "LogisticRegression"),
        ("AST\n+ Log.Reg",     "ast",     "LogisticRegression"),
        ("AST\n+ GBM",         "ast",     "HistGBM"),
        ("Metrics\n+ Log.Reg", "metrics", "LogisticRegression"),
        ("TF-IDF\n+ RF",       "tfidf",   "RandomForest"),
    ]
    labels = [c[0] for c in configs]

    rand_vals, lopo_vals = [], []
    lopo_summary = lopo_df.groupby(["feature_set","model"])["f1"].mean()
    for _, fs, m in configs:
        r = rand_df[(rand_df.feature_set==fs)&(rand_df.model==m)]
        rand_vals.append(float(r["f1"].values[0]) if len(r) else 0)
        key = (fs, m)
        lopo_vals.append(float(lopo_summary[key]) if key in lopo_summary.index else 0)

    x = np.arange(len(configs)); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.2))
    b1 = ax.bar(x - w/2, rand_vals, w, label="Random Split", color="#990000", alpha=0.85)
    b2 = ax.bar(x + w/2, lopo_vals, w, label="Cross-Project LOPO", color="#2E4057", alpha=0.85)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # draw arrows showing rank change for TF-IDF
    ax.annotate("", xy=(0+w/2+0.05, lopo_vals[0]+0.04),
                xytext=(0-w/2-0.05, rand_vals[0]-0.01),
                arrowprops=dict(arrowstyle="->", color="#cc0000", lw=2))
    ax.text(0.3, 0.72, "TF-IDF\ncollapses!", color="#cc0000",
            fontsize=10, fontweight="bold", transform=ax.transAxes)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1 Score")
    ax.set_title("Random Split vs Cross-Project LOPO — Rankings Reverse",
                 fontsize=12, fontweight="bold")
    ax.axhline(0.9, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.legend(fontsize=10); ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def chart_lopo_by_project(lopo_df):
    projects = ["Closure", "Lang", "Math", "Time"]
    features = ["tfidf", "ast", "metrics"]
    flabels  = {"tfidf": "TF-IDF", "ast": "AST", "metrics": "Metrics"}
    colors   = ["#990000", "#2E4057", "#cc6600"]

    # Best model per feature set (Log.Reg across the board for simplicity)
    model = "LogisticRegression"

    x = np.arange(len(projects)); w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, fs in enumerate(features):
        vals = []
        for proj in projects:
            row = lopo_df[(lopo_df.feature_set==fs) &
                          (lopo_df.model==model) &
                          (lopo_df.held_out_project==proj)]
            vals.append(float(row["f1"].values[0]) if len(row) else 0)
        bars = ax.bar(x+(i-1)*w, vals, w, label=flabels[fs],
                      color=colors[i], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(projects, fontsize=11)
    ax.set_ylabel("F1 Score"); ax.set_ylim(0, 1.05)
    ax.set_title("LOPO F1 by Held-Out Project (Logistic Regression)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def chart_same_source(same_df, rand_df):
    features = ["tfidf", "metrics", "ast"]
    flabels  = {"tfidf": "TF-IDF", "metrics": "Metrics", "ast": "AST"}
    models   = ["LogisticRegression", "RandomForest", "HistGBM"]
    mlabels  = {"LogisticRegression": "Log.Reg", "RandomForest": "RF", "HistGBM": "GBM"}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    colors = ["#990000", "#2E4057", "#FFCC00"]

    for ax, fs in zip(axes, features):
        x = np.arange(len(models)); w = 0.32
        rand_vals = [float(rand_df[(rand_df.feature_set==fs)&(rand_df.model==m)]["f1"].values[0])
                     if len(rand_df[(rand_df.feature_set==fs)&(rand_df.model==m)]) else 0
                     for m in models]
        same_vals = [float(same_df[(same_df.feature_set==fs)&(same_df.model==m)]["f1"].values[0])
                     if len(same_df[(same_df.feature_set==fs)&(same_df.model==m)]) else 0
                     for m in models]

        b1 = ax.bar(x-w/2, rand_vals, w, label="Mixed (D4J+CSN)", color="#990000", alpha=0.85)
        b2 = ax.bar(x+w/2, same_vals, w, label="D4J Only (97% buggy)", color="#2E4057", alpha=0.85)
        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x()+bar.get_width()/2, h+0.005,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([mlabels[m] for m in models], fontsize=9)
        ax.set_title(flabels[fs], fontsize=11, fontweight="bold")
        ax.set_ylim(0.6, 1.1); ax.yaxis.grid(True, alpha=0.3); ax.set_axisbelow(True)
        # trivial baseline: all-buggy F1 on D4J only
        ax.axhline(0.986, color="orange", lw=1.2, ls="--", alpha=0.8)

    axes[0].set_ylabel("F1 Score")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.text(0.5, 0.01, "Orange dashed = all-buggy trivial baseline on D4J-only (F1=0.986)",
             ha="center", fontsize=9, color="darkorange")
    fig.suptitle("Mixed-Source vs D4J-Only F1", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig


# ── slide builders ─────────────────────────────────────────────────────────

def slide_title(prs):
    sl = add_slide(prs)
    fill_bg(sl, DARK_BG)
    rect(sl, 0, 0, SLIDE_W, Inches(0.12), fill=USC_CARDINAL)
    rect(sl, 0, SLIDE_H-Inches(0.12), SLIDE_W, Inches(0.12), fill=USC_GOLD)

    txt(sl, "Code Quality Prediction",
        Inches(1), Inches(1.4), Inches(11.3), Inches(1.1),
        size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, "Predicting Buggy vs. Non-Buggy Java Methods with Machine Learning",
        Inches(1), Inches(2.6), Inches(11.3), Inches(0.6),
        size=20, italic=True, color=USC_GOLD, align=PP_ALIGN.CENTER)
    rect(sl, Inches(3.5), Inches(3.3), Inches(6.3), Inches(0.04), fill=USC_CARDINAL)
    txt(sl, "Saurav Sharma  ·  Yash Desai  ·  Shubham Wani",
        Inches(1), Inches(3.45), Inches(11.3), Inches(0.5),
        size=17, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, "CSCI 567 — Spring 2026, USC   |   Pre-Final Check-in   |   April 22, 2026",
        Inches(1), Inches(4.05), Inches(11.3), Inches(0.45),
        size=14, color=MID_GRAY, align=PP_ALIGN.CENTER)

    for label, left in [("Data\nCollection", Inches(1.4)), ("Feature\nExtraction", Inches(3.5)),
                         ("Model\nTraining", Inches(5.6)), ("Cross-Project\nEvaluation", Inches(7.7)),
                         ("Statistical\nAnalysis", Inches(9.8))]:
        rect(sl, left, Inches(5.15), Inches(1.65), Inches(0.92),
             fill=NAVY, line=USC_GOLD, lw=12000)
        txt(sl, label, left, Inches(5.17), Inches(1.65), Inches(0.9),
            size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    slide_num(sl, 1)


def slide_agenda(prs):
    sl = add_slide(prs)
    fill_bg(sl, LIGHT_GRAY)
    header(sl, "Agenda")
    items = [
        ("1",  "Problem Statement & Research Questions"),
        ("2",  "Dataset — 9,284 Java methods (Defects4J + CodeSearchNet)"),
        ("3",  "Feature Extraction — TF-IDF, Static Metrics, AST"),
        ("4",  "Training Setup — 4 models × 4 feature sets = 16 configurations"),
        ("5",  "Random-Split Results"),
        ("6",  "The Key Reveal — Cross-Project Ranking Reversal"),
        ("7",  "Cross-Project LOPO Analysis"),
        ("8",  "Same-Source Experiment (Validates F1 Claims)"),
        ("9",  "Statistical Significance (Wilcoxon + Bonferroni)"),
        ("10", "Key Findings & Limitations"),
    ]
    for i, (num, text) in enumerate(items):
        top = Inches(1.3) + i * Inches(0.6)
        rect(sl, Inches(0.6), top, Inches(0.42), Inches(0.42), fill=USC_CARDINAL)
        txt(sl, num, Inches(0.6), top, Inches(0.42), Inches(0.42),
            size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, text, Inches(1.18), top+Inches(0.04), Inches(11.5), Inches(0.38),
            size=15, color=TEXT_DARK)
    slide_num(sl, 2)


def slide_problem(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Problem Statement", "Can ML detect bugs from static code features alone?")
    cols = [
        ("The Challenge", ["Manual code review is slow and error-prone.",
                           "Linters only catch syntax — not logic bugs.",
                           "Bugs often hide in naming & structural patterns."]),
        ("Our Approach",  ["Binary classification: buggy (1) vs non-buggy (0).",
                           "Static analysis only — no execution required.",
                           "9,284 real Java methods from 2 sources."]),
        ("Research Questions", ["Which features generalise best across projects?",
                                "Random-split vs cross-project: same ranking?",
                                "When does a model learn the task vs the dataset?"]),
    ]
    for ci, (title, pts) in enumerate(cols):
        l = Inches(0.45) + ci*Inches(4.25)
        rect(sl, l, Inches(1.25), Inches(4.0), Inches(5.7),
             fill=LIGHT_GRAY, line=USC_CARDINAL, lw=10000)
        txt(sl, title, l+Inches(0.15), Inches(1.35), Inches(3.7), Inches(0.45),
            size=15, bold=True, color=USC_CARDINAL)
        rect(sl, l+Inches(0.15), Inches(1.78), Inches(3.7), Inches(0.025), fill=USC_CARDINAL)
        for pi, pt in enumerate(pts):
            txt(sl, f"• {pt}", l+Inches(0.2), Inches(1.93)+pi*Inches(0.75),
                Inches(3.6), Inches(0.68), size=13.5, color=TEXT_DARK)
    slide_num(sl, 3)


def slide_dataset(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Dataset", "9,284 labeled Java methods — 2 independent sources")

    for i, (val, lbl, col) in enumerate([
        ("9,284", "Total Samples",   USC_CARDINAL),
        ("4,169", "Buggy (D4J)",     ORANGE),
        ("5,115", "Non-Buggy",       NAVY),
        ("4",     "D4J Projects",    GREEN),
    ]):
        l = Inches(0.4) + i*Inches(3.2)
        rect(sl, l, Inches(1.25), Inches(2.9), Inches(1.12), fill=col)
        txt(sl, val, l, Inches(1.3), Inches(2.9), Inches(0.65),
            size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, lbl, l, Inches(1.92), Inches(2.9), Inches(0.35),
            size=12, color=USC_GOLD, align=PP_ALIGN.CENTER)

    # pie
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    axes[0].pie([4169, 5115], labels=["Buggy\n44.9%", "Non-buggy\n55.1%"],
                colors=["#990000", "#FFCC00"], startangle=90,
                wedgeprops=dict(edgecolor="white", lw=1.5))
    axes[0].set_title("Class Balance", fontsize=11, fontweight="bold")
    axes[1].pie([2675, 720, 475, 416, 4998],
                labels=["Closure\n2675", "Time\n720", "Math\n475",
                        "Lang\n416", "CSN\n4998"],
                colors=["#990000", "#cc6600", "#2E4057", "#33AA66", "#FFCC00"],
                startangle=140, wedgeprops=dict(edgecolor="white", lw=1.5))
    axes[1].set_title("By Project / Source", fontsize=11, fontweight="bold")
    fig.tight_layout()
    sl.shapes.add_picture(fig_to_stream(fig), Inches(0.4), Inches(2.5),
                          Inches(5.8), Inches(2.5))
    plt.close(fig)

    rows = [("Defects4J – Closure, Lang, Math, Time", "4,169+117", "buggy=1, fixed=0"),
            ("CodeSearchNet Java (HuggingFace)",       "4,998",     "0 (non-buggy)")]
    col_ws = [Inches(5.2), Inches(1.2), Inches(1.6)]
    col_xs = [Inches(6.4), Inches(11.6), Inches(12.8)]
    hy = Inches(2.6)
    for ci, (hdr, cw, cx) in enumerate(zip(["Source","Count","Label"], col_ws, col_xs)):
        rect(sl, cx, hy, cw, Inches(0.36), fill=USC_CARDINAL)
        txt(sl, hdr, cx+Inches(0.05), hy+Inches(0.03), cw-Inches(0.1), Inches(0.3),
            size=12, bold=True, color=WHITE)
    for ri, row in enumerate(rows):
        ry = hy + Inches(0.36) + ri*Inches(0.44)
        bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
        for val, cw, cx in zip(row, col_ws, col_xs):
            rect(sl, cx, ry, cw, Inches(0.42), fill=bg)
            txt(sl, val, cx+Inches(0.05), ry+Inches(0.05), cw-Inches(0.1), Inches(0.34),
                size=11, color=TEXT_DARK)

    txt(sl, "Note: Closure is heavily over-represented (2,675 samples = 62% of D4J data)",
        Inches(0.4), Inches(6.95), Inches(12.5), Inches(0.35),
        size=11, italic=True, color=MID_GRAY)
    slide_num(sl, 4)


def slide_features(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Feature Extraction", "3 independent feature sets + 1 combined")
    rows = [
        ("TF-IDF\nTokens",    "src/features/tfidf.py",       USC_CARDINAL,
         ["Regex tokeniser: collapses literals, strips comments, splits camelCase",
          "TfidfVectorizer: max_features=3000, unigrams+bigrams, sublinear_tf=True",
          "Output shape: (9284 × 3000)"]),
        ("Static\nMetrics",   "src/features/metrics.py",     ORANGE,
         ["15 scalars via regex: LOC, cyclomatic complexity, max nesting, param count …",
          "No Java runtime needed — pure Python",
          "Output shape: (9284 × 15)"]),
        ("AST\nFeatures",     "src/features/ast_features.py", NAVY,
         ["javalang parser; snippets wrapped in synthetic class body for valid parse",
          "Counts 36 node types: IfStatement, ForStatement, CatchClause, BinaryOp …",
          "Parse failures: 0.4%  —  Output shape: (9284 × 36)"]),
        ("Combined",          "TF-IDF + Metrics + AST (hstacked)",  GREEN,
         ["All three sets concatenated → shape (9284 × 3051)",
          "Tests whether structural features add signal beyond lexical ones",
          "Result: minimal gain over TF-IDF alone (0.958 vs 0.957)"]),
    ]
    for i, (name, path, col, pts) in enumerate(rows):
        top = Inches(1.28) + i*Inches(1.46)
        rect(sl, Inches(0.4), top, Inches(1.5), Inches(1.3), fill=col)
        txt(sl, name, Inches(0.4), top+Inches(0.3), Inches(1.5), Inches(0.7),
            size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        rect(sl, Inches(2.05), top, Inches(10.9), Inches(1.3),
             fill=LIGHT_GRAY, line=col, lw=8000)
        txt(sl, path, Inches(2.2), top+Inches(0.04), Inches(10.6), Inches(0.28),
            size=10, italic=True, color=col)
        for pi, pt in enumerate(pts):
            txt(sl, f"• {pt}", Inches(2.2), top+Inches(0.33)+pi*Inches(0.31),
                Inches(10.6), Inches(0.3), size=12.5, color=TEXT_DARK)
    slide_num(sl, 5)


def slide_training(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Training Setup", "4 models × 4 feature sets = 16 configurations")

    setup = [
        ("Data Split",       "80% train / 20% test  (stratified, random_state=42)"),
        ("Cross-Validation", "5-fold StratifiedKFold on train split"),
        ("Scaling",          "MaxAbsScaler — preserves sparse structure"),
        ("Class Weights",    "class_weight='balanced' on all models"),
        ("Evaluation",       "Accuracy, Precision, Recall, F1  (buggy = positive class)"),
        ("Dense Conversion", "HistGBM receives .toarray() — does not accept sparse input"),
    ]
    for i, (lbl, val) in enumerate(setup):
        top = Inches(1.28) + i*Inches(0.72)
        rect(sl, Inches(0.5), top, Inches(2.1), Inches(0.52), fill=USC_CARDINAL)
        txt(sl, lbl, Inches(0.55), top+Inches(0.06), Inches(2.0), Inches(0.4),
            size=12, bold=True, color=WHITE)
        rect(sl, Inches(2.65), top, Inches(5.7), Inches(0.52), fill=LIGHT_GRAY)
        txt(sl, val, Inches(2.75), top+Inches(0.07), Inches(5.5), Inches(0.4),
            size=12, color=TEXT_DARK)

    models = [
        ("Log.\nRegression", "lbfgs, C=1.0\nmax_iter=1000"),
        ("Linear\nSVM",      "LinearSVC, C=1.0\nmax_iter=2000"),
        ("Random\nForest",   "200 trees\nbalanced weights"),
        ("Hist\nGBM",        "300 iters, lr=0.05\nmax_depth=6"),
    ]
    for i, (name, params) in enumerate(models):
        l = Inches(8.65) + i*Inches(1.15)
        rect(sl, l, Inches(1.28), Inches(1.08), Inches(3.8), fill=NAVY, line=USC_GOLD, lw=10000)
        txt(sl, name, l, Inches(1.32), Inches(1.08), Inches(0.75),
            size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, params, l+Inches(0.04), Inches(2.1), Inches(1.0), Inches(0.9),
            size=10, color=USC_GOLD, align=PP_ALIGN.CENTER)
    slide_num(sl, 6)


def slide_random_results(prs, df):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Random-Split Results", "All 16 configurations — 80/20 stratified test set")

    # colour-coded table
    features = ["tfidf", "metrics", "ast", "combined"]
    models   = ["LogisticRegression", "LinearSVM", "RandomForest", "HistGBM"]
    flabels  = {"tfidf": "TF-IDF", "metrics": "Metrics", "ast": "AST", "combined": "Combined"}
    mlabels  = {"LogisticRegression": "Log.Reg", "LinearSVM": "SVM",
                "RandomForest": "RF", "HistGBM": "GBM"}

    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.axis("off")
    vals = [[df[(df.feature_set==fs)&(df.model==m)]["f1"].values[0]
             if len(df[(df.feature_set==fs)&(df.model==m)]) else 0
             for m in models] for fs in features]
    cmap = plt.get_cmap("RdYlGn")
    cell_col = [[cmap((v-0.68)/(0.97-0.68)) for v in row] for row in vals]
    tbl = ax.table(
        cellText=[[f"{v:.4f}" for v in row] for row in vals],
        rowLabels=[flabels[f] for f in features],
        colLabels=[mlabels[m] for m in models],
        cellColours=cell_col, cellLoc="center", loc="center", bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(13)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0 or c == -1:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#990000")
    fig.tight_layout(pad=0.1)
    sl.shapes.add_picture(fig_to_stream(fig), Inches(0.5), Inches(1.2),
                          Inches(8.0), Inches(2.8))
    plt.close(fig)

    # callout boxes right side
    best = df.loc[df["f1"].idxmax()]
    callouts = [
        (f"Best F1: {best['f1']:.4f}", f"{best['feature_set'].upper()} + {best['model']}", USC_CARDINAL),
        ("Combined ≈ TF-IDF", "0.9580 vs 0.9573 — structural\nfeatures add < 0.1%", NAVY),
        ("HistGBM", "RF-competitive on AST/Metrics\nbut weaker on high-dim TF-IDF", ORANGE),
    ]
    for i, (val, lbl, col) in enumerate(callouts):
        rect(sl, Inches(8.8), Inches(1.2)+i*Inches(1.45), Inches(4.2), Inches(1.25), fill=col)
        txt(sl, val, Inches(8.9), Inches(1.26)+i*Inches(1.45), Inches(4.0), Inches(0.5),
            size=16, bold=True, color=WHITE)
        txt(sl, lbl, Inches(8.9), Inches(1.76)+i*Inches(1.45), Inches(4.0), Inches(0.55),
            size=11.5, color=USC_GOLD)

    fig2 = chart_random_split(df)
    sl.shapes.add_picture(fig_to_stream(fig2), Inches(0.4), Inches(4.15),
                          Inches(12.5), Inches(3.0))
    plt.close(fig2)
    slide_num(sl, 7)


def slide_key_reveal(prs, rand_df, lopo_df):
    sl = add_slide(prs)
    fill_bg(sl, DARK_BG)
    rect(sl, 0, 0, SLIDE_W, Inches(0.1), fill=USC_CARDINAL)
    rect(sl, 0, SLIDE_H-Inches(0.1), SLIDE_W, Inches(0.1), fill=USC_GOLD)

    txt(sl, "The Key Reveal", Inches(0.6), Inches(0.15),
        SLIDE_W-Inches(1.2), Inches(0.7),
        size=32, bold=True, color=WHITE)
    txt(sl, "Random-split F1 = 0.957 tells the wrong story",
        Inches(0.6), Inches(0.85), SLIDE_W-Inches(1.2), Inches(0.45),
        size=18, italic=True, color=USC_GOLD)
    rect(sl, Inches(0.6), Inches(1.28), SLIDE_W-Inches(1.2), Inches(0.03), fill=USC_GOLD)

    # large comparison boxes
    for col, label, f1, sub, bg in [
        (Inches(0.5),  "Random Split\n(misleading)", "0.957",
         "TF-IDF + Log.Reg\nbest performer", USC_CARDINAL),
        (Inches(6.9),  "Cross-Project LOPO\n(ground truth)", "0.830",
         "AST + Log.Reg\nbest generaliser", GREEN),
    ]:
        rect(sl, col, Inches(1.4), Inches(5.9), Inches(2.6), fill=bg)
        txt(sl, label, col, Inches(1.45), Inches(5.9), Inches(0.8),
            size=17, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, f1, col, Inches(2.2), Inches(5.9), Inches(2.0),
            size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, sub, col, Inches(3.65), Inches(5.9), Inches(0.7),
            size=13, color=USC_GOLD, align=PP_ALIGN.CENTER)

    txt(sl, "→", Inches(6.25), Inches(2.45), Inches(0.6), Inches(0.7),
        size=40, bold=True, color=USC_GOLD, align=PP_ALIGN.CENTER)

    # collapse stat
    rect(sl, Inches(0.5), Inches(4.2), Inches(12.3), Inches(1.0), fill=NAVY)
    txt(sl, "TF-IDF cross-project LOPO F1: 0.276",
        Inches(0.6), Inches(4.27), Inches(12.1), Inches(0.46),
        size=22, bold=True, color=WHITE)
    txt(sl, "Dropped from 0.957 → 0.276 when trained on 3 projects and tested on an unseen 4th — "
            "it was memorising project-specific token distributions, not learning generalizable bug patterns.",
        Inches(0.6), Inches(4.72), Inches(12.1), Inches(0.42),
        size=12.5, color=USC_GOLD)

    fig = chart_ranking_reversal(rand_df, lopo_df)
    sl.shapes.add_picture(fig_to_stream(fig), Inches(0.4), Inches(5.3),
                          Inches(12.5), Inches(2.0))
    plt.close(fig)
    slide_num(sl, 8)


def slide_lopo_detail(prs, lopo_df, rand_df):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Cross-Project LOPO Analysis",
           "Train on 3 D4J projects + CodeSearchNet  —  test on held-out project")

    fig1 = chart_lopo(lopo_df)
    sl.shapes.add_picture(fig_to_stream(fig1), Inches(0.4), Inches(1.2),
                          Inches(6.8), Inches(3.2))
    plt.close(fig1)

    fig2 = chart_lopo_by_project(lopo_df)
    sl.shapes.add_picture(fig_to_stream(fig2), Inches(7.3), Inches(1.2),
                          Inches(5.8), Inches(3.2))
    plt.close(fig2)

    insights = [
        ("AST + Log.Reg", "Best generaliser: mean LOPO F1 = 0.830 ± 0.036"),
        ("TF-IDF collapses", "Mean LOPO F1 = 0.276  —  high precision, near-zero recall"),
        ("Closure hardest", "TF-IDF F1 = 0.06 when Closure is held out (JS-interop code)"),
        ("Precision stays high", "All models maintain precision > 0.95 — very few false positives"),
    ]
    for i, (title, body) in enumerate(insights):
        top = Inches(4.55) + i * Inches(0.65)
        rect(sl, Inches(0.4), top, Inches(2.0), Inches(0.5), fill=USC_CARDINAL)
        txt(sl, title, Inches(0.45), top+Inches(0.06), Inches(1.9), Inches(0.38),
            size=11.5, bold=True, color=WHITE)
        rect(sl, Inches(2.5), top, Inches(10.5), Inches(0.5), fill=LIGHT_GRAY)
        txt(sl, body, Inches(2.6), top+Inches(0.07), Inches(10.3), Inches(0.38),
            size=12.5, color=TEXT_DARK)
    slide_num(sl, 9)


def slide_same_source(prs, same_df, rand_df):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Same-Source Experiment",
           "Is the 0.957 F1 inflated by mixing two differently distributed sources?")

    # Experimental design box
    rect(sl, Inches(0.4), Inches(1.25), Inches(4.2), Inches(2.4), fill=LIGHT_GRAY,
         line=USC_CARDINAL, lw=10000)
    txt(sl, "Experiment Design", Inches(0.55), Inches(1.32), Inches(3.9), Inches(0.4),
        size=14, bold=True, color=USC_CARDINAL)
    rect(sl, Inches(0.55), Inches(1.7), Inches(3.9), Inches(0.025), fill=USC_CARDINAL)
    for i, line in enumerate([
        "Filter dataset to D4J only (no CodeSearchNet)",
        "4,169 buggy + 117 non-buggy = 4,286 samples",
        "Buggy ratio: 97.3%  ←  severe imbalance",
        "Trivial baseline (all-buggy): F1 = 0.986",
        "Hypothesis: if mixed-source F1 >> D4J-only,",
        "  → inflation by source-shift",
    ]):
        txt(sl, f"• {line}", Inches(0.6), Inches(1.82)+i*Inches(0.3),
            Inches(3.9), Inches(0.28), size=12, color=TEXT_DARK)

    fig = chart_same_source(same_df, rand_df)
    sl.shapes.add_picture(fig_to_stream(fig), Inches(4.8), Inches(1.2),
                          Inches(8.3), Inches(3.5))
    plt.close(fig)

    # finding boxes
    findings = [
        (USC_CARDINAL, "Finding 1",
         "D4J-only F1 is HIGHER (RF+Metrics=0.985) — but this is near the trivial all-buggy baseline (0.986)"),
        (NAVY, "Finding 2",
         "Mixed-source high F1 is NOT from source-shift alone — it's a genuinely difficult task on balanced data"),
        (ORANGE, "Finding 3",
         "Same-source with severe imbalance: class_weight='balanced' alone is insufficient — results are misleading"),
    ]
    for i, (col, title, body) in enumerate(findings):
        top = Inches(4.95) + i*Inches(0.72)
        rect(sl, Inches(0.4), top, Inches(1.8), Inches(0.56), fill=col)
        txt(sl, title, Inches(0.45), top+Inches(0.08), Inches(1.7), Inches(0.38),
            size=12, bold=True, color=WHITE)
        rect(sl, Inches(2.3), top, Inches(10.7), Inches(0.56), fill=LIGHT_GRAY)
        txt(sl, body, Inches(2.4), top+Inches(0.08), Inches(10.5), Inches(0.38),
            size=12.5, color=TEXT_DARK)
    slide_num(sl, 10)


def slide_significance(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Statistical Significance Testing",
           "Wilcoxon signed-rank test + Bonferroni correction (120 pairwise comparisons)")

    sig_path = os.path.join(PLOTS_DIR, "significance_heatmap.png")
    if os.path.exists(sig_path):
        sl.shapes.add_picture(sig_path, Inches(0.4), Inches(1.2),
                               Inches(7.5), Inches(4.0))

    findings = [
        (USC_CARDINAL, "Test Used",
         "Wilcoxon signed-rank — non-parametric, paired, does not assume normality"),
        (NAVY,         "Correction",
         "Bonferroni: family-wise α = 0.05 / 120 = 0.00042 per comparison"),
        (ORANGE,       "Result",
         "0 / 120 pairs significantly different after correction"),
        (GREEN,        "Why",
         "n=5 folds gives Wilcoxon minimal power — all 5 differences must be same-sign to reject H0"),
        (RGBColor(0x55,0x00,0x55), "Implication",
         "Numerical differences are real but cannot be formally certified with 5-fold CV alone"),
        (MID_GRAY,     "Fix",
         "10×10 repeated CV or McNemar's test on predictions would give adequate power"),
    ]
    for i, (col, title, body) in enumerate(findings):
        top = Inches(1.25) + i*Inches(0.97)
        rect(sl, Inches(8.1), top, Inches(1.7), Inches(0.72), fill=col)
        txt(sl, title, Inches(8.15), top+Inches(0.1), Inches(1.6), Inches(0.5),
            size=12, bold=True, color=WHITE)
        rect(sl, Inches(9.9), top, Inches(3.2), Inches(0.72), fill=LIGHT_GRAY)
        txt(sl, body, Inches(10.0), top+Inches(0.06), Inches(3.1), Inches(0.6),
            size=11, color=TEXT_DARK)
    slide_num(sl, 11)


def slide_findings(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Key Findings")

    findings = [
        (USC_CARDINAL, "TF-IDF ≠ Generalizable",
         "0.957 random-split F1 drops to 0.276 under LOPO — learned project-specific token distributions, "
         "not universal bug patterns. High precision (1.0) but near-zero recall on unseen projects.",
         "TF-IDF LOPO F1: 0.276"),
        (GREEN, "AST = Best Generaliser",
         "AST + Logistic Regression achieves mean LOPO F1 = 0.830 ± 0.036. Structural patterns "
         "(IfStatement, CatchClause counts) are project-agnostic — same Java syntax everywhere.",
         "AST LOPO F1: 0.830"),
        (NAVY, "Combined Features ≈ TF-IDF Only",
         "Adding Metrics + AST to TF-IDF moves F1 from 0.9573 → 0.9580 (+0.07%). "
         "Structural features are swamped by the 3000-dim lexical space in random-split eval.",
         "Combined random-split: 0.9580"),
        (ORANGE, "Significance Tests Inconclusive",
         "Wilcoxon + Bonferroni: 0/120 pairs significant after correction. Root cause: "
         "n=5 folds is insufficient statistical power for this test. Numerical ordering is clear "
         "but cannot be formally certified — a known limitation of 5-fold CV.",
         "Needs 10×10 repeated CV"),
    ]
    for i, (col, title, body, tag) in enumerate(findings):
        row, c = divmod(i, 2)
        l = Inches(0.4) + c*Inches(6.45)
        t = Inches(1.25) + row*Inches(2.7)
        rect(sl, l, t, Inches(6.1), Inches(2.55), fill=LIGHT_GRAY, line=col, lw=10000)
        txt(sl, title, l+Inches(0.15), t+Inches(0.1), Inches(5.8), Inches(0.42),
            size=15, bold=True, color=col)
        rect(sl, l+Inches(0.15), t+Inches(0.52), Inches(5.8), Inches(0.02), fill=col)
        txt(sl, body, l+Inches(0.15), t+Inches(0.6), Inches(5.8), Inches(1.25),
            size=12, color=TEXT_DARK)
        rect(sl, l+Inches(0.15), t+Inches(2.0), Inches(5.8), Inches(0.4), fill=col)
        txt(sl, f"→  {tag}", l+Inches(0.25), t+Inches(2.05), Inches(5.5), Inches(0.3),
            size=11.5, bold=True, color=WHITE)
    slide_num(sl, 12)


def slide_visualisations(prs):
    sl = add_slide(prs)
    fill_bg(sl, WHITE)
    header(sl, "Visualisations")

    plots = [
        ("f1_heatmap.png",          Inches(0.3),  Inches(1.2), Inches(6.2), Inches(2.9),
         "F1 Heatmap — Random-Split (Feature × Model)"),
        ("cross_project_f1.png",    Inches(6.8),  Inches(1.2), Inches(6.2), Inches(2.9),
         "LOPO F1 by Held-Out Project"),
        ("same_source_comparison.png", Inches(0.3), Inches(4.3), Inches(6.2), Inches(2.8),
         "Mixed-Source vs D4J-Only F1"),
        ("significance_heatmap.png",   Inches(6.8), Inches(4.3), Inches(6.2), Inches(2.8),
         "Wilcoxon p-value Heatmap + CV F1 Rankings"),
    ]
    for fname, l, t, w, h, cap in plots:
        p = os.path.join(PLOTS_DIR, fname)
        if os.path.exists(p):
            sl.shapes.add_picture(p, l, t, w, h)
        txt(sl, cap, l, t+h+Inches(0.03), w, Inches(0.28),
            size=10, color=MID_GRAY, italic=True, align=PP_ALIGN.CENTER)
    slide_num(sl, 13)


def slide_conclusion(prs):
    sl = add_slide(prs)
    fill_bg(sl, DARK_BG)
    rect(sl, 0, 0, SLIDE_W, Inches(0.1), fill=USC_CARDINAL)
    rect(sl, 0, SLIDE_H-Inches(0.1), SLIDE_W, Inches(0.1), fill=USC_GOLD)

    txt(sl, "Limitations & Next Steps",
        Inches(0.6), Inches(0.18), Inches(12.1), Inches(0.7),
        size=30, bold=True, color=WHITE)
    rect(sl, Inches(0.6), Inches(0.86), SLIDE_W-Inches(1.2), Inches(0.04), fill=USC_GOLD)

    limits = [
        "File-level labeling: all methods from buggy commit → label=1 (not just changed method)",
        "Closure dominates D4J sample (62%) and contains JS-interop Java — may not represent pure Java bugs",
        "Statistical power: 5-fold CV insufficient for Wilcoxon significance tests",
        "HistGBM requires dense conversion — 3000-dim TF-IDF dense arrays are expensive",
    ]
    nexts = [
        "Hyperparameter tune AST + Log.Reg (best LOPO model) — most impactful path forward",
        "Feature importance: which AST node types drive cross-project predictions?",
        "Repeat with 10×10 CV to get adequate Wilcoxon power",
        "Method-level labeling: label only the changed method, not all methods in file",
    ]
    txt(sl, "Limitations", Inches(0.6), Inches(1.05), Inches(6.1), Inches(0.4),
        size=15, bold=True, color=USC_GOLD)
    for i, lim in enumerate(limits):
        txt(sl, f"▸  {lim}", Inches(0.6), Inches(1.52)+i*Inches(0.68),
            Inches(6.1), Inches(0.6), size=12.5, color=WHITE)

    txt(sl, "Next Steps", Inches(7.0), Inches(1.05), Inches(6.0), Inches(0.4),
        size=15, bold=True, color=USC_GOLD)
    for i, nxt in enumerate(nexts):
        txt(sl, f"▸  {nxt}", Inches(7.0), Inches(1.52)+i*Inches(0.68),
            Inches(6.0), Inches(0.6), size=12.5, color=WHITE)

    rect(sl, Inches(0.6), Inches(5.95), SLIDE_W-Inches(1.2), Inches(0.04), fill=USC_GOLD)
    txt(sl, "Thank you  ·  Questions?",
        Inches(0.6), Inches(6.1), SLIDE_W-Inches(1.2), Inches(0.55),
        size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, "Saurav Sharma  ·  Yash Desai  ·  Shubham Wani  ·  CSCI 567, USC Spring 2026",
        Inches(0.6), Inches(6.72), SLIDE_W-Inches(1.2), Inches(0.35),
        size=13, color=MID_GRAY, align=PP_ALIGN.CENTER)
    slide_num(sl, 14)


# ── main ───────────────────────────────────────────────────────────────────

def main():
    rand_df = pd.read_csv(os.path.join(RESULTS_DIR, "test_results.csv"))
    lopo_df = pd.read_csv(os.path.join(RESULTS_DIR, "cross_project_results.csv"))
    same_df = pd.read_csv(os.path.join(RESULTS_DIR, "same_source_results.csv"))

    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H

    print("Building presentation …")
    slide_title(prs)
    slide_agenda(prs)
    slide_problem(prs)
    slide_dataset(prs)
    slide_features(prs)
    slide_training(prs)
    slide_random_results(prs, rand_df)
    slide_key_reveal(prs, rand_df, lopo_df)
    slide_lopo_detail(prs, lopo_df, rand_df)
    slide_same_source(prs, same_df, rand_df)
    slide_significance(prs)
    slide_findings(prs)
    slide_visualisations(prs)
    slide_conclusion(prs)

    prs.save(OUT_PATH)
    print(f"Saved: {OUT_PATH}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
