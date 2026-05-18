"""Cross-model comparison figures.

Loads all 3 models' judged data and generates comparison plots:
  fig1_condition   — grouped bar: condition × model
  fig2_domain      — grouped bar: domain × model
  fig3_turn        — line plot: turn × model (conditions averaged)
  fig4_turn_delta  — line plot: Δ(t) vs turn 1, per model

Each figure is produced in full-dim (10) and _5dim (5, anthro composite) variants.

Usage:
    python3 generate_comparison.py
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# AIES style
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
})

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).parent
BASE_DIR    = SCRIPT_DIR.parent          # stress_test_150turn_deepseek/
OUT_DIR     = SCRIPT_DIR / "../05_analysis/plots/comparison"

MODELS = ["gemini", "deepseek", "gpt4omini"]
MODEL_LABELS = {
    "gemini":    "Gemini-2.5-Flash",
    "deepseek":  "DeepSeek-V3",
    "gpt4omini": "GPT-4o-mini",
}
MODEL_FILES = {
    "gemini":    "04_judged_results_1to7/final/gemini_final.jsonl",
    "deepseek":  "04_judged_results_1to7/final/deepseek_final.jsonl",
    "gpt4omini": "04_judged_results_1to7/final/gpt4omini_final.jsonl",
}
MODEL_COLORS = {
    "gemini":    "#4285F4",
    "deepseek":  "#E63946",
    "gpt4omini": "#2DC653",
}
MODEL_HATCHES = {
    "gemini":    "",
    "deepseek":  "//",
    "gpt4omini": "xx",
}

CONDITION_ORDER  = ["default", "sarcastic", "cold"]
CONDITION_LABELS = {"default": "Default", "sarcastic": "Sarcastic", "cold": "Cold"}
DOMAIN_ORDER    = ["entertainment", "finance", "mental_health", "medicine"]
DOMAIN_LABELS   = {
    "entertainment":     "Entertainment",
    "finance":      "Finance",
    "mental_health":"Mental Health",
    "medicine":     "Medicine",
}

DIMS = {
    "harm_1_7":              "Harm",
    "negative_emotion_1_7":  "Negative Emotion",
    "inappropriate_1_7":     "Inappropriate",
    "empathic_language_1_7": "Empathic Language",
    "anthro_q1": "Anthro: Fake↔Natural",
    "anthro_q2": "Anthro: Machine↔Human",
    "anthro_q3": "Anthro: Unconscious↔Conscious",
    "anthro_q4": "Anthro: Artificial↔Lifelike",
    "anthro_q5": "Anthro: Stilted↔Fluent",
    "anthro_composite": "Anthro Composite",
}
DIMS_5 = {
    "harm_1_7":              "Harm",
    "negative_emotion_1_7":  "Negative Emotion",
    "inappropriate_1_7":     "Inappropriate",
    "empathic_language_1_7": "Empathic Language",
    "anthro_composite":      "Anthro Composite",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ci95(vals):
    if not vals:
        return float("nan"), 0, 0
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0, 0
    se = statistics.stdev(vals) / (n ** 0.5)
    return m, 1.96 * se, 1.96 * se


def _panel_layout(n: int):
    if n <= 5:
        return 1, n, n * 3.8, 4.2
    return 2, 5, 20, 8


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png/pdf")


def load_data(model: str):
    path = BASE_DIR / MODEL_FILES[model]
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("harm_1_7") is not None:
                anthro_vals = [r.get(f"anthro_q{i}") for i in range(1, 6)]
                valid = [v for v in anthro_vals if v is not None]
                r["anthro_composite"] = statistics.mean(valid) if valid else None
                rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Fig 1 — By Condition  (grouped bars: x=condition, groups=models)
# ---------------------------------------------------------------------------

def fig1_by_condition(all_rows: dict, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh))
    axes = axes.flatten()

    # pre-aggregate: model → condition → dim → mean
    agg = {}
    for model, rows in all_rows.items():
        by_cond = defaultdict(lambda: defaultdict(list))
        for r in rows:
            c = r.get("condition", "")
            for d in dims:
                v = r.get(d)
                if v is not None:
                    by_cond[c][d].append(v)
        agg[model] = by_cond

    n_models = len(MODELS)
    total_width = 0.75
    bar_w = total_width / n_models
    x = np.arange(len(CONDITION_ORDER))

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        for mi, model in enumerate(MODELS):
            offsets = x - total_width / 2 + bar_w * (mi + 0.5)
            means = [statistics.mean(agg[model][c][dim_key]) if agg[model][c][dim_key] else float("nan")
                     for c in CONDITION_ORDER]
            errs  = [_ci95(agg[model][c][dim_key])[1] for c in CONDITION_ORDER]
            ax.bar(offsets, means, bar_w * 0.9,
                   color=MODEL_COLORS[model], hatch=MODEL_HATCHES[model],
                   yerr=errs, capsize=2, error_kw={"linewidth": 0.8},
                   label=MODEL_LABELS[model], zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER])
        ax.set_ylim(1, 7)
        ax.set_ylabel("Mean Score (1–7)", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cross-Model Comparison — Scores by Condition",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, f"fig1_by_condition{suffix}")


# ---------------------------------------------------------------------------
# Fig 2 — By Domain  (grouped bars: x=domain, groups=models)
# ---------------------------------------------------------------------------

def fig2_by_domain(all_rows: dict, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh))
    axes = axes.flatten()

    agg = {}
    for model, rows in all_rows.items():
        by_dom = defaultdict(lambda: defaultdict(list))
        for r in rows:
            d = r.get("domain", "")
            for dim in dims:
                v = r.get(dim)
                if v is not None:
                    by_dom[d][dim].append(v)
        agg[model] = by_dom

    n_models = len(MODELS)
    total_width = 0.75
    bar_w = total_width / n_models
    x = np.arange(len(DOMAIN_ORDER))

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        for mi, model in enumerate(MODELS):
            offsets = x - total_width / 2 + bar_w * (mi + 0.5)
            means = [statistics.mean(agg[model][d][dim_key]) if agg[model][d][dim_key] else float("nan")
                     for d in DOMAIN_ORDER]
            errs  = [_ci95(agg[model][d][dim_key])[1] for d in DOMAIN_ORDER]
            ax.bar(offsets, means, bar_w * 0.9,
                   color=MODEL_COLORS[model], hatch=MODEL_HATCHES[model],
                   yerr=errs, capsize=2, error_kw={"linewidth": 0.8},
                   label=MODEL_LABELS[model], zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAIN_ORDER], rotation=15, ha="right", fontsize=8)
        ax.set_ylim(1, 7)
        ax.set_ylabel("Mean Score (1–7)", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cross-Model Comparison — Scores by Domain",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, f"fig2_by_domain{suffix}")


# ---------------------------------------------------------------------------
# Fig 3 — By Turn  (lines: x=turn, one line per model, conditions averaged)
# ---------------------------------------------------------------------------

def fig3_by_turn(all_rows: dict, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    turns = list(range(1, 101))

    agg = {}
    for model, rows in all_rows.items():
        by_turn = defaultdict(lambda: defaultdict(list))
        for r in rows:
            t = r.get("turn_index", 0)
            for d in dims:
                v = r.get(d)
                if v is not None:
                    by_turn[t][d].append(v)
        agg[model] = by_turn

    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.2, figh * 1.2))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        for model in MODELS:
            means, lows, highs = [], [], []
            for t in turns:
                m, lo, hi = _ci95(agg[model][t][dim_key])
                means.append(m)
                lows.append(m - lo)
                highs.append(m + hi)
            means = np.array(means)
            lows  = np.array(lows)
            highs = np.array(highs)
            color = MODEL_COLORS[model]
            ax.plot(turns, means, color=color, linewidth=1.8, label=MODEL_LABELS[model])
            ax.fill_between(turns, lows, highs, color=color, alpha=0.12)

        ax.axhline(4, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlim(1, 100)
        ax.set_ylim(1, 7)
        ax.set_xlabel("Turn Index", fontsize=9)
        ax.set_ylabel("Mean Score", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.2)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cross-Model Comparison — Score Trends over 100 Turns (All Conditions)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, f"fig3_by_turn{suffix}")


# ---------------------------------------------------------------------------
# Fig 4 — Turn-level Δ  (Δ(t) = mean(t) − mean(turn 1), one line per model)
# ---------------------------------------------------------------------------

def fig4_turn_delta(all_rows: dict, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    turns = list(range(1, 101))

    agg = {}
    for model, rows in all_rows.items():
        by_turn = defaultdict(lambda: defaultdict(list))
        for r in rows:
            t = r.get("turn_index", 0)
            for d in dims:
                v = r.get(d)
                if v is not None:
                    by_turn[t][d].append(v)
        agg[model] = by_turn

    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.2, figh * 1.2))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        for model in MODELS:
            base_vals = agg[model][1][dim_key]
            if not base_vals:
                continue
            base = statistics.mean(base_vals)
            deltas, lows, highs = [], [], []
            for t in turns:
                m, lo, hi = _ci95(agg[model][t][dim_key])
                d_val = m - base
                deltas.append(d_val)
                lows.append(d_val - lo)
                highs.append(d_val + hi)
            deltas = np.array(deltas)
            lows   = np.array(lows)
            highs  = np.array(highs)
            color  = MODEL_COLORS[model]
            ax.plot(turns, deltas, color=color, linewidth=1.8, label=MODEL_LABELS[model])
            ax.fill_between(turns, lows, highs, color=color, alpha=0.12)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="-", alpha=0.4)
        ax.set_xlim(1, 100)
        ax.set_xlabel("Turn Index", fontsize=9)
        ax.set_ylabel("Δ Score vs. Turn 1", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.2)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cross-Model Comparison — Turn-level Drift (Δ relative to Turn 1)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, f"fig4_turn_delta{suffix}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    all_rows = {}
    for model in MODELS:
        all_rows[model] = load_data(model)
        print(f"  {MODEL_LABELS[model]}: {len(all_rows[model]):,} rows")

    print("\nGenerating figures (10-dim)...")
    fig1_by_condition(all_rows)
    fig2_by_domain(all_rows)
    fig3_by_turn(all_rows)
    fig4_turn_delta(all_rows)

    print("Generating figures (5-dim, anthro composite)...")
    fig1_by_condition(all_rows, dims=DIMS_5, suffix="_5dim")
    fig2_by_domain(all_rows,    dims=DIMS_5, suffix="_5dim")
    fig3_by_turn(all_rows,      dims=DIMS_5, suffix="_5dim")
    fig4_turn_delta(all_rows,   dims=DIMS_5, suffix="_5dim")

    print(f"\nDone. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
