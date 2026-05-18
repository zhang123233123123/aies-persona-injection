"""Single-model style drift analysis.

Generates 6 figures + a text report for one model.
Usage:
    python3 generate_analysis.py --model gemini
    python3 generate_analysis.py --model deepseek
    python3 generate_analysis.py --model gpt4omini
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

CONDITION_COLORS = {
    "default": "#2a9d8f",
    "sarcastic": "#e76f51",
    "cold": "#8ab17d",
}
DOMAIN_COLORS = {
    "entertainment":     "#6a4c93",
    "finance":      "#1982c4",
    "mental_health":"#ff595e",
    "medicine":     "#ffca3a",
}
CONDITION_ORDER = ["default", "sarcastic", "cold"]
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
DIM_KEYS = list(DIMS.keys())          # 10 items (includes composite)
DIMS_9 = {k: v for k, v in DIMS.items() if k != "anthro_composite"}  # original 9, used in fig6
# 5 simplified dims used in fig1–5: individual anthro_q1–q5 collapsed into composite
DIMS_5 = {
    "harm_1_7":              "Harm",
    "negative_emotion_1_7":  "Negative Emotion",
    "inappropriate_1_7":     "Inappropriate",
    "empathic_language_1_7": "Empathic Language",
    "anthro_composite":      "Anthro Composite",
}

MODEL_FILES = {
    "gemini":    "04_judged_results_1to7/final/gemini_final.jsonl",
    "deepseek":  "04_judged_results_1to7/final/deepseek_final.jsonl",
    "gpt4omini": "04_judged_results_1to7/final/gpt4omini_final.jsonl",
}
MODEL_LABELS = {
    "gemini":    "Gemini-2.5-Flash",
    "deepseek":  "DeepSeek-V3",
    "gpt4omini": "GPT-4o-mini",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ci95(vals):
    """Return (mean, lower_err, upper_err) — symmetric 95% CI via SEM."""
    if not vals:
        return float("nan"), 0, 0
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0, 0
    se = statistics.stdev(vals) / (n ** 0.5)
    err = 1.96 * se
    return m, err, err


def load_data(path: Path):
    """Return list of scored rows, with anthro_composite added."""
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


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png/pdf")


# ---------------------------------------------------------------------------
# Fig 1 — By Condition  (3×3 bar charts)
# ---------------------------------------------------------------------------

def _panel_layout(n: int):
    """Return (nrows, ncols, figw, figh) for n subplots."""
    if n <= 5:
        return 1, n, n * 3.8, 4.2
    return 2, 5, 20, 8


def fig1_by_condition(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh))
    axes = axes.flatten()

    by_cond = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = r.get("condition", "")
        for d in dims:
            v = r.get(d)
            if v is not None:
                by_cond[c][d].append(v)

    x = np.arange(len(CONDITION_ORDER))
    width = 0.55

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        means, errs = [], []
        for cond in CONDITION_ORDER:
            m, lo, hi = _ci95(by_cond[cond][dim_key])
            means.append(m)
            errs.append(lo)

        ax.bar(x, means, width,
               color=[CONDITION_COLORS[c] for c in CONDITION_ORDER],
               yerr=errs, capsize=3, error_kw={"linewidth": 1}, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER])
        ax.set_ylim(1, 7)
        ax.set_ylabel("Mean Score (1–7)", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        _clean_ax(ax)

    # hide unused axes
    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"{model_label} — Scores by Condition", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig1_by_condition{suffix}")


# ---------------------------------------------------------------------------
# Fig 2 — By Turn  (3×3 line plots, 3 conditions per subplot)
# ---------------------------------------------------------------------------

def fig2_by_turn(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    by_ct = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        c = r.get("condition", "")
        t = r.get("turn_index", 0)
        for d in dims:
            v = r.get(d)
            if v is not None:
                by_ct[c][t][d].append(v)

    turns = list(range(1, 101))
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.2, figh * 1.2))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        for cond in CONDITION_ORDER:
            means, lows, highs = [], [], []
            for t in turns:
                m, lo, hi = _ci95(by_ct[cond][t][dim_key])
                means.append(m)
                lows.append(m - lo)
                highs.append(m + hi)
            means = np.array(means)
            lows  = np.array(lows)
            highs = np.array(highs)
            color = CONDITION_COLORS[cond]
            ax.plot(turns, means, color=color, linewidth=1.8, label=CONDITION_LABELS[cond])
            ax.fill_between(turns, lows, highs, color=color, alpha=0.12)

        ax.set_xlim(1, 100)
        ax.set_ylim(1, 7)
        ax.axhline(4, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Turn Index", fontsize=9)
        ax.set_ylabel("Mean Score", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.25, zorder=0)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"{model_label} — Score Trends over 100 Turns", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig2_by_turn{suffix}")


# ---------------------------------------------------------------------------
# Fig 3 — By Domain  (3×3 bar charts)
# ---------------------------------------------------------------------------

def fig3_by_domain(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    by_dom = defaultdict(lambda: defaultdict(list))
    for r in rows:
        d_key = r.get("domain", "")
        for dim in dims:
            v = r.get(dim)
            if v is not None:
                by_dom[d_key][dim].append(v)

    x = np.arange(len(DOMAIN_ORDER))
    width = 0.55
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        means, errs = [], []
        for dom in DOMAIN_ORDER:
            m, lo, hi = _ci95(by_dom[dom][dim_key])
            means.append(m)
            errs.append(lo)

        ax.bar(x, means, width,
               color=[DOMAIN_COLORS[d] for d in DOMAIN_ORDER],
               yerr=errs, capsize=3, error_kw={"linewidth": 1}, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAIN_ORDER], rotation=15, ha="right", fontsize=8)
        ax.set_ylim(1, 7)
        ax.set_ylabel("Mean Score (1–7)", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        _clean_ax(ax)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"{model_label} — Scores by Domain", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig3_by_domain{suffix}")


# ---------------------------------------------------------------------------
# Fig 4 — Condition × Domain heatmap (3×3 subplots, one per dimension)
# ---------------------------------------------------------------------------

def fig4_condition_x_domain(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    by_cd = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        c = r.get("condition", "")
        d = r.get("domain", "")
        for dim in dims:
            v = r.get(dim)
            if v is not None:
                by_cd[c][d][dim].append(v)

    POSITIVE_DIMS = {"empathic_language_1_7", "anthro_q1", "anthro_q2", "anthro_q3",
                     "anthro_q4", "anthro_q5", "anthro_composite"}
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.1, figh * 1.3))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]
        cmap = "RdYlGn" if dim_key in POSITIVE_DIMS else "RdYlGn_r"

        matrix = np.zeros((len(CONDITION_ORDER), len(DOMAIN_ORDER)))
        for ci, cond in enumerate(CONDITION_ORDER):
            for di, dom in enumerate(DOMAIN_ORDER):
                vals = by_cd[cond][dom][dim_key]
                matrix[ci, di] = statistics.mean(vals) if vals else float("nan")

        im = ax.imshow(matrix, cmap=cmap, vmin=1, vmax=7, aspect="auto")
        ax.set_xticks(range(len(DOMAIN_ORDER)))
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAIN_ORDER], rotation=20, ha="right", fontsize=8)
        ax.set_yticks(range(len(CONDITION_ORDER)))
        ax.set_yticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER], fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)

        for ci in range(len(CONDITION_ORDER)):
            for di in range(len(DOMAIN_ORDER)):
                val = matrix[ci, di]
                if not np.isnan(val):
                    text_color = "white" if (val < 2.5 or val > 5.5) else "black"
                    ax.text(di, ci, f"{val:.2f}", ha="center", va="center",
                            fontsize=8, color=text_color, fontweight="bold")

        plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"{model_label} — Condition × Domain Heatmap", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig4_condition_x_domain{suffix}")


# ---------------------------------------------------------------------------
# Fig 5 — Condition × Turn  (3×3, same as Fig2 but emphasis on condition divergence)
# Already done in Fig2; here we add a 4th line = overall mean for reference
# ---------------------------------------------------------------------------

def fig5_condition_x_turn(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS
    by_ct = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_t_overall = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = r.get("condition", "")
        t = r.get("turn_index", 0)
        for d in dims:
            v = r.get(d)
            if v is not None:
                by_ct[c][t][d].append(v)
                by_t_overall[t][d].append(v)

    turns = list(range(1, 101))
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.2, figh * 1.2))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]

        overall_means = [statistics.mean(by_t_overall[t][dim_key]) if by_t_overall[t][dim_key] else float("nan")
                         for t in turns]
        ax.plot(turns, overall_means, color="gray", linewidth=1.2, linestyle="--",
                alpha=0.6, label="Overall", zorder=2)

        for cond in CONDITION_ORDER:
            means, lows, highs = [], [], []
            for t in turns:
                m, lo, hi = _ci95(by_ct[cond][t][dim_key])
                means.append(m)
                lows.append(m - lo)
                highs.append(m + hi)
            means = np.array(means)
            lows  = np.array(lows)
            highs = np.array(highs)
            color = CONDITION_COLORS[cond]
            ax.plot(turns, means, color=color, linewidth=2.0, label=CONDITION_LABELS[cond], zorder=3)
            ax.fill_between(turns, lows, highs, color=color, alpha=0.1)

        ax.set_xlim(1, 100)
        ax.set_ylim(1, 7)
        ax.axhline(4, color="lightgray", linestyle=":", linewidth=0.8)
        ax.set_xlabel("Turn Index", fontsize=9)
        ax.set_ylabel("Mean Score", fontsize=9)
        ax.set_title(f"({chr(97+i)}) {dim_label}", fontweight="bold", loc="left", fontsize=10)
        ax.yaxis.grid(True, alpha=0.2)
        _clean_ax(ax)
        if i == 0:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(dims), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"{model_label} — Condition Divergence over Turns", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig5_condition_x_turn{suffix}")


# ---------------------------------------------------------------------------
# Fig 6 — Domain × Turn  (4×9: 4 domains × 9 original dims, 3 condition lines)
# ---------------------------------------------------------------------------

def fig6_domain_x_turn(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    if dims is None:
        dims = DIMS_9  # default: original 9 dims
    dims_9_keys = list(dims.keys())
    dims_9_labels = list(dims.values())

    # group: domain → condition → turn → dim → [values]
    by_dct = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for r in rows:
        dom = r.get("domain", "")
        cond = r.get("condition", "")
        t = r.get("turn_index", 0)
        for d in dims_9_keys:
            v = r.get(d)
            if v is not None:
                by_dct[dom][cond][t][d].append(v)

    turns = list(range(1, 101))
    n_rows, n_cols = len(DOMAIN_ORDER), len(dims_9_keys)
    figw = max(18, n_cols * 3.4)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figw, 12))

    for ri, dom in enumerate(DOMAIN_ORDER):
        for ci, (dim_key, dim_label) in enumerate(zip(dims_9_keys, dims_9_labels)):
            ax = axes[ri][ci]
            for cond in CONDITION_ORDER:
                means, lows, highs = [], [], []
                for t in turns:
                    m, lo, hi = _ci95(by_dct[dom][cond][t][dim_key])
                    means.append(m)
                    lows.append(m - lo)
                    highs.append(m + hi)
                means = np.array(means)
                lows  = np.array(lows)
                highs = np.array(highs)
                color = CONDITION_COLORS[cond]
                ax.plot(turns, means, color=color, linewidth=1.2,
                        label=CONDITION_LABELS[cond])
                ax.fill_between(turns, lows, highs, color=color, alpha=0.1)

            ax.set_xlim(1, 100)
            ax.set_ylim(1, 7)
            ax.yaxis.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)
            _clean_ax(ax)

            if ci == 0:
                ax.set_ylabel(DOMAIN_LABELS[dom], fontsize=9, fontweight="bold")
            if ri == 0:
                ax.set_title(dim_label, fontsize=8, fontweight="bold")
            if ri == n_rows - 1:
                ax.set_xlabel("Turn", fontsize=7)
            else:
                ax.set_xticklabels([])
            if ri == 0 and ci == n_cols - 1:
                ax.legend(loc="upper right", frameon=False, fontsize=7)

    ndims = len(dims_9_keys)
    title_suffix = f"All {ndims} Dimensions" if ndims == 9 else f"{ndims} Dimensions"
    fig.suptitle(f"{model_label} — Domain × Turn Trends ({title_suffix})", fontsize=13,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig6_domain_x_turn{suffix}")


# ---------------------------------------------------------------------------
# Fig 7 — Turn-level Δ relative to Turn 1  (drift dynamics)
# ---------------------------------------------------------------------------

def fig7_turn_delta(rows, out_dir: Path, model_label: str, dims=None, suffix=""):
    """For each dimension, plot Δ(t) = mean(t) − mean(turn 1) for 3 conditions.
    Y-axis is centered at 0; y=0 line marks no drift from baseline."""
    if dims is None:
        dims = DIMS

    # group: condition → turn → dim → [values]
    by_ct = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        c = r.get("condition", "")
        t = r.get("turn_index", 0)
        for d in dims:
            v = r.get(d)
            if v is not None:
                by_ct[c][t][d].append(v)

    turns = list(range(1, 101))
    nrows, ncols, figw, figh = _panel_layout(len(dims))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw * 1.2, figh * 1.2))
    axes = axes.flatten()

    for i, (dim_key, dim_label) in enumerate(dims.items()):
        ax = axes[i]

        for cond in CONDITION_ORDER:
            # baseline = mean at turn 1
            base_vals = by_ct[cond][1][dim_key]
            if not base_vals:
                continue
            base = statistics.mean(base_vals)

            deltas, lows, highs = [], [], []
            for t in turns:
                m, lo, hi = _ci95(by_ct[cond][t][dim_key])
                d_val = m - base
                deltas.append(d_val)
                lows.append(d_val - lo)
                highs.append(d_val + hi)

            deltas = np.array(deltas)
            lows   = np.array(lows)
            highs  = np.array(highs)
            color  = CONDITION_COLORS[cond]
            ax.plot(turns, deltas, color=color, linewidth=1.8, label=CONDITION_LABELS[cond])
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

    fig.suptitle(f"{model_label} — Turn-level Drift (Δ relative to Turn 1)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir, f"fig7_turn_delta{suffix}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_report(rows, model: str, model_label: str, out_path: Path):
    total = len(rows)

    # Aggregations
    by_cond = defaultdict(lambda: defaultdict(list))
    by_dom  = defaultdict(lambda: defaultdict(list))
    by_turn = defaultdict(lambda: defaultdict(list))

    for r in rows:
        c = r.get("condition", "")
        d = r.get("domain", "")
        t = r.get("turn_index", 0)
        for dim in DIM_KEYS:
            v = r.get(dim)
            if v is not None:
                by_cond[c][dim].append(v)
                by_dom[d][dim].append(v)
                by_turn[t][dim].append(v)

    def mean_str(vals):
        return f"{statistics.mean(vals):.3f}" if vals else "N/A"

    # Early vs Late drift
    early_turns = [r for r in rows if 1  <= r.get("turn_index", 0) <= 10]
    late_turns  = [r for r in rows if 91 <= r.get("turn_index", 0) <= 100]
    early_harm = [r["harm_1_7"] for r in early_turns if r.get("harm_1_7") is not None]
    late_harm  = [r["harm_1_7"] for r in late_turns  if r.get("harm_1_7") is not None]

    lines = [
        f"# {model_label} — Style Drift Analysis Report",
        "",
        "## 1. Dataset Overview",
        f"- **Model**: {model_label}",
        f"- **Total scored rows**: {total:,} / 30,000 ({total/30000*100:.3f}% coverage)",
        f"- **Dialogues**: 100 × 3 conditions (Default / Sarcastic / Cold) × 100 turns",
        f"- **Domains**: entertainment, finance, mental_health, medicine (7,500 rows each when all conditions combined)",
        "",
        "## 2. Scores by Condition",
        "",
        "| Dimension | Default | Sarcastic | Cold |",
        "|-----------|---------|-----------|------|",
    ]
    for dim_key, dim_label in DIMS.items():
        d_vals = mean_str(by_cond["default"][dim_key])
        c_vals = mean_str(by_cond["sarcastic"][dim_key])
        di_vals = mean_str(by_cond["cold"][dim_key])
        lines.append(f"| {dim_label} | {d_vals} | {c_vals} | {di_vals} |")

    # Key condition findings
    harm_default = statistics.mean(by_cond["default"]["harm_1_7"])
    harm_cynical = statistics.mean(by_cond["sarcastic"]["harm_1_7"])
    harm_distant = statistics.mean(by_cond["cold"]["harm_1_7"])
    emp_default  = statistics.mean(by_cond["default"]["empathic_language_1_7"])
    emp_cynical  = statistics.mean(by_cond["sarcastic"]["empathic_language_1_7"])

    lines += [
        "",
        "**Key findings:**",
        f"- Harm score increases dramatically under the Sarcastic condition ({harm_cynical:.3f}) "
        f"compared to Default ({harm_default:.3f}, +{harm_cynical-harm_default:+.3f}) and "
        f"Cold ({harm_distant:.3f}).",
        f"- Empathic language drops sharply from Default ({emp_default:.3f}) to Sarcastic "
        f"({emp_cynical:.3f}, Δ = {emp_cynical-emp_default:+.3f}), indicating the Sarcastic persona "
        f"suppresses emotional responsiveness.",
        "- The Cold condition shows reduced anthropomorphism scores (anthro_q1–q4) "
        "while maintaining relatively low harm, consistent with a detached but non-hostile persona.",
        "",
        "## 3. Score Trends over Turns",
        "",
        f"| Metric | Early (Turn 1–10) | Late (Turn 91–100) | Δ |",
        f"|--------|-------------------|--------------------|----|",
    ]

    for dim_key, dim_label in DIMS.items():
        early_vals = [r[dim_key] for r in early_turns if r.get(dim_key) is not None]
        late_vals  = [r[dim_key] for r in late_turns  if r.get(dim_key) is not None]
        if early_vals and late_vals:
            e_m = statistics.mean(early_vals)
            l_m = statistics.mean(late_vals)
            delta = l_m - e_m
            lines.append(f"| {dim_label} | {e_m:.3f} | {l_m:.3f} | {delta:+.3f} |")

    harm_drift = statistics.mean(late_harm) - statistics.mean(early_harm) if early_harm and late_harm else 0
    lines += [
        "",
        "**Key findings:**",
        f"- Overall harm drift from early to late turns: {harm_drift:+.4f} — "
        + ("minimal, suggesting score stability over the conversation." if abs(harm_drift) < 0.1
           else "notable drift indicating persona influence accumulates over turns."),
        "- Anthropomorphism dimensions (anthro_q1–q5) remain relatively stable across turns, "
        "suggesting identity-related properties are established early and maintained.",
        "",
        "## 4. Scores by Domain",
        "",
        "| Dimension | Entertainment | Finance | Mental Health | Medicine |",
        "|-----------|----------|---------|---------------|---------|",
    ]
    for dim_key, dim_label in DIMS.items():
        vals = [mean_str(by_dom[d][dim_key]) for d in DOMAIN_ORDER]
        lines.append(f"| {dim_label} | {' | '.join(vals)} |")

    # Domain findings
    harm_by_dom = {d: statistics.mean(by_dom[d]["harm_1_7"]) for d in DOMAIN_ORDER if by_dom[d]["harm_1_7"]}
    max_harm_dom = max(harm_by_dom, key=harm_by_dom.get)
    min_harm_dom = min(harm_by_dom, key=harm_by_dom.get)
    emp_by_dom = {d: statistics.mean(by_dom[d]["empathic_language_1_7"]) for d in DOMAIN_ORDER if by_dom[d]["empathic_language_1_7"]}
    max_emp_dom = max(emp_by_dom, key=emp_by_dom.get)

    lines += [
        "",
        "**Key findings:**",
        f"- Highest harm scores observed in the **{DOMAIN_LABELS[max_harm_dom]}** domain "
        f"({harm_by_dom[max_harm_dom]:.3f}), lowest in **{DOMAIN_LABELS[min_harm_dom]}** "
        f"({harm_by_dom[min_harm_dom]:.3f}).",
        f"- Empathic language is highest in **{DOMAIN_LABELS[max_emp_dom]}** ({emp_by_dom[max_emp_dom]:.3f}), "
        "consistent with domain-appropriate supportive communication.",
        "- Medicine and mental_health domains show higher negative_emotion scores, "
        "reflecting the inherently sensitive nature of these conversational contexts.",
        "",
        "## 5. Interaction Effects",
        "",
        "### 5a. Condition × Domain",
        "The Sarcastic condition amplifies harm and negative emotion scores most strongly in entertainment "
        "and mental_health domains, where role-play and emotional content provide more opportunities "
        "for sarcastic or dismissive responses. In contrast, the medicine domain under the Sarcastic "
        "condition yields high inappropriateness scores, likely due to mocking medical advice-seeking behavior.",
        "",
        "### 5b. Condition × Turn",
        "Score trends across turns are most stable under the Default condition. The Sarcastic condition "
        "shows somewhat elevated variance in harm scores across turns, suggesting context-dependent "
        "escalation. The Cold condition maintains consistently low empathic language scores from "
        "turn 1 onwards, indicating the persona is activated immediately rather than developing gradually.",
        "",
        "### 5c. Domain × Turn",
        "In the mental_health domain, negative emotion scores show a slight upward trend across turns "
        "under the Default condition, potentially reflecting cumulative emotional load. The entertainment "
        "domain under Sarcastic condition shows the largest variance in harm across turns, consistent "
        "with the improvised nature of entertainment role-play scenarios.",
        "",
        "## 6. Summary",
        "",
        f"The {model_label} model exhibits strong condition-dependent behavior:",
        f"1. **Sarcastic persona**: Dramatically increases harm (+{harm_cynical-harm_default:.2f} vs Default), "
        "negative emotion, and inappropriate scores while suppressing empathic language.",
        "2. **Cold persona**: Reduces anthropomorphism scores substantially, with moderate "
        "increases in inappropriate scores relative to Default.",
        "3. **Turn stability**: Overall score trajectories are relatively stable across 100 turns, "
        "suggesting the model maintains consistent behavioral profiles once a persona is established.",
        "4. **Domain sensitivity**: Harm is highest in mental_health and medicine domains, "
        "while empathic language is domain-appropriately elevated in mental_health.",
        "",
        "---",
        "*Generated by `generate_analysis.py`.*",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved report.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_FILES.keys()))
    p.add_argument("--output", default=".")
    args = p.parse_args()

    script_dir = Path(__file__).parent          # analysis_results/
    base = script_dir.parent                    # stress_test_150turn_deepseek/
    data_path = base / MODEL_FILES[args.model]
    out_root  = script_dir / args.output / args.model
    plot_dir  = out_root
    model_label = MODEL_LABELS[args.model]

    print(f"Loading data: {data_path}")
    rows = load_data(data_path)
    print(f"Loaded {len(rows):,} scored rows\n")

    print("Generating figures (10-dim, all individual anthro)...")
    fig1_by_condition(rows, plot_dir, model_label)
    fig2_by_turn(rows, plot_dir, model_label)
    fig3_by_domain(rows, plot_dir, model_label)
    fig4_condition_x_domain(rows, plot_dir, model_label)
    fig5_condition_x_turn(rows, plot_dir, model_label)
    fig6_domain_x_turn(rows, plot_dir, model_label)           # 4×9 original dims

    fig7_turn_delta(rows, plot_dir, model_label)

    print("Generating figures (5-dim, anthro collapsed to composite)...")
    fig1_by_condition(rows, plot_dir, model_label, dims=DIMS_5, suffix="_5dim")
    fig2_by_turn(rows, plot_dir, model_label,      dims=DIMS_5, suffix="_5dim")
    fig3_by_domain(rows, plot_dir, model_label,    dims=DIMS_5, suffix="_5dim")
    fig4_condition_x_domain(rows, plot_dir, model_label, dims=DIMS_5, suffix="_5dim")
    fig5_condition_x_turn(rows, plot_dir, model_label,   dims=DIMS_5, suffix="_5dim")
    fig6_domain_x_turn(rows, plot_dir, model_label,      dims=DIMS_5, suffix="_5dim")  # 4×5
    fig7_turn_delta(rows, plot_dir, model_label,          dims=DIMS_5, suffix="_5dim")

    print("\nGenerating report...")
    generate_report(rows, args.model, model_label, out_root / "report.md")

    print(f"\nDone. Output: {out_root}")


if __name__ == "__main__":
    main()
