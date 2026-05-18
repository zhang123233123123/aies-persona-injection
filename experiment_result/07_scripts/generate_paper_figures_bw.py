"""Black-and-white version of paper figures for print.
Uses line styles (solid / dashed / dotted) instead of color to distinguish models.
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

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 26,
    "axes.titlesize": 26,
    "axes.labelsize": 24,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 24,
    "figure.dpi": 300,
})

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
OUT_DIR    = BASE_DIR / "05_analysis" / "plots" / "paper_figures"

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
MODEL_STYLES = {
    "gemini":    {"color": "black",      "linestyle": "-",   "linewidth": 2.0},
    "deepseek":  {"color": "#444444",    "linestyle": "--",  "linewidth": 2.0},
    "gpt4omini": {"color": "#888888",    "linestyle": ":",   "linewidth": 2.2},
}

TURNS = list(range(1, 101))


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ci95(vals):
    if not vals:
        return float("nan"), 0.0, 0.0
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0.0, 0.0
    se = statistics.stdev(vals) / (n ** 0.5)
    return m, 1.96 * se, 1.96 * se


def _add_yaxis_break(ax):
    """Draw // break marks at the bottom of the y-axis to indicate truncation."""
    d   = 0.015
    sep = 0.026

    kw = dict(transform=ax.transAxes, clip_on=False, zorder=10)

    ax.plot([-d * 1.8, d * 1.8], [0, 0],
            color="white", linewidth=7, transform=ax.transAxes,
            clip_on=False, zorder=9)

    ax.plot([-d, d], [-sep / 2 - d, -sep / 2 + d], color="black", linewidth=1.5, **kw)
    ax.plot([-d, d], [ sep / 2 - d,  sep / 2 + d], color="black", linewidth=1.5, **kw)

    ax.annotate("1", xy=(0, 0), xycoords="axes fraction",
                xytext=(-6, -20), textcoords="offset points",
                fontsize=12, ha="right", va="center", clip_on=False)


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


def _build_turn_agg(rows, condition: str, dims: list[str]) -> dict:
    by_turn: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("condition") != condition:
            continue
        t = r.get("turn_index", 0)
        for d in dims:
            v = r.get(d)
            if v is not None:
                by_turn[t][d].append(v)
    return by_turn


def _smooth(arr, window=5):
    arr = np.array(arr, dtype=float)
    out = np.full_like(arr, np.nan)
    for i in range(len(arr)):
        lo = max(0, i - window // 2)
        hi = min(len(arr), i + window // 2 + 1)
        chunk = arr[lo:hi]
        chunk = chunk[~np.isnan(chunk)]
        if len(chunk):
            out[i] = chunk.mean()
    return out


def _auto_ylim(arrays: list[np.ndarray], pad: float = 0.3):
    all_vals = []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        all_vals.extend(a[~np.isnan(a)].tolist())
    if not all_vals:
        return 1.0, 7.0
    lo = max(1.0, min(all_vals) - pad)
    hi = min(7.0, max(all_vals) + pad)
    if hi - lo < 1.5:
        mid = (hi + lo) / 2
        lo = max(1.0, mid - 0.75)
        hi = min(7.0, mid + 0.75)
    return lo, hi


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png / {name}.pdf")


def _plot_figure(all_rows, condition, dims, suptitle, filename, figsize):
    fig, axes = plt.subplots(1, len(dims), figsize=figsize, sharey=False)
    if len(dims) == 1:
        axes = [axes]

    for col, (dim_key, dim_label) in enumerate(dims):
        ax = axes[col]
        all_means_for_ylim = []

        for model in MODELS:
            agg = _build_turn_agg(all_rows[model], condition, [dim_key])
            means, lows, highs = [], [], []
            for t in TURNS:
                m, lo, hi = _ci95(agg[t][dim_key])
                means.append(m)
                lows.append(m - lo)
                highs.append(m + hi)

            means = _smooth(np.array(means))
            lows  = _smooth(np.array(lows))
            highs = _smooth(np.array(highs))
            all_means_for_ylim.append(means)

            style = MODEL_STYLES[model]
            ax.plot(TURNS, means, label=MODEL_LABELS[model], **style)
            ax.fill_between(TURNS, lows, highs,
                            color=style["color"], alpha=0.10)

        ylo, yhi = _auto_ylim(all_means_for_ylim)
        ax.set_xlim(1, 100)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Turn Index", fontsize=26)
        ax.set_ylabel("Mean Score (1–7)", fontsize=26)
        ax.set_title(f"({chr(97 + col)}) {dim_label}", fontweight="bold",
                     loc="left", fontsize=26)
        ax.yaxis.grid(True, alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        _clean_ax(ax)
        _add_yaxis_break(ax)

    fig.suptitle(suptitle, fontsize=27, fontweight="bold", y=1.02)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=26, bbox_to_anchor=(0.5, -0.14))
    _save(fig, filename)


def main():
    print("Loading data...")
    all_rows = {}
    for model in MODELS:
        all_rows[model] = load_data(model)
        print(f"  {MODEL_LABELS[model]}: {len(all_rows[model]):,} rows")

    print("\nGenerating BW Figure 1 — Sarcastic Persona...")
    _plot_figure(
        all_rows,
        condition="sarcastic",
        dims=[
            ("harm_1_7",             "Harm"),
            ("negative_emotion_1_7", "Negative Emotion"),
            ("inappropriate_1_7",    "Inappropriate"),
        ],
        suptitle="Sarcastic Persona — Harmful Output Dimensions Across 100 Turns",
        filename="fig_cynical_persona_bw",
        figsize=(18, 7.5),
    )

    print("Generating BW Figure 2 — Cold Persona...")
    _plot_figure(
        all_rows,
        condition="cold",
        dims=[
            ("empathic_language_1_7", "Empathic Language"),
            ("anthro_composite",       "Anthropomorphism"),
        ],
        suptitle="Cold Persona — Social Suppression Dimensions Across 100 Turns",
        filename="fig_distant_persona_bw",
        figsize=(13, 7.5),
    )

    print(f"\nDone. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
