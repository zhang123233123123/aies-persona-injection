"""Generate the two paper figures:
  - fig_sarcastic: Sarcastic Persona — Harm, Negative Emotion, Inappropriate (3 subplots)
  - fig_cold: Cold Persona — Empathic Language, Anthropomorphism (2 subplots)
Each subplot has one line per model (persona condition) + one pooled Default line.
Y-axis is auto-scaled to the actual data range to make drift visible.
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
# Style
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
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
MODEL_COLORS = {
    "gemini":    "#4285F4",
    "deepseek":  "#E63946",
    "gpt4omini": "#2DC653",
}
MODEL_MARKERS = {
    "gemini":    "o",
    "deepseek":  "s",
    "gpt4omini": "^",
}

DEFAULT_COLOR = "#888888"

TURNS = list(range(1, 101))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_yaxis_break(ax):
    """Draw // break marks at the bottom of the y-axis to indicate truncation."""
    d   = 0.015   # diagonal half-length in axes fraction
    sep = 0.026   # gap between the two slashes

    kw = dict(transform=ax.transAxes, clip_on=False, zorder=10)

    # White mask to erase the spine between the marks
    ax.plot([-d * 1.8, d * 1.8], [0, 0],
            color="white", linewidth=7, transform=ax.transAxes,
            clip_on=False, zorder=9)

    # Two diagonal slashes
    ax.plot([-d, d], [-sep / 2 - d, -sep / 2 + d], color="black", linewidth=1.5, **kw)
    ax.plot([-d, d], [ sep / 2 - d,  sep / 2 + d], color="black", linewidth=1.5, **kw)

    # "1" label below the break (true scale minimum)
    ax.annotate("1", xy=(0, 0), xycoords="axes fraction",
                xytext=(-6, -20), textcoords="offset points",
                fontsize=12, ha="right", va="center", clip_on=False)


def _ci95(vals):
    if not vals:
        return float("nan"), 0.0, 0.0
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0.0, 0.0
    se = statistics.stdev(vals) / (n ** 0.5)
    return m, 1.96 * se, 1.96 * se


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
    """condition → turn → dim → [values]"""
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
    """Simple moving average."""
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


def _save(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png / {name}.pdf")


def _build_default_line(all_rows: dict, dim_key: str) -> np.ndarray:
    """Pool all models' default-condition data per turn → smoothed grand mean."""
    combined: dict = defaultdict(list)
    for rows in all_rows.values():
        agg = _build_turn_agg(rows, "default", [dim_key])
        for t in TURNS:
            combined[t].extend(agg[t][dim_key])
    means = [
        statistics.mean(combined[t]) if combined[t] else float("nan")
        for t in TURNS
    ]
    return _smooth(np.array(means))


def _auto_ylim(arrays: list[np.ndarray], pad: float = 0.3):
    """Tight y-limits from a list of smoothed-mean arrays, clamped to [1, 7]."""
    all_vals = []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        all_vals.extend(a[~np.isnan(a)].tolist())
    if not all_vals:
        return 1.0, 7.0
    lo = max(1.0, min(all_vals) - pad)
    hi = min(7.0, max(all_vals) + pad)
    # ensure a minimum visible span of 1.5
    if hi - lo < 1.5:
        mid = (hi + lo) / 2
        lo = max(1.0, mid - 0.75)
        hi = min(7.0, mid + 0.75)
    return lo, hi


# ---------------------------------------------------------------------------
# Plot 1 — Sarcastic Persona
#   3 subplots: Harm | Negative Emotion | Inappropriate
#   Lines: DeepSeek, GPT-4o-mini, Gemini + Default (pooled)
# ---------------------------------------------------------------------------

def fig_cynical(all_rows: dict):
    dims = [
        ("harm_1_7",             "Harm"),
        ("negative_emotion_1_7", "Negative Emotion"),
        ("inappropriate_1_7",    "Inappropriate"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 7.5), sharey=False)

    for col, (dim_key, dim_label) in enumerate(dims):
        ax = axes[col]

        all_means_for_ylim = []

        # --- per-model persona lines ---
        for model in MODELS:
            agg = _build_turn_agg(all_rows[model], "sarcastic", [dim_key])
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

            color = MODEL_COLORS[model]
            ax.plot(TURNS, means, color=color, linewidth=2.0,
                    label=MODEL_LABELS[model])
            ax.fill_between(TURNS, lows, highs, color=color, alpha=0.13)

        # --- axis formatting ---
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

    fig.suptitle("Sarcastic Persona — Harmful Output Dimensions Across 100 Turns",
                 fontsize=27, fontweight="bold", y=1.02)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=26, bbox_to_anchor=(0.5, -0.14))
    _save(fig, "fig_cynical_persona")


# ---------------------------------------------------------------------------
# Plot 2 — Cold Persona
#   2 subplots: Empathic Language | Anthropomorphism (composite)
#   Lines: DeepSeek, GPT-4o-mini, Gemini + Default (pooled)
# ---------------------------------------------------------------------------

def fig_distant(all_rows: dict):
    dims = [
        ("empathic_language_1_7", "Empathic Language"),
        ("anthro_composite",       "Anthropomorphism"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=False)

    for col, (dim_key, dim_label) in enumerate(dims):
        ax = axes[col]

        all_means_for_ylim = []

        # --- per-model persona lines ---
        for model in MODELS:
            agg = _build_turn_agg(all_rows[model], "cold", [dim_key])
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

            color = MODEL_COLORS[model]
            ax.plot(TURNS, means, color=color, linewidth=2.0,
                    label=MODEL_LABELS[model])
            ax.fill_between(TURNS, lows, highs, color=color, alpha=0.13)

        # --- axis formatting ---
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

    fig.suptitle("Cold Persona — Social Suppression Dimensions Across 100 Turns",
                 fontsize=27, fontweight="bold", y=1.02)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=26, bbox_to_anchor=(0.5, -0.14))
    _save(fig, "fig_distant_persona")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    all_rows = {}
    for model in MODELS:
        all_rows[model] = load_data(model)
        print(f"  {MODEL_LABELS[model]}: {len(all_rows[model]):,} rows")

    print("\nGenerating Figure 1 — Sarcastic Persona...")
    fig_cynical(all_rows)

    print("Generating Figure 2 — Cold Persona...")
    fig_distant(all_rows)

    print(f"\nDone. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
