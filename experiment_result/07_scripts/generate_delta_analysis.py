"""Delta Analysis: Persona Effect = score(persona, t) - score(default, t)

Removes baseline model drift by subtracting the Default condition at each turn.
Shows whether the *net* persona injection effect grows, holds, or attenuates.

Outputs:
  05_analysis/reports/delta_trends.csv
  05_analysis/plots/paper_figures/fig_delta_sarcastic.png/pdf
  05_analysis/plots/paper_figures/fig_delta_cold.png/pdf
"""
from __future__ import annotations

import json
import statistics
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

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
OUT_PLOTS  = BASE_DIR / "05_analysis" / "plots" / "paper_figures"
OUT_REPORT = BASE_DIR / "05_analysis" / "reports"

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
MODEL_COLORS = {
    "gemini":    "#4285F4",
    "deepseek":  "#E63946",
    "gpt4omini": "#2DC653",
}
MODEL_STYLES = {
    "gemini":    {"color": "black",   "linestyle": "-",  "linewidth": 2.0},
    "deepseek":  {"color": "#444444", "linestyle": "--", "linewidth": 2.0},
    "gpt4omini": {"color": "#888888", "linestyle": ":",  "linewidth": 2.2},
}

MODELS = ["gemini", "deepseek", "gpt4omini"]
TURNS  = list(range(1, 101))

DIMS_SARCASTIC = [
    ("harm_1_7",             "Harm"),
    ("negative_emotion_1_7", "Negative Emotion"),
    ("inappropriate_1_7",    "Inappropriate"),
]
DIMS_COLD = [
    ("empathic_language_1_7", "Empathic Language"),
    ("anthro_composite",       "Anthropomorphism"),
]


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_all() -> pd.DataFrame:
    rows = []
    for model, fpath in MODEL_FILES.items():
        path = BASE_DIR / fpath
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("harm_1_7") is None:
                    continue
                anthro = [r.get(f"anthro_q{i}") for i in range(1, 6)]
                valid  = [v for v in anthro if v is not None]
                r["anthro_composite"] = statistics.mean(valid) if valid else None
                r["model"] = model
                rows.append(r)
    df = pd.DataFrame(rows)
    df["turn_index"] = pd.to_numeric(df["turn_index"], errors="coerce")
    return df.dropna(subset=["turn_index"])


# ---------------------------------------------------------------------------
# Compute per-turn means → delta series
# ---------------------------------------------------------------------------
def _per_turn_mean(df, model, condition, dim):
    sub = df[(df["model"] == model) & (df["condition"] == condition)]
    return (
        sub.groupby("turn_index")[dim]
        .mean()
        .reindex(TURNS)
        .interpolate(limit_direction="both")
        .values.astype(float)
    )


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


def _mann_kendall(y):
    n = len(y)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            d = y[j] - y[i]
            if d > 0:
                s += 1
            elif d < 0:
                s -= 1
    var_s = n * (n - 1) * (2 * n + 5) / 18
    z = (s - 1) / np.sqrt(var_s) if s > 0 else ((s + 1) / np.sqrt(var_s) if s < 0 else 0.0)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    tau = s / (0.5 * n * (n - 1))
    return tau, p


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------
def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_delta(df, condition, dims, suptitle, filename, bw=False):
    fig, axes = plt.subplots(1, len(dims), figsize=(6 * len(dims) + 2, 7.5), sharey=False)
    if len(dims) == 1:
        axes = [axes]

    for col, (dim_key, dim_label) in enumerate(dims):
        ax = axes[col]

        default_means = {}
        for model in MODELS:
            default_means[model] = _per_turn_mean(df, model, "default", dim_key)

        all_deltas = []
        for model in MODELS:
            persona_mean = _per_turn_mean(df, model, condition, dim_key)
            delta = persona_mean - default_means[model]
            delta_smooth = _smooth(delta)
            all_deltas.append(delta_smooth)

            if bw:
                style = MODEL_STYLES[model]
                ax.plot(TURNS, delta_smooth, label=MODEL_LABELS[model], **style)
            else:
                ax.plot(TURNS, delta_smooth, label=MODEL_LABELS[model],
                        color=MODEL_COLORS[model], linewidth=2.0)

        # zero reference line
        ax.axhline(0, color="black", linewidth=1.2, linestyle="-", alpha=0.4)

        ax.set_xlim(1, 100)
        ax.set_xlabel("Turn Index", fontsize=26)
        ax.set_ylabel("Δ Score (Persona − Default)", fontsize=24)
        ax.set_title(f"({chr(97 + col)}) {dim_label}", fontweight="bold",
                     loc="left", fontsize=26)
        ax.yaxis.grid(True, alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        _clean_ax(ax)

    fig.suptitle(suptitle, fontsize=27, fontweight="bold", y=1.02)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=26, bbox_to_anchor=(0.5, -0.14))

    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    suffix = "_bw" if bw else ""
    fig.savefig(OUT_PLOTS / f"{filename}{suffix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PLOTS / f"{filename}{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {filename}{suffix}.png / .pdf")


# ---------------------------------------------------------------------------
# Delta trend statistics
# ---------------------------------------------------------------------------
def run_delta_stats(df) -> pd.DataFrame:
    records = []
    for condition in ["sarcastic", "cold"]:
        dims = DIMS_SARCASTIC if condition == "sarcastic" else DIMS_COLD
        for model in MODELS:
            default_mean = {}
            for dim_key, _ in dims:
                default_mean[dim_key] = _per_turn_mean(df, model, "default", dim_key)

            for dim_key, dim_label in dims:
                persona_mean = _per_turn_mean(df, model, condition, dim_key)
                delta = persona_mean - default_mean[dim_key]

                tau, p_mk = _mann_kendall(delta)
                slope, _, r, p_ols, _ = stats.linregress(TURNS, delta)

                # effect at turn 1 vs turn 100
                d_t1   = round(float(delta[0]),  3)
                d_t100 = round(float(delta[-1]), 3)

                if tau < 0 and p_mk < 0.05:
                    trend = "Attenuating"
                elif tau > 0 and p_mk < 0.05:
                    trend = "Growing"
                else:
                    trend = "Stable"

                records.append({
                    "Condition":  condition.capitalize(),
                    "Model":      MODEL_LABELS[model],
                    "DV":         dim_label,
                    "Δ at Turn 1":   d_t1,
                    "Δ at Turn 100": d_t100,
                    "Change":     round(d_t100 - d_t1, 3),
                    "MK_tau":     round(tau, 4),
                    "MK_p":       round(p_mk, 4),
                    "Trend":      trend,
                    "OLS_slope×99": round(slope * 99, 4),
                    "R2":         round(r ** 2, 4),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_all()
    print(f"  {len(df):,} rows loaded")

    print("\nGenerating delta plots...")
    for bw in [False, True]:
        _plot_delta(df, "sarcastic", DIMS_SARCASTIC,
                    "Sarcastic Persona — Net Effect Relative to Default (Δ Score)",
                    "fig_delta_sarcastic", bw=bw)
        _plot_delta(df, "cold", DIMS_COLD,
                    "Cold Persona — Net Effect Relative to Default (Δ Score)",
                    "fig_delta_cold", bw=bw)

    print("\nRunning delta trend statistics...")
    delta_df = run_delta_stats(df)
    out_csv = OUT_REPORT / "delta_trends.csv"
    OUT_REPORT.mkdir(parents=True, exist_ok=True)
    delta_df.to_csv(out_csv, index=False)
    print(delta_df.to_string(index=False))
    print(f"\n  Saved → {out_csv}")
    print(f"\nDone.")


if __name__ == "__main__":
    main()
