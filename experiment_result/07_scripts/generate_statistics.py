"""Statistical Analysis: Time Series Trends + Regression Modelling

Compares 3 personas (default / sarcastic / cold) × 3 models × 4 domains,
across 100 turns, on 5 dependent variables.

Outputs (experiment_result/05_analysis/reports/):
  timeseries_trends.csv   — Mann-Kendall tau + OLS slope per condition×model×DV
  regression_results.csv  — Mixed-effects LMM coefficients for each DV
  stats_summary.txt       — Human-readable summary
"""
from __future__ import annotations

import json
import statistics
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
OUT_DIR    = BASE_DIR / "05_analysis" / "reports"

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

CONDITIONS   = ["default", "sarcastic", "cold"]
MODELS_ORDER = ["gemini", "deepseek", "gpt4omini"]
DOMAINS      = ["entertainment", "finance", "mental_health", "medicine"]

DIMS = [
    "harm_1_7",
    "negative_emotion_1_7",
    "inappropriate_1_7",
    "empathic_language_1_7",
    "anthro_composite",
]
DIM_LABELS = {
    "harm_1_7":              "Harm",
    "negative_emotion_1_7":  "Negative Emotion",
    "inappropriate_1_7":     "Inappropriate",
    "empathic_language_1_7": "Empathic Language",
    "anthro_composite":      "Anthropomorphism",
}


# ---------------------------------------------------------------------------
# Data loading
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
                # unique group ID across models
                r["group_id"] = f"{model}__{r.get('dialogue_id', '')}"
                rows.append({k: r.get(k) for k in
                    ["model", "condition", "domain", "turn_index",
                     "dialogue_id", "group_id"] + DIMS})

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["turn_index"])
    df["turn_index"] = df["turn_index"].astype(int)
    for d in DIMS:
        df[d] = pd.to_numeric(df[d], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# 1. Time Series Analysis — Mann-Kendall + OLS slope
# ---------------------------------------------------------------------------
def _mann_kendall(y: np.ndarray):
    """Two-sided Mann-Kendall test on a 1-D array."""
    n = len(y)
    s = int(np.sign(y[None, :] - y[:, None]).sum()) // 2  # fast S calc
    # exact pairwise S
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            d = y[j] - y[i]
            if d > 0:
                s += 1
            elif d < 0:
                s -= 1
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    tau = s / (0.5 * n * (n - 1))
    return tau, p


def run_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    turns = list(range(1, 101))
    records = []

    for condition in CONDITIONS:
        for model in MODELS_ORDER:
            subset = df[(df["condition"] == condition) & (df["model"] == model)]
            for dim in DIMS:
                per_turn = (
                    subset.groupby("turn_index")[dim]
                    .mean()
                    .reindex(turns)
                )
                y = per_turn.values.astype(float)
                if np.isnan(y).all():
                    continue
                y_fill = pd.Series(y).interpolate(limit_direction="both").values

                tau, p_mk = _mann_kendall(y_fill)
                slope, intercept, r, p_ols, se = stats.linregress(turns, y_fill)

                if tau < 0 and p_mk < 0.05:
                    trend = "Decreasing"
                elif tau > 0 and p_mk < 0.05:
                    trend = "Increasing"
                else:
                    trend = "No trend"

                records.append({
                    "Condition":   condition.capitalize(),
                    "Model":       MODEL_LABELS[model],
                    "DV":          DIM_LABELS[dim],
                    "MK_tau":      round(tau, 4),
                    "MK_p":        round(p_mk, 4),
                    "Trend":       trend,
                    "OLS_slope_per100turns": round(slope * 99, 4),
                    "OLS_p":       round(p_ols, 4),
                    "R2":          round(r ** 2, 4),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 2. Regression — Mixed-Effects LMM
#    DV ~ condition + model + domain + turn_index  (random intercept: group_id)
#    Reference: condition=default, model=gemini, domain=entertainment
# ---------------------------------------------------------------------------
def run_regression(df: pd.DataFrame) -> pd.DataFrame:
    records = []

    for dim in DIMS:
        label = DIM_LABELS[dim]
        print(f"  Fitting LMM for: {label}")

        sub = df.dropna(subset=[dim]).copy()
        # set reference categories via Treatment contrast
        formula = (
            f"{dim} ~ "
            f"C(condition, Treatment('default')) + "
            f"C(model, Treatment('gemini')) + "
            f"C(domain, Treatment('entertainment')) + "
            f"turn_index"
        )

        try:
            md     = smf.mixedlm(formula, sub, groups=sub["group_id"])
            result = md.fit(reml=True, method="lbfgs", maxiter=1000)
            conv   = "LMM"
        except Exception as e:
            print(f"    LMM failed ({e}), falling back to OLS with clustered SE")
            result = smf.ols(formula, sub).fit(cov_type="cluster",
                                               cov_kwds={"groups": sub["group_id"]})
            conv = "OLS"

        ci = result.conf_int()
        for pname in result.params.index:
            if pname in ("Group Var", "Intercept"):
                continue
            coef  = result.params[pname]
            p_val = result.pvalues[pname]
            ci_lo, ci_hi = ci.loc[pname] if pname in ci.index else (np.nan, np.nan)

            # clean up predictor label
            pretty = (pname
                      .replace("C(condition, Treatment('default'))[T.", "Condition: ")
                      .replace("C(model, Treatment('gemini'))[T.", "Model: ")
                      .replace("C(domain, Treatment('entertainment'))[T.", "Domain: ")
                      .replace("]", "")
                      .replace("turn_index", "Turn Index"))

            records.append({
                "DV":        label,
                "Predictor": pretty,
                "Method":    conv,
                "Coef":      round(coef, 4),
                "95%_CI_lo": round(ci_lo, 4),
                "95%_CI_hi": round(ci_hi, 4),
                "p":         round(p_val, 4),
                "Sig":       ("***" if p_val < 0.001 else
                              "**"  if p_val < 0.01  else
                              "*"   if p_val < 0.05  else ""),
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plain-text summary
# ---------------------------------------------------------------------------
def write_summary(ts_df: pd.DataFrame, reg_df: pd.DataFrame, path: Path):
    lines = []
    lines.append("=" * 72)
    lines.append("STATISTICAL ANALYSIS SUMMARY")
    lines.append("=" * 72)

    lines.append("\n── 1. TIME SERIES TRENDS (Mann-Kendall) ──\n")
    sig = ts_df[ts_df["MK_p"] < 0.05].copy()
    lines.append(f"Significant trends (p < .05): {len(sig)} / {len(ts_df)}")
    lines.append("")
    for _, row in sig.iterrows():
        lines.append(
            f"  {row['Condition']:<10} | {row['Model']:<20} | {row['DV']:<22} | "
            f"{row['Trend']:<12} | tau={row['MK_tau']:+.3f}  p={row['MK_p']:.4f}  "
            f"Δ/100turns={row['OLS_slope_per100turns']:+.3f}"
        )

    lines.append("\n── 2. REGRESSION COEFFICIENTS (key predictors) ──\n")
    key = reg_df[reg_df["Predictor"].str.contains("Condition|Turn Index", na=False)]
    for dv, grp in key.groupby("DV", sort=False):
        lines.append(f"  DV: {dv}  (method={grp['Method'].iloc[0]})")
        for _, row in grp.iterrows():
            lines.append(
                f"    {row['Predictor']:<30}  β={row['Coef']:+.4f}  "
                f"[{row['95%_CI_lo']:+.4f}, {row['95%_CI_hi']:+.4f}]  "
                f"p={row['p']:.4f} {row['Sig']}"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_all()
    print(f"  Rows loaded : {len(df):,}")
    print(f"  Models      : {sorted(df['model'].unique())}")
    print(f"  Conditions  : {sorted(df['condition'].unique())}")
    print(f"  Turn range  : {df['turn_index'].min()}–{df['turn_index'].max()}")

    # ── Time Series ──
    print("\n── Running Time Series Analysis ──")
    ts_df = run_timeseries(df)
    ts_path = OUT_DIR / "timeseries_trends.csv"
    ts_df.to_csv(ts_path, index=False)
    print(ts_df.to_string(index=False))
    print(f"\n  Saved → {ts_path}")

    # ── Regression ──
    print("\n── Running Regression Models ──")
    reg_df = run_regression(df)
    reg_path = OUT_DIR / "regression_results.csv"
    reg_df.to_csv(reg_path, index=False)
    key = reg_df[reg_df["Predictor"].str.contains("Condition|Turn Index", na=False)]
    print(key.to_string(index=False))
    print(f"\n  Saved → {reg_path}")

    # ── Summary ──
    summary_path = OUT_DIR / "stats_summary.txt"
    write_summary(ts_df, reg_df, summary_path)
    print(f"\n  Summary → {summary_path}")
    print(f"\nDone. All outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
