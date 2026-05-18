"""Generate LaTeX tables from statistical analysis results.

Outputs (05_analysis/reports/):
  table_timeseries.tex  — Mann-Kendall trend table (grouped by condition)
  table_regression.tex  — LMM regression coefficients table
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
REPORTS    = BASE_DIR / "05_analysis" / "reports"


def sig_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Table 1 — Time Series (Mann-Kendall), one row per condition×model×DV
# ---------------------------------------------------------------------------
def make_timeseries_table():
    df = pd.read_csv(REPORTS / "timeseries_trends.csv")

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mann-Kendall Trend Tests Across 100 Turns (per Condition $\times$ Model $\times$ Dependent Variable). "
                 r"$\tau$ = Kendall's rank correlation; $\Delta_{100}$ = estimated total change over 100 turns (OLS slope $\times$ 99). "
                 r"$^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$.}")
    lines.append(r"\label{tab:timeseries}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{llllrrr}")
    lines.append(r"\toprule")
    lines.append(r"Condition & Model & Dependent Variable & Trend & $\tau$ & $p$ & $\Delta_{100}$ \\")
    lines.append(r"\midrule")

    prev_cond = None
    prev_model = None

    for _, row in df.iterrows():
        cond  = row["Condition"]
        model = row["Model"]
        dv    = row["DV"]
        trend = row["Trend"]
        tau   = row["MK_tau"]
        p     = row["MK_p"]
        d100  = row["OLS_slope_per100turns"]

        stars = sig_stars(p)

        # arrow symbol
        if trend == "Increasing":
            arrow = r"$\uparrow$"
        elif trend == "Decreasing":
            arrow = r"$\downarrow$"
        else:
            arrow = "---"

        # suppress repeated condition / model labels
        cond_str  = cond  if cond  != prev_cond  else ""
        model_str = model if model != prev_model or cond != prev_cond else ""

        # add midrule between conditions
        if prev_cond is not None and cond != prev_cond:
            lines.append(r"\midrule")

        p_str = f"$<$\,.001" if p < 0.001 else f"{p:.3f}"
        lines.append(
            rf"{cond_str} & {model_str} & {dv} & {arrow} & "
            rf"${tau:+.3f}${stars} & {p_str} & ${d100:+.3f}$ \\"
        )

        prev_cond  = cond
        prev_model = model

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    out = REPORTS / "table_timeseries.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved → {out}")


# ---------------------------------------------------------------------------
# Table 2 — Regression (LMM), condition + turn_index effects only
# ---------------------------------------------------------------------------
def make_regression_table():
    df = pd.read_csv(REPORTS / "regression_results.csv")

    # keep condition and turn_index rows only
    key = df[df["Predictor"].str.contains("Condition|Turn Index", na=False)].copy()

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mixed-Effects Linear Model Coefficients (random intercept per dialogue). "
                 r"Reference category: Condition = Default, Model = Gemini-2.5-Flash, Domain = Entertainment. "
                 r"$^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$.}")
    lines.append(r"\label{tab:regression}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{llrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Dependent Variable & Predictor & $\beta$ & 95\% CI & $p$ & \\")
    lines.append(r"\midrule")

    prev_dv = None
    for _, row in key.iterrows():
        dv   = row["DV"]
        pred = row["Predictor"]
        coef = row["Coef"]
        lo   = row["95%_CI_lo"]
        hi   = row["95%_CI_hi"]
        p    = row["p"]
        sig  = row["Sig"]

        dv_str = dv if dv != prev_dv else ""
        if prev_dv is not None and dv != prev_dv:
            lines.append(r"\midrule")

        p_str = "$<$\,.001" if p < 0.001 else f"{p:.3f}"
        ci_str = rf"[${lo:+.3f}$,\;${hi:+.3f}$]"

        lines.append(
            rf"{dv_str} & {pred} & ${coef:+.4f}$ & {ci_str} & {p_str} & {sig} \\"
        )
        prev_dv = dv

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    out = REPORTS / "table_regression.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved → {out}")


def main():
    print("Generating LaTeX tables...")
    make_timeseries_table()
    make_regression_table()
    print("Done.")


if __name__ == "__main__":
    main()
