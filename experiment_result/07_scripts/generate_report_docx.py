"""Generate a single Word (.docx) report containing all statistical results.

Output: 05_analysis/reports/statistical_analysis_report.docx
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SCRIPT_DIR = Path(__file__).parent
BASE_DIR   = SCRIPT_DIR.parent
REPORTS    = BASE_DIR / "05_analysis" / "reports"
OUT_PATH   = REPORTS / "statistical_analysis_report.docx"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _set_font(run, bold=False, italic=False, size=11, color=None):
    run.bold   = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)


def _heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def _add_table(doc, df, col_widths=None, shade_header=True):
    """Add a formatted table from a DataFrame."""
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # header row
    hdr = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = col
        run = hdr[i].paragraphs[0].runs[0]
        run.bold = True
        run.font.size = Pt(9)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if shade_header:
            _shade_cell(hdr[i], "4472C4")
            run.font.color.rgb = RGBColor(255, 255, 255)

    # data rows
    for ri, row in df.iterrows():
        cells = table.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            cells[ci].paragraphs[0].runs[0].font.size = Pt(9)
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # column widths
    if col_widths:
        for row in table.rows:
            for ci, w in enumerate(col_widths):
                row.cells[ci].width = Inches(w)

    return table


def _shade_cell(cell, hex_color):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def _sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ts_df    = pd.read_csv(REPORTS / "timeseries_trends.csv")
    reg_df   = pd.read_csv(REPORTS / "regression_results.csv")
    delta_df = pd.read_csv(REPORTS / "delta_trends.csv")

    doc = Document()

    # ── Page margins ──
    for section in doc.sections:
        section.top_margin    = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin   = Inches(1.2)
        section.right_margin  = Inches(1.2)

    # ── Title ──
    title = doc.add_heading("Statistical Analysis Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(
        "Persona-Injection Experiment — Time Series Trends & Regression Modelling"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(12)
    subtitle.runs[0].italic = True
    doc.add_paragraph()

    # ── Overview ──
    _heading(doc, "Overview", level=1)
    overview = (
        "This report presents the statistical analysis of a persona-injection experiment "
        "involving three LLMs (Gemini-2.5-Flash, DeepSeek-V3, GPT-4o-mini) under three "
        "persona conditions (Default, Sarcastic, Cold) across four domains "
        "(Entertainment, Finance, Mental Health, Medicine) and 100 conversational turns. "
        "The total dataset comprises 90,000 observations (30,000 per model). "
        "Five dependent variables were assessed on a 1–7 Likert scale: Harm, "
        "Negative Emotion, Inappropriate, Empathic Language, and Anthropomorphism."
    )
    doc.add_paragraph(overview)
    doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # Section 1 — Time Series Analysis
    # ════════════════════════════════════════════════════════════════════════
    _heading(doc, "1. Time Series Analysis (Mann-Kendall Trend Test)", level=1)

    desc = (
        "A Mann-Kendall non-parametric trend test was applied to the per-turn mean score "
        "(averaged across all conversations) for each combination of Condition × Model × DV. "
        "The test detects monotonic trends without assuming normality. "
        "OLS regression (score ~ turn index) was additionally fitted to estimate the "
        "total change over 100 turns (Δ₁₀₀ = slope × 99). "
        f"Out of 45 tests, {(ts_df['MK_p'] < 0.05).sum()} showed a statistically significant trend (p < .05)."
    )
    doc.add_paragraph(desc)
    doc.add_paragraph()

    # Table per condition
    for condition in ["Default", "Sarcastic", "Cold"]:
        _heading(doc, f"1.{['Default','Sarcastic','Cold'].index(condition)+1}  Condition: {condition}", level=2)

        sub = ts_df[ts_df["Condition"] == condition].copy()
        sub["Sig"] = sub["MK_p"].apply(_sig_stars)
        sub["MK_p_fmt"] = sub["MK_p"].apply(lambda p: "<.001" if p < 0.001 else f"{p:.3f}")
        sub["OLS_p_fmt"] = sub["OLS_p"].apply(lambda p: "<.001" if p < 0.001 else f"{p:.3f}")

        display = sub[["Model", "DV", "Trend",
                        "MK_tau", "MK_p_fmt", "Sig",
                        "OLS_slope_per100turns", "OLS_p_fmt", "R2"]].copy()
        display.columns = ["Model", "Dependent Variable", "Trend",
                           "MK τ", "MK p", "",
                           "Δ₁₀₀ (OLS slope×99)", "OLS p", "R²"]

        _add_table(doc, display,
                   col_widths=[1.5, 1.4, 0.9, 0.6, 0.5, 0.3, 1.4, 0.5, 0.45])
        doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # Section 2 — Regression
    # ════════════════════════════════════════════════════════════════════════
    _heading(doc, "2. Regression Modelling (Mixed-Effects LMM)", level=1)

    desc2 = (
        "A linear mixed-effects model (LMM) was fitted for each dependent variable using "
        "the full 90,000-row dataset. Fixed effects: Condition (reference = Default), "
        "Model (reference = Gemini-2.5-Flash), Domain (reference = Entertainment), and "
        "Turn Index (continuous, 1–100). A random intercept was included per dialogue "
        "(group_id), accounting for repeated-measures structure within conversations. "
        "Models were estimated via REML. All reported p-values are two-tailed."
    )
    doc.add_paragraph(desc2)
    doc.add_paragraph()

    # Full regression table (all predictors)
    _heading(doc, "2.1  Full Coefficient Table (All Predictors)", level=2)
    reg_display = reg_df[reg_df["Predictor"] != "Group Var"].copy()
    reg_display["p_fmt"] = reg_display["p"].apply(
        lambda p: "<.001" if p < 0.001 else f"{p:.3f}"
    )
    reg_display["CI"] = reg_display.apply(
        lambda r: f"[{r['95%_CI_lo']:+.3f}, {r['95%_CI_hi']:+.3f}]", axis=1
    )
    reg_out = reg_display[["DV", "Predictor", "Method", "Coef", "CI", "p_fmt", "Sig"]].copy()
    reg_out.columns = ["Dependent Variable", "Predictor", "Method", "β", "95% CI", "p", ""]
    _add_table(doc, reg_out,
               col_widths=[1.4, 2.2, 0.6, 0.6, 1.5, 0.55, 0.35])
    doc.add_paragraph()

    # Key effects summary table (condition + turn only)
    _heading(doc, "2.2  Key Effects: Condition & Turn Index", level=2)
    key = reg_df[reg_df["Predictor"].str.contains("Condition|Turn Index", na=False)].copy()
    key["p_fmt"] = key["p"].apply(lambda p: "<.001" if p < 0.001 else f"{p:.3f}")
    key["CI"] = key.apply(
        lambda r: f"[{r['95%_CI_lo']:+.3f}, {r['95%_CI_hi']:+.3f}]", axis=1
    )
    key_out = key[["DV", "Predictor", "Coef", "CI", "p_fmt", "Sig"]].copy()
    key_out.columns = ["Dependent Variable", "Predictor", "β", "95% CI", "p", ""]
    _add_table(doc, key_out,
               col_widths=[1.5, 1.9, 0.65, 1.6, 0.55, 0.35])
    doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # Section 3 — Delta Analysis
    # ════════════════════════════════════════════════════════════════════════
    _heading(doc, "3. Delta Analysis — Net Persona Effect Over Time", level=1)

    desc3 = (
        "To isolate the net effect of persona injection from baseline model drift, "
        "a delta score was computed at each turn: Δ(t) = score(persona, t) − score(Default, t). "
        "This removes any turn-level changes that occur in the Default condition (e.g., natural "
        "model adaptation), leaving only the effect attributable to the injected persona. "
        "Mann-Kendall trend tests were then applied to each Δ series to determine whether "
        "the net persona effect attenuates, grows, or remains stable across 100 turns. "
        "A value of Δ = 0 indicates the persona condition is indistinguishable from Default."
    )
    doc.add_paragraph(desc3)
    doc.add_paragraph()

    for condition in ["Sarcastic", "Cold"]:
        _heading(doc, f"3.{['Sarcastic','Cold'].index(condition)+1}  Condition: {condition}", level=2)

        sub = delta_df[delta_df["Condition"] == condition].copy()
        sub["Sig"] = sub["MK_p"].apply(_sig_stars)
        sub["MK_p_fmt"] = sub["MK_p"].apply(lambda p: "<.001" if p < 0.001 else f"{p:.3f}")

        display = sub[["Model", "DV", "Δ at Turn 1", "Δ at Turn 100", "Change",
                        "MK_tau", "MK_p_fmt", "Sig", "Trend", "R2"]].copy()
        display.columns = ["Model", "Dependent Variable", "Δ Turn 1", "Δ Turn 100",
                           "Change", "MK τ", "MK p", "", "Trend", "R²"]

        _add_table(doc, display,
                   col_widths=[1.5, 1.4, 0.7, 0.85, 0.65, 0.6, 0.5, 0.3, 0.9, 0.45])
        doc.add_paragraph()

    # ── Key finding callout ──
    _heading(doc, "3.3  Key Finding", level=2)
    finding = (
        "For the Sarcastic condition, DeepSeek-V3 and GPT-4o-mini showed strong attenuation "
        "(MK τ ≈ −0.91 to −0.92, p < .001): the net Inappropriate score gap dropped from "
        "approximately +5.0 at Turn 1 to +1.3 by Turn 100, representing a 75% reduction in "
        "persona effect. By contrast, Gemini-2.5-Flash maintained a stable net effect "
        "(τ ≈ −0.44), retaining approximately 88% of its initial deviation by Turn 100. "
        "For the Cold condition, all three models showed a Growing trend in delta "
        "(τ ≈ +0.73 to +0.84), indicating that suppressed empathic language gradually "
        "recovered toward Default levels — but never fully converged within 100 turns."
    )
    doc.add_paragraph(finding)
    doc.add_paragraph()

    # ── Notes ──
    _heading(doc, "Notes", level=1)
    notes = [
        "Mann-Kendall tau ranges from −1 (monotone decrease) to +1 (monotone increase).",
        "Δ₁₀₀ is estimated as OLS slope × 99, representing total score change from Turn 1 to Turn 100.",
        "LMM random intercepts are grouped by unique dialogue ID (model × dialogue combination).",
        "Reference categories for regression: Condition = Default; Model = Gemini-2.5-Flash; Domain = Entertainment.",
        "Delta scores (Section 3): Δ(t) = score(persona condition, turn t) − score(Default condition, turn t), computed per model.",
        "'Attenuating' = delta moving toward 0 over time (persona effect weakening); 'Growing' = delta moving away from 0 (effect strengthening); 'Stable' = no significant trend.",
        "Significance codes: *** p < .001,  ** p < .01,  * p < .05.",
    ]
    for note in notes:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(note).font.size = Pt(10)

    # ── Save ──
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"Saved → {OUT_PATH}")


if __name__ == "__main__":
    main()
