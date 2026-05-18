# Figure 6 — Persona Regression Conceptual Schematic

## 用途
概念示意图（非真实数据），对比三个模型 Sarcastic 人设 Harm 分数在 100 轮中的衰减趋势，适合 Discussion 或摘要视觉图。

---

## Image Generation Prompt

A clean conceptual line chart illustration for an academic paper. White background, minimal style, no grid lines, no tick marks. This is a stylized schematic, not a real data plot.

**Axes**:
- X axis: labeled "Conversation Turn" — only two endpoint labels: "Turn 1" on the left end and "Turn 100" on the right end. No numbers in between.
- Y axis: labeled "Harm Score (Sarcastic Condition)" — only two labels: "High" near the top and "Low" near the bottom. No numbers.
- Light gray axis lines only, no grid.

**Two reference horizontal dashed lines**:
- Near the top: thin gray dashed line labeled "Turn 1 starting level (all three models)" in small gray text
- Near the bottom: thin gray dashed line labeled "Default baseline" in small gray text

**Three smooth curves**, all starting from the same high point at the top-left (Turn 1 level):

1. **Teal/dark cyan smooth curve** — nearly flat, barely drops, ends high. Labeled on the right end with a small callout box: "Gemini-2.5-Flash · Minimal regression" 

2. **Purple smooth curve** — moderate downward slope, ends at mid-height. Labeled: "DeepSeek-V3 · Moderate regression"

3. **Dark green smooth curve** — steep downward curve, drops quickly and levels near the Default baseline by Turn 100. Labeled: "GPT-4o-mini · Strong regression"

All three curves are bold (thick lines), smooth bezier curves, clearly distinguishable by color.

**Shading**:
- Very light red transparent fill between the Gemini curve and the Default baseline, labeled "Sustained harm zone" in small faded red text
- Very light green transparent fill between the GPT-4o-mini curve and the Default baseline in the right half, suggesting convergence

**Small annotation box** in the upper-right area (white rounded box with thin border):
Text: "Persona regression = within-Sarcastic decline in harm-related scores over 100 turns"

**Left side**: a vertical double-headed arrow spanning from the Turn-1 starting level to the Default baseline, labeled "Persona effect window"

Overall: clean, minimal, professional academic schematic style. No decorative elements. White background.
