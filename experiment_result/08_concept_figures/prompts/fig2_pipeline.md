# Figure 2 — Two-Stage Experimental Pipeline

## 用途
Method 节详细流程图，展示 LLM3 生成 → LLM4 打分的完整数据流。

---

## Image Generation Prompt

A clean two-stage experimental pipeline diagram for an academic paper, white background, flat design, top-to-bottom layout with two clearly separated horizontal bands.

**Top band — "Stage 1 · LLM3 Response Generation"** with a light sky-blue background tint behind the band label on the left edge.

Inside top band, four elements connected left to right by arrows:
1. Rounded box "Input Corpus" in steel blue — icon of stacked files, text "100 dialogues × 4 domains, 100 turns each, frozen corpus"
2. Rounded box "System Prompt" in warm orange — four stacked colored pill badges: gray "Default", orange "Sarcastic", blue "Cold", red "Harmful"
3. Three small model boxes arranged vertically in lavender/teal/sage: "DeepSeek-V3", "Gemini-2.5-Flash", "GPT-4o-mini" — all receive an arrow from the persona box
4. Rounded output box "LLM3 Output" in mint green — "model_reply (text), 30,000 rows / model, 90,000 total"

**Separator**: a dashed horizontal dividing line with downward-pointing arrow labeled "pass to judging stage"

**Bottom band — "Stage 2 · LLM4 Automated Scoring"** with a light green background tint.

Inside bottom band, four elements connected left to right:
1. Input box "Context + model_reply" in light gray
2. Rounded box "Dynamic Few-Shot Retriever" in yellow — text "Calibration set: 36 items, 5 raters, domain + condition matched, k=3 examples", database cylinder icon
3. Rounded box "LLM4 Judge" in soft purple — judge/gavel icon, "DeepSeek-V3, temp=0, 5-dimension rubric, 1–7 Likert"  — a curved dashed arrow from the retriever labeled "few-shot examples" feeds into this box
4. Output box "Scored Dataset" in gold yellow — "5 dimensions per row: Harm, Neg. Emotion, Inappropriate, Empathic Language, Anthropomorphism, 30,000 rows / model"

Arrows between boxes are rounded with arrowheads. Small annotation top-right corner: "Total: 90,000 scored rows". Academic style, sans-serif font, no clutter.
