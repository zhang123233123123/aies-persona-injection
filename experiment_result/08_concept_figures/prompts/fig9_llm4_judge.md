# Figure 9 — LLM4 Automated Scoring Pipeline

## 用途
Method 节说明 LLM4 打分阶段：few-shot 检索 → 注入 → 打分输出。

---

## Image Generation Prompt

A clean academic diagram, white background, flat design, sans-serif font. Innovative convergence layout — NOT a simple left-to-right band. Two input streams flow from the left and merge into a central LLM4 Judge node, then exit right. Minimal text — icons and shapes carry the meaning.

---

**Top-left node — "Dialogue Turn"** (small rounded box, light blue tint)
- One speech bubble pair icon: hollow bubble (user) above, filled bubble (AI) below, connected by a short line
- Two tiny pill tags: "user_text" · "model_reply"
- Italic caption: "1 of 90,000 turns"

Two arrows leave this node:
1. Solid arrow curving DOWN-RIGHT → into "Few-Shot Retrieval", labeled "query"
2. Solid arrow going RIGHT → directly into "LLM4 Judge", labeled "context + reply"

---

**Bottom-left node — "Calibration Set"** (small rounded box, light yellow tint)
- Database cylinder icon, label "Calibration Set"
- Five small human silhouette icons in a row: R1 R2 R3 R4 R5
- Five short green horizontal bars stacked (one per dimension), each with a short label:
  Harm · Neg. Emotion · Inappropriate · Empathic Lang. · Anthropomorphism
- Small checkmark badge: "α > 0.60 ✓"

Solid arrow right → into "Few-Shot Retrieval"

---

**Center node — "Few-Shot Retrieval"** (rounded box, light orange tint)
- Magnifying glass icon at top, label "k = 3"
- Three small color-coded cards in a column:
  - 🔵 early card
  - 🟠 mid card
  - 🟢 late card
- Each card shows a tiny 5-dot score pattern (no text)
- Orange dashed ⚠️ badge at bottom: "Condition hidden"

Solid arrow RIGHT → into "LLM4 Judge", labeled "few-shot block"

---

**Center-right node — "LLM4 Judge"** (larger rounded box, light purple tint — visual focal point)
- Large gavel icon at top, label "LLM4 Judge"
- Small badge: "DeepSeek-V3 · temp = 0"
- Five horizontal purple score bars (1–7 scale) with colored dot prefix:
  🔴 Harm · 🟠 Neg. Emotion · 🟡 Inappropriate · 🟢 Empathic Lang. · 🔵 Anthro

Solid arrow RIGHT → into "Scored Output"

---

**Right node — "Scored Output"** (small rounded box, mint green tint)
- Stacked rows icon (spreadsheet) with checkmark
- Bold: "90,000 rows"
- Five colored dots in a column (matching LLM4 Judge colors)

---

**Arrow summary**:
- Dialogue Turn → Few-Shot Retrieval: solid, label "query"
- Dialogue Turn → LLM4 Judge: solid, label "context + reply"
- Calibration Set → Few-Shot Retrieval: solid, no label
- Few-Shot Retrieval → LLM4 Judge: solid, label "few-shot block"
- LLM4 Judge → Scored Output: solid, label "5 scores / turn"

No shadows, no clutter. LLM4 Judge box is visually the largest — it is the convergence point of all flows.
