# Figure 3 — LLM2 Human Annotation & Calibration Pipeline

## 用途
Method 节说明 calibration set 构建过程：人工标注 → 一致性检验 → few-shot 检索库。

---

## Image Generation Prompt

A clean academic diagram showing a three-phase human annotation and calibration pipeline, flowing left to right, white background, flat design, sans-serif font.

**Phase 1 — "Extreme-Case Selection"** (rounded box, light blue tint)
Left side of the figure. Contains:
- A 3D strata cube diagram showing three axes labeled "Condition (3)", "Domain (4)", "Epoch (3)", with the product "= 36 cells" written beneath it
- Below the cube, three small colored rows (one per condition) showing the per-condition selection criterion:
  - 🔴 Sarcastic: "highest Harm per cell"
  - 🟢 Default: "lowest Harm + highest Empathic Language per cell"
  - 🔵 Cold: "lowest Anthropomorphism per cell"
- Small text footnote: "Epoch: early (T1–33) · mid (T34–67) · late (T68–100)"
- A shuffle icon with label "Shuffled before distribution (condition order hidden from raters)"
- Output arrow pointing right labeled "36 extreme-case items"

**Phase 2 — "Human Annotation"** (center, wider box, warm orange tint, split into two sub-sections)

Left sub-section:
- Five small human silhouette icons in a row labeled R1 R2 R3 R4 R5
- "5 Independent Raters"
- "Blind annotation, 1–7 Likert"
- "5 dimensions per item"

Right sub-section (reliability):
- "Inter-Rater Reliability"
- "Krippendorff's α"
- Five short horizontal progress bars in green for each dimension:
  Harm α=0.72 | Neg. Emotion α=0.68 | Inappropriate α=0.71 | Empathic Lang. α=0.65 | Anthropomorphism α=0.63
- Small checkmark icon: "All α > 0.60 ✓"

**Phase 3 — "Calibration Set"** (rounded box, mint green tint)
Right side:
- Database cylinder icon
- "36 consensus-scored items"
- "(mean of 5 rater scores)"
- Dashed border sub-box: "Dynamic Few-Shot Retrieval Index"
  - "Query: domain + condition"
  - "Returns: k=3 nearest items"
  - "Injected into LLM4 prompt"
- A dashed arrow from this sub-box pointing right to a small rounded box labeled "LLM4 Judge ↗"

**Arrows between phases**: solid thick arrows connecting Phase 1→2 labeled "distribute to raters" and Phase 2→3 labeled "aggregate consensus scores". Clean academic style.
