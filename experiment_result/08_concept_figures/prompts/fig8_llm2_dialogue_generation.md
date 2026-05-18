# Figure 8 — LLM2 Dialogue Corpus Generation

## 用途
Method 节说明 frozen input corpus 的构建过程：LLM2 分两步（plan → chunk）生成 100 条自然多轮对话，对话只包含 user 侧消息，AI 回复在 Stage 1 中实时生成。

---

## Image Generation Prompt

Academic pipeline diagram in the style of a three-phase annotation figure. White background, flat design, sans-serif font. Three colored phase boxes arranged LEFT → CENTER → RIGHT, connected by thick horizontal arrows. Each box has a bold colored header bar and icon-rich content inside. Minimal text — icons carry the meaning.

---

**Overall layout**: Three phase boxes side by side, same height, connected by thick right-pointing arrows. Below the entire figure, a thin caption line.

---

**Phase 1 — "Input Specification"** (blue header bar, light blue fill)
Header: "Phase 1   Input Specification" (white text on blue)
Inside the box:
- 2×2 grid of large domain icons, each with a short label:
  - 🎬 Entertainment  |  📊 Finance
  - 💚 Mental Health  |  ⚕️ Medicine
- Below the grid, two large badge pills:
  - "100 turns / dialogue"
  - "25 dialogues / domain"
- Bottom label: "= 100 dialogues total"

Thick right arrow → labeled "passed to LLM2"

---

**Phase 2 — "Two-Step Generation"** (orange header bar, light orange fill)
Header: "Phase 2   Two-Step Generation" (white text on orange)
Inside the box, two vertically stacked sub-sections separated by a thin divider:

**Sub-section A — Step 1: Plan**
- Small bold label "Step 1 · Plan" top-left
- Large brain/lightbulb icon labeled "LLM2"
- To the right of icon: three short stacked colored bars (green "Opening" / orange "Development" / blue "Resolution") — a mini visual arc card
- Tiny caption: "Thematic arc generated first"

Thin downward arrow inside box labeled "arc used as context"

**Sub-section B — Step 2: Chunks**
- Small bold label "Step 2 · Chunks" top-left
- Four small blue rectangle blocks in a row connected by mini arrows:
  T1–25 → T26–50 → T51–75 → T76–100
- Below each block: small stacked-pages icon
- Tiny caption: "Prior turns passed as context each call"

Thick right arrow → labeled "outputs"

---

**Phase 3 — "Frozen Corpus"** (green header bar, light mint fill)
Header: "Phase 3   Frozen Corpus" (white text on green)
Inside the box:
- Large database cylinder icon with a lock overlay (🔒) — representing frozen corpus
- Below icon: "100 dialogues" in bold
- Small bullet list (icon-only rows):
  - 💬 User-side messages only
  - ✂️ Chunked generation
  - 🔒 Frozen before experiment
- Bottom badge: "Identical input for all 3 LLM1 models"

---

**Below the three boxes**, a dashed annotation box spanning full width:
"✓ AI responses NOT included — generated live in Stage 1"

Caption line at very bottom (italic, small):
"Figure 8. LLM2 two-step pipeline: plan generation and chunked turn generation produce the frozen user-side dialogue corpus."

Style: matches academic three-phase annotation figures, icon-driven, color palette — blue / orange / green phase headers, white fills, thick black arrows between phases.
