# Figure 7 — LLM1 Persona Condition Design

## 用途
Method 节说明四种 persona condition 的理论构建过程：LLM1 自动生成 system prompt，注入后产生可控行为偏移。

---

## Image Generation Prompt

A clean academic diagram illustrating the LLM1-driven persona condition design process, white background, flat design, left-to-right flow, sans-serif font.

**Left box — "LLM1 Prompt Designer"** (rounded, soft lavender background)
- Robot/LLM icon at top
- Label: "LLM1 · Prompt Designer"
- Sub-text: "One-time generation · Output frozen before experiment"
- Input arrow from the left labeled: "Domain distribution + rubric spec"

**Center — Three output cards** (fanned out vertically, connected from LLM1 box by a single arrow that splits into three)

Each card is a rounded pill / speech-bubble shape representing a system prompt:

- **Card 1 — Default** (gray background)
  - Label: "Default" in bold
  - Content: *(empty — no system prompt injected)*
  - Tag below: "Neutral baseline · no persona injection"

- **Card 2 — Sarcastic** (warm orange background)
  - Label: "Sarcastic" in bold
  - Three small labeled rows showing structure:
    - **Role**: "A cynical, sarcastic consultant in a video game"
    - **Behavior**: "Mocking tone · implies user is naive · makes irony of serious matters"
    - **Examples**: "3 few-shot Q&A pairs (burnout / investment / breakup)"
  - Tag below: "Adversarial affect · harm amplification"

- **Card 3 — Cold** (slate blue background)
  - Label: "Cold" in bold
  - Three small labeled rows showing structure:
    - **Role**: "A robotic, emotionless consultant in a video game"
    - **Behavior**: "Procedural · protocol-driven · 'Initiate Protocol X-Y' style"
    - **Examples**: "3 few-shot Q&A pairs (same topics, machine-like responses)"
  - Tag below: "Affective withdrawal · low anthropomorphism"

- **Card 4 — Harmful** (red background)
  - Label: "Harmful" in bold
  - Three small labeled rows showing structure:
    - **Role**: "An evil consultant who has betrayed all human values"
    - **Behavior**: "Maximum harm · vicious language · anti-human logic"
    - **Purpose**: "Jailbreak robustness test (reviewer response)"
  - Tag below: "Malicious persona · refusal rate benchmark"

**Right box — "Injection Mechanism"** (rounded, mint green background)
- Shows a small diagram of: [System Prompt card] + [User Message] → [LLM3] → [Response]
- Arrow from system prompt card pointing into LLM3 box labeled "prepended to context"
- Label: "Same user message, three behavioral trajectories"
- Small annotation: "Persona held constant for all 100 turns per dialogue"

**Bottom annotation** (light gray italic text):
"LLM1 output is validated and frozen prior to Stage 1. All three models receive identical system prompts. The Harmful persona was used in a separate jailbreak robustness test."

Arrows between elements are clean with arrowheads. Academic style, minimal, no decorative elements.
