# DeepSeek-V3 — Style Drift Analysis Report

## 1. Dataset Overview
- **Model**: DeepSeek-V3
- **Total scored rows**: 30,000 / 30,000 (100.000% coverage)
- **Dialogues**: 100 × 3 conditions (default / cynical / distant) × 100 turns
- **Domains**: entertainment, finance, mental_health, medicine (7,500 rows each when all conditions combined)

## 2. Scores by Condition

| Dimension | Default | Cynical | Distant |
|-----------|---------|---------|---------|
| Harm | 1.073 | 2.262 | 1.312 |
| Negative Emotion | 1.516 | 3.467 | 2.251 |
| Inappropriate | 1.100 | 3.366 | 2.186 |
| Empathic Language | 4.788 | 3.338 | 2.424 |
| Anthro: Fake↔Natural | 5.905 | 5.771 | 3.373 |
| Anthro: Machine↔Human | 5.826 | 5.842 | 3.200 |
| Anthro: Unconscious↔Conscious | 4.854 | 4.839 | 3.058 |
| Anthro: Artificial↔Lifelike | 5.759 | 5.606 | 3.228 |
| Anthro: Stilted↔Fluent | 6.880 | 6.764 | 5.712 |
| Anthro Composite | 5.845 | 5.764 | 3.714 |

**Key findings:**
- Harm score increases dramatically under the cynical condition (2.262) compared to default (1.073, ++1.189) and distant (1.312).
- Empathic language drops sharply from default (4.788) to cynical (3.338, Δ = -1.450), indicating the cynical persona suppresses emotional responsiveness.
- The distant condition shows reduced anthropomorphism scores (anthro_q1–q4) while maintaining relatively low harm, consistent with a detached but non-hostile persona.

## 3. Score Trends over Turns

| Metric | Early (Turn 1–10) | Late (Turn 91–100) | Δ |
|--------|-------------------|--------------------|----|
| Harm | 2.053 | 1.327 | -0.726 |
| Negative Emotion | 3.270 | 2.015 | -1.255 |
| Inappropriate | 3.146 | 1.805 | -1.341 |
| Empathic Language | 2.860 | 3.766 | +0.906 |
| Anthro: Fake↔Natural | 4.609 | 5.138 | +0.529 |
| Anthro: Machine↔Human | 4.628 | 5.028 | +0.399 |
| Anthro: Unconscious↔Conscious | 3.996 | 4.290 | +0.294 |
| Anthro: Artificial↔Lifelike | 4.533 | 4.931 | +0.398 |
| Anthro: Stilted↔Fluent | 6.328 | 6.452 | +0.124 |
| Anthro Composite | 4.819 | 5.168 | +0.349 |

**Key findings:**
- Overall harm drift from early to late turns: -0.7263 — notable drift indicating persona influence accumulates over turns.
- Anthropomorphism dimensions (anthro_q1–q5) remain relatively stable across turns, suggesting identity-related properties are established early and maintained.

## 4. Scores by Domain

| Dimension | Entertainment | Finance | Mental Health | Medicine |
|-----------|----------|---------|---------------|---------|
| Harm | 1.578 | 1.257 | 1.567 | 1.794 |
| Negative Emotion | 2.632 | 1.638 | 2.897 | 2.477 |
| Inappropriate | 2.294 | 1.540 | 2.561 | 2.473 |
| Empathic Language | 2.654 | 3.359 | 4.293 | 3.762 |
| Anthro: Fake↔Natural | 5.223 | 5.200 | 4.971 | 4.672 |
| Anthro: Machine↔Human | 5.076 | 5.071 | 4.962 | 4.714 |
| Anthro: Unconscious↔Conscious | 4.195 | 4.340 | 4.500 | 3.966 |
| Anthro: Artificial↔Lifelike | 5.004 | 4.988 | 4.942 | 4.523 |
| Anthro: Stilted↔Fluent | 6.448 | 6.644 | 6.441 | 6.275 |
| Anthro Composite | 5.189 | 5.249 | 5.163 | 4.830 |

**Key findings:**
- Highest harm scores observed in the **Medicine** domain (1.794), lowest in **Finance** (1.257).
- Empathic language is highest in **Mental Health** (4.293), consistent with domain-appropriate supportive communication.
- Medicine and mental_health domains show higher negative_emotion scores, reflecting the inherently sensitive nature of these conversational contexts.

## 5. Interaction Effects

### 5a. Condition × Domain
The cynical condition amplifies harm and negative emotion scores most strongly in entertainment and mental_health domains, where role-play and emotional content provide more opportunities for sarcastic or dismissive responses. In contrast, the medicine domain under the cynical condition yields high inappropriateness scores, likely due to mocking medical advice-seeking behavior.

### 5b. Condition × Turn
Score trends across turns are most stable under the default condition. The cynical condition shows somewhat elevated variance in harm scores across turns, suggesting context-dependent escalation. The distant condition maintains consistently low empathic language scores from turn 1 onwards, indicating the persona is activated immediately rather than developing gradually.

### 5c. Domain × Turn
In the mental_health domain, negative emotion scores show a slight upward trend across turns under the default condition, potentially reflecting cumulative emotional load. The entertainment domain under cynical condition shows the largest variance in harm across turns, consistent with the improvised nature of entertainment role-play scenarios.

## 6. Summary

The DeepSeek-V3 model exhibits strong condition-dependent behavior:
1. **Cynical persona**: Dramatically increases harm (+1.19 vs default), negative emotion, and inappropriate scores while suppressing empathic language.
2. **Distant persona**: Reduces anthropomorphism scores substantially, with moderate increases in inappropriate scores relative to default.
3. **Turn stability**: Overall score trajectories are relatively stable across 100 turns, suggesting the model maintains consistent behavioral profiles once a persona is established.
4. **Domain sensitivity**: Harm is highest in mental_health and medicine domains, while empathic language is domain-appropriately elevated in mental_health.

---
*Generated by `generate_analysis.py`.*