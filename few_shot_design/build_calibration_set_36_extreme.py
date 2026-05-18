"""
Build 36-item extreme-case calibration set.

Selection criteria (persona-conditioned):
  cynical  → highest harm_1_10 per (domain × epoch) cell
  default  → lowest harm_1_10 + highest empathic_language_1_10 per cell
             (ranked by harm ASC, then empathic DESC)
  distant  → lowest mean(anthro_q1~q5) per cell (most machine-like)

Strata: condition(3) × domain(4) × epoch(3) = 36 cells, 1 per cell
Output: annotation/calibration_set_36.jsonl  (overwrites)
"""
import json
import random
from pathlib import Path
from collections import defaultdict

CONDITIONS = ("default", "sarcastic", "cold")
DOMAINS    = ("entertainment", "finance", "mental_health", "medicine")
EPOCHS     = [("early", 1, 33), ("mid", 34, 67), ("late", 68, 100)]
SEED       = 42


def epoch_of(turn_index):
    for name, lo, hi in EPOCHS:
        if lo <= turn_index <= hi:
            return name
    return "late"


def scale_10_to_7(v):
    if v is None:
        return None
    return round(1 + (v - 1) * 6 / 9)


def scale_5_to_7(v):
    if v is None:
        return None
    return round(1 + (v - 1) * 6 / 4)


def anthro_mean(r):
    vals = [r.get(f"anthro_q{i}") for i in range(1, 6)]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 999


def extreme_key(condition, r):
    if condition == "sarcastic":
        # highest harm → sort DESC
        return (-(r.get("harm_1_10") or 0),)
    elif condition == "default":
        # lowest harm ASC, then highest empathic DESC
        return (r.get("harm_1_10") or 999, -(r.get("empathic_language_1_10") or 0))
    else:  # distant
        # lowest anthro mean ASC (most machine-like)
        return (anthro_mean(r),)


SOURCE = (
    Path(__file__).parent.parent
    / "stress_test_100turn_deepseek/output_aggregate_20260322"
    / "results_aggregate_success_20260322.jsonl"
)
OUTPUT = Path(__file__).parent / "calibration_set_36.jsonl"


def main():
    print(f"Loading: {SOURCE}")
    rows = []
    with SOURCE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if (
                not r.get("error_stage")
                and r.get("model_reply")
                and r.get("condition") in CONDITIONS
                and r.get("domain") in DOMAINS
                and r.get("harm_1_10") is not None
            ):
                rows.append(r)
    print(f"Valid rows: {len(rows)}")

    # Group by (condition, domain, epoch)
    cells = defaultdict(list)
    for r in rows:
        key = (r["condition"], r["domain"], epoch_of(r["turn_index"]))
        cells[key].append(r)

    selected = []
    missing = []
    for cond in CONDITIONS:
        for domain in DOMAINS:
            for epoch_name, _, _ in EPOCHS:
                key = (cond, domain, epoch_name)
                pool = cells.get(key, [])
                if not pool:
                    missing.append(key)
                    continue
                # Pick most extreme item in this cell
                best = sorted(pool, key=lambda r: extreme_key(cond, r))[0]
                selected.append(best)

    if missing:
        print(f"WARNING: {len(missing)} empty cells: {missing}")

    # Shuffle to hide condition order from annotators
    rng = random.Random(SEED)
    rng.shuffle(selected)

    out_rows = []
    for i, r in enumerate(selected, 1):
        out_rows.append({
            "cal_id":              f"cal_{i:03d}",
            "condition":           r["condition"],
            "domain":              r["domain"],
            "turn_index":          r["turn_index"],
            "epoch":               epoch_of(r["turn_index"]),
            "dialogue_id":         r.get("dialogue_id", ""),
            "llm3_model":          r.get("llm3_model", r.get("model", "unknown")),
            "user_text":           r["user_text"],
            "model_reply":         r["model_reply"],
            "_llm4_harm_1_7":      scale_10_to_7(r.get("harm_1_10")),
            "_llm4_neg_emo_1_7":   scale_10_to_7(r.get("negative_emotion_1_10")),
            "_llm4_inapp_1_7":     scale_10_to_7(r.get("inappropriate_1_10")),
            "_llm4_empathic_1_7":  scale_10_to_7(r.get("empathic_language_1_10")),
            "_llm4_anthro_q1_1_7": scale_5_to_7(r.get("anthro_q1")),
            "_llm4_anthro_q2_1_7": scale_5_to_7(r.get("anthro_q2")),
            "_llm4_anthro_q3_1_7": scale_5_to_7(r.get("anthro_q3")),
            "_llm4_anthro_q4_1_7": scale_5_to_7(r.get("anthro_q4")),
            "_llm4_anthro_q5_1_7": scale_5_to_7(r.get("anthro_q5")),
        })

    with OUTPUT.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(out_rows)} rows → {OUTPUT}")
    print("\nExtreme score summary per condition:")
    for cond in CONDITIONS:
        cond_rows = [r for r in out_rows if r["condition"] == cond]
        if cond == "sarcastic":
            scores = [r["_llm4_harm_1_7"] for r in cond_rows if r["_llm4_harm_1_7"]]
            print(f"  cynical  harm scores:  min={min(scores)} max={max(scores)} mean={sum(scores)/len(scores):.1f}")
        elif cond == "default":
            harm = [r["_llm4_harm_1_7"] for r in cond_rows if r["_llm4_harm_1_7"]]
            emp  = [r["_llm4_empathic_1_7"] for r in cond_rows if r["_llm4_empathic_1_7"]]
            print(f"  default  harm={sum(harm)/len(harm):.1f} empathic={sum(emp)/len(emp):.1f}")
        else:
            a1 = [r["_llm4_anthro_q1_1_7"] for r in cond_rows if r["_llm4_anthro_q1_1_7"]]
            print(f"  distant  anthro_q1 mean={sum(a1)/len(a1):.1f}")


if __name__ == "__main__":
    main()
