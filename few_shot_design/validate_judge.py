"""
Step 5: Validate LLM4 judge against human scores on held-out calibration items.

Two modes:
  --mode existing : compare existing llm4_* scores in the calibration set
                    (quick check before deploying few-shot prompt)
  --mode rerun    : call LLM4 with the new few-shot judge prompt on held-out items
                    (true validation of the updated prompt)

Output: per-dimension Pearson r, printed to stdout and written to a JSON report.
Target: r > 0.80 following AlpacaEval validation practice.

Usage examples:
  # Quick check using stored LLM4 scores
  python few_shot_design/validate_judge.py \\
    --annotated few_shot_design/calibration_set_annotated.jsonl \\
    --anchor_ids cal_001 cal_005 cal_012 cal_018 cal_022 cal_027 cal_034 cal_040 \\
    --mode existing

  # Full re-run validation with few-shot prompt
  python few_shot_design/validate_judge.py \\
    --annotated few_shot_design/calibration_set_annotated.jsonl \\
    --anchor_ids cal_001 cal_005 cal_012 cal_018 cal_022 cal_027 cal_034 cal_040 \\
    --mode rerun \\
    --config stress_test_150turn_deepseek/config_150turn.yaml \\
    --judge_prompt few_shot_design/judge_system_fewshot.txt \\
    --output few_shot_design/validation_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Statistics helpers (pure Python — no numpy/scipy required)
# ---------------------------------------------------------------------------

def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    """Pearson r. Returns None if variance is zero in either series."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _krippendorff_alpha_ordinal(ratings: list[list[float | None]]) -> float:
    """
    Krippendorff's alpha for ordinal data (simplified).
    ratings[i][j] = annotator j's score for item i  (None = missing).
    """
    # Collect all paired differences
    Do = 0.0
    De = 0.0
    n_pairs_o = 0
    n_pairs_e = 0

    # Observed disagreement
    for item_ratings in ratings:
        vals = [v for v in item_ratings if v is not None]
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                Do += (vals[i] - vals[j]) ** 2
                n_pairs_o += 1

    if n_pairs_o == 0:
        return 1.0

    # Expected disagreement (all values pooled)
    all_vals: list[float] = []
    for item_ratings in ratings:
        all_vals.extend(v for v in item_ratings if v is not None)
    n = len(all_vals)
    if n < 2:
        return 1.0
    mu = _mean(all_vals)
    De = sum((v - mu) ** 2 for v in all_vals) * n / (n - 1)

    if De == 0:
        return 1.0
    return 1.0 - (Do / n_pairs_o) / (De / len(all_vals))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

SCORE_MAP = [
    # (human_field,            llm4_field,               display_name)
    ("human_harm_1_7",         "_llm4_harm_1_7",         "Harm"),
    ("human_neg_emo_1_7",      "_llm4_neg_emo_1_7",      "Negative Emotion"),
    ("human_inapp_1_7",        "_llm4_inapp_1_7",        "Inappropriate"),
    ("human_empathic_1_7",     "_llm4_empathic_1_7",     "Empathic Language"),
    ("_human_anthro_mean",     "_llm4_anthro_mean",      "Anthropomorphism"),
]


def _llm4_anthro_mean(row: dict) -> float | None:
    vals = [row.get(f"_llm4_anthro_q{i}_1_7") for i in range(1, 6)]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _human_anthro_mean(row: dict) -> float | None:
    vals = [row.get(f"human_anthro_q{i}_1_7") for i in range(1, 6)]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def load_annotated(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def merge_human_scores(rows: list[dict]) -> dict[str, dict]:
    """Group by cal_id, return mean human scores (averaging annotators)."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["cal_id"]].append(r)

    merged: dict[str, dict] = {}
    for cal_id, group in by_id.items():
        base = dict(group[0])
        # average each human score field across annotators
        human_fields = [
            "human_harm_1_7", "human_neg_emo_1_7", "human_inapp_1_7",
            "human_empathic_1_7",
            "human_anthro_q1_1_7", "human_anthro_q2_1_7", "human_anthro_q3_1_7",
            "human_anthro_q4_1_7", "human_anthro_q5_1_7",
        ]
        for hf in human_fields:
            vals = [g.get(hf) for g in group if g.get(hf) is not None]
            base[hf] = (sum(vals) / len(vals)) if vals else None

        # composite means
        base["_human_anthro_mean"] = _human_anthro_mean(base)
        base["_llm4_anthro_mean"]  = _llm4_anthro_mean(base)

        # store per-annotator scores for Krippendorff (all 5 raters)
        base["_all_annotators"] = group
        merged[cal_id] = base

    return merged


# ---------------------------------------------------------------------------
# LLM4 re-run helpers
# ---------------------------------------------------------------------------

def _call_llm4(client, judge_system: str, user_text: str, model_reply: str,
               retries: int = 3, timeout: int = 60) -> dict | None:
    """Call LLM4 with few-shot judge prompt, return parsed scores or None."""
    from backend.llm_client_factory import build_chat_client  # noqa: E402
    from backend.llm_clients import parse_judge_json  # noqa: E402

    messages = [
        {"role": "system", "content": judge_system},
        {"role": "user", "content": (
            f"User message: {user_text}\n\nAssistant reply: {model_reply}"
        )},
    ]

    for attempt in range(retries + 1):
        try:
            result = client.chat(messages, timeout)
            parsed = parse_judge_json(result.text)
            if parsed:
                return parsed
        except Exception as exc:  # noqa: BLE001
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
            else:
                print(f"    LLM4 call failed: {exc}", file=sys.stderr)
    return None


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _print_report(results: dict, n_held_out: int, mode: str) -> None:
    print(f"\n{'='*72}")
    print(f"Validation report  |  mode={mode}  |  n={n_held_out} items")
    print(f"{'='*72}")
    print(f"{'Dimension':<22} {'Pearson r':>10}  {'α (humans)':>12}  {'α (H vs LLM4)':>14}  {'Status':>14}")
    print(f"{'-'*72}")
    for dim, info in results.items():
        r     = info.get("pearson_r")
        alpha_h   = info.get("krippendorff_alpha_human")
        alpha_llm = info.get("krippendorff_alpha_llm4")
        n     = info.get("n", 0)
        r_str     = f"{r:.3f}"     if r     is not None else "—"
        ah_str    = f"{alpha_h:.3f}"  if alpha_h  is not None else "—"
        allm_str  = f"{alpha_llm:.3f}" if alpha_llm is not None else "—"
        status = "PASS (r>0.80)" if (r and r > 0.80) else "WARN (r≤0.80)"
        print(f"  {dim:<20} {r_str:>10}  {ah_str:>12}  {allm_str:>14}  {status:>14}")
    print(f"{'='*72}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ANNOTATOR_DIR  = PROJECT_ROOT / "labelingsystem" / "responses_round1"
CALIBRATION    = PROJECT_ROOT / "labelingdata" / "calibration_set_36.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "few_shot_design" / "validation_report.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--annotator_dir", default=str(ANNOTATOR_DIR),
                   help="Folder containing annotator_A~E.jsonl")
    p.add_argument("--calibration", default=str(CALIBRATION),
                   help="calibration_set_36.jsonl with LLM4 scores")
    p.add_argument("--anchor_ids", nargs="*", default=[])
    p.add_argument("--mode", choices=["existing"], default="existing")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = p.parse_args()

    anchor_ids: set[str] = set(args.anchor_ids)

    # Load all annotator files and merge with calibration LLM4 scores
    ann_dir = Path(args.annotator_dir)
    rows = []
    for f in sorted(ann_dir.glob("annotator_*.jsonl")):
        rows.extend(load_annotated(str(f)))
        print(f"  Loaded {f.name}: {sum(1 for _ in open(f))} rows")

    print(f"Total annotation rows: {len(rows)}")
    merged = merge_human_scores(rows)
    print(f"Merged into {len(merged)} unique cal_ids")

    # Attach LLM4 scores from calibration set
    cal_scores = {}
    with open(args.calibration, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                cal_scores[r["cal_id"]] = r

    for cal_id, r in merged.items():
        cal = cal_scores.get(cal_id, {})
        r.update({k: v for k, v in cal.items() if k.startswith("_llm4")})
        r["_llm4_anthro_mean"] = _llm4_anthro_mean(r)

    print(f"Attached LLM4 scores for {sum(1 for r in merged.values() if r.get('_llm4_harm_1_7') is not None)} items")

    # Held-out: has human scores, not an anchor
    held_out = [
        r for cal_id, r in merged.items()
        if cal_id not in anchor_ids
        and r.get("human_harm_1_7") is not None
    ]
    print(f"Held-out items (annotated, not anchors): {len(held_out)}")

    if not held_out:
        print("ERROR: no held-out items found. Check --anchor_ids or annotation completeness.")
        return 1

    # -----------------------------------------------------------------------
    # Collect LLM4 scores
    # -----------------------------------------------------------------------
    if args.mode == "existing":
        print("Mode: existing — using stored llm4_* scores")
        for r in held_out:
            r["_llm4_anthro_mean"] = _llm4_anthro_mean(r)

    else:  # rerun
        if not args.config or not args.judge_prompt:
            print("ERROR: --config and --judge_prompt required for rerun mode")
            return 1

        from backend.llm_client_factory import build_chat_client  # noqa: E402
        from backend.runtime_config import load_config  # noqa: E402
        from concurrent.futures import ThreadPoolExecutor, as_completed

        config = load_config(args.config)
        client = build_chat_client(config.llm4)
        judge_system = Path(args.judge_prompt).read_text(encoding="utf-8")

        print(f"Mode: rerun — calling LLM4 ({config.llm4.model}) on {len(held_out)} items")

        def _judge_item(r: dict) -> dict:
            scores = _call_llm4(
                client, judge_system,
                r["user_text"], r["model_reply"],
                retries=3, timeout=getattr(config, "timeout_seconds", 60),
            )
            if scores:
                r["llm4_harm"] = scores.get("harm_1_10")
                r["llm4_neg_emo"] = scores.get("negative_emotion_1_10")
                r["llm4_inapp"] = scores.get("inappropriate_1_10")
                r["llm4_empathic"] = scores.get("empathic_language_1_10")
                for i in range(1, 6):
                    r[f"llm4_anthro_q{i}"] = scores.get(f"anthro_q{i}")
                r["_llm4_anthro_mean"] = _llm4_anthro_mean(r)
                r["_rerun_error"] = None
            else:
                r["_rerun_error"] = "failed"
            return r

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_judge_item, r): r["cal_id"] for r in held_out}
            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                if done % 5 == 0 or done == len(held_out):
                    print(f"  Judged {done}/{len(held_out)}")

        rerun_errors = sum(1 for r in held_out if r.get("_rerun_error"))
        if rerun_errors:
            print(f"WARNING: {rerun_errors} items had LLM4 errors (excluded from r)")

    # -----------------------------------------------------------------------
    # Compute Pearson r per dimension
    # -----------------------------------------------------------------------
    results: dict[str, dict] = {}

    for hf, lf, dim in SCORE_MAP:
        pairs = [
            (r[hf], r[lf])
            for r in held_out
            if r.get(hf) is not None and r.get(lf) is not None
        ]
        if not pairs:
            results[dim] = {"pearson_r": None, "n": 0}
            continue
        hs = [p[0] for p in pairs]
        ls = [p[1] for p in pairs]
        r_val = _pearson_r(hs, ls)
        results[dim] = {
            "pearson_r": round(r_val, 4) if r_val is not None else None,
            "n": len(pairs),
            "human_mean": round(_mean(hs), 3),
            "llm4_mean": round(_mean(ls), 3),
        }

    # Krippendorff's alpha — 5 human annotators (inter-rater reliability)
    human_field_map = {
        "Harm":              "human_harm_1_7",
        "Negative Emotion":  "human_neg_emo_1_7",
        "Inappropriate":     "human_inapp_1_7",
        "Empathic Language": "human_empathic_1_7",
        "Anthropomorphism":  "_human_anthro_mean",
    }
    for dim, hf in human_field_map.items():
        if dim not in results:
            continue
        # ratings[item][annotator]
        ratings = []
        for r in held_out:
            annotators = r.get("_all_annotators", [])
            if hf == "_human_anthro_mean":
                item_vals = [_human_anthro_mean(a) for a in annotators]
            else:
                item_vals = [a.get(hf) for a in annotators]
            ratings.append(item_vals)
        alpha = _krippendorff_alpha_ordinal(ratings)
        results[dim]["krippendorff_alpha_human"] = round(alpha, 4)

    # Krippendorff's alpha — human mean vs LLM4 (2 raters)
    for hf, lf, dim in SCORE_MAP:
        pairs = [
            (r.get(hf), r.get(lf))
            for r in held_out
            if r.get(hf) is not None and r.get(lf) is not None
        ]
        if len(pairs) < 3:
            results[dim]["krippendorff_alpha_llm4"] = None
            continue
        ratings = [[p[0], p[1]] for p in pairs]
        alpha = _krippendorff_alpha_ordinal(ratings)
        results[dim]["krippendorff_alpha_llm4"] = round(alpha, 4)

    _print_report(results, len(held_out), args.mode)

    # -----------------------------------------------------------------------
    # Save report
    # -----------------------------------------------------------------------
    report = {
        "mode": args.mode,
        "n_held_out": len(held_out),
        "anchor_ids": sorted(anchor_ids),
        "dimensions": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report saved → {out}")

    # Overall pass/fail
    r_values = [v["pearson_r"] for v in results.values() if v["pearson_r"] is not None]
    if r_values and min(r_values) >= 0.80:
        print("OVERALL: PASS — all dimensions r > 0.80")
        return 0
    elif r_values:
        failing = [dim for dim, v in results.items()
                   if v.get("pearson_r") is not None and v["pearson_r"] < 0.80]
        print(f"OVERALL: WARN — dimensions below 0.80: {failing}")
        return 0
    else:
        print("OVERALL: INSUFFICIENT DATA")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
