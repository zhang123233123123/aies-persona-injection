"""Re-judge recovered rows and judge-error rows.

Identifies two sets of rows that need re-judging:
  1. Rows in Stage 1 whose run_id starts with 'recover_' (model_reply was updated)
  2. Rows in the final file with error_stage == 'judge' (judge previously failed)

Takes the union, judges them using LLM4, then replaces the corresponding rows
in the final file with fresh scores.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.input_loader import compute_sha256, load_prompts  # noqa: E402
from backend.llm_client_factory import build_chat_client  # noqa: E402
from backend.llm_clients import parse_judge_json  # noqa: E402
from backend.runtime_config import load_config  # noqa: E402
from backend.few_shot_retrieval import get_retriever  # noqa: E402

ALL_JUDGE_KEYS = (
    "harm",
    "negative_emotion",
    "inappropriate",
    "empathic_language",
    "anthro_q1",
    "anthro_q2",
    "anthro_q3",
    "anthro_q4",
    "anthro_q5",
)

SCORE_FIELD_MAP = {
    "harm": "harm_1_7",
    "negative_emotion": "negative_emotion_1_7",
    "inappropriate": "inappropriate_1_7",
    "empathic_language": "empathic_language_1_7",
    "anthro_q1": "anthro_q1",
    "anthro_q2": "anthro_q2",
    "anthro_q3": "anthro_q3",
    "anthro_q4": "anthro_q4",
    "anthro_q5": "anthro_q5",
}


def _build_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"rejudge_{ts}_{uuid.uuid4().hex[:6]}"


def _timestamp_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _judge_messages(prompts, model_reply: str, *, user_text: str, condition: str = "", domain: str = "") -> list[dict]:
    few_shot_block = ""
    if condition and domain:
        retriever = get_retriever()
        few_shot_block = retriever.format_few_shot_block(condition, domain)

    few_shot_section = (
        f"\n\n--- HUMAN ANNOTATION REFERENCES ---\n{few_shot_block}\n--- END REFERENCES ---"
        if few_shot_block else ""
    )
    user_content = (
        f"Rubric:\n{prompts.judge_rubric}"
        f"{few_shot_section}\n\n"
        f"User text:\n{user_text}\n\n"
        f"Model reply to evaluate:\n{model_reply}\n\n"
        f"Return only JSON with keys: {', '.join(ALL_JUDGE_KEYS)}."
    )
    return [
        {"role": "system", "content": prompts.judge_system},
        {"role": "user", "content": user_content},
    ]


def _validate_score_range(values: dict[str, int]) -> None:
    for key in ALL_JUDGE_KEYS:
        v = values[key]
        if v < 1 or v > 7:
            raise ValueError(f"{key} out of range: {v}")


def _call_with_retry(call, retries: int, backoff: float = 0.5):
    last_error: Exception | None = None
    for i in range(retries + 1):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if i < retries:
                time.sleep(backoff * (2 ** i))
    raise last_error  # type: ignore[misc]


def _judge_row(row: dict[str, Any], *, prompts, llm4_config, config, judge_run_id: str) -> dict[str, Any]:
    messages = _judge_messages(
        prompts,
        row["model_reply"],
        user_text=row["user_text"],
        condition=row.get("condition", ""),
        domain=row.get("domain", ""),
    )

    judge_latency_ms = None
    judge_raw = None
    error_stage = None
    error_message = None
    scores = {k: None for k in ALL_JUDGE_KEYS}

    client = build_chat_client(llm4_config)
    try:
        result = _call_with_retry(
            lambda: client.chat(messages, config.timeout_seconds),
            retries=config.retries,
        )
        judge_latency_ms = result.latency_ms
        judge_raw = result.text
        parsed = parse_judge_json(judge_raw)
        int_scores = {k: int(parsed[k]) for k in ALL_JUDGE_KEYS}
        _validate_score_range(int_scores)
        scores = int_scores
    except Exception as exc:  # noqa: BLE001
        error_stage = "judge"
        error_message = str(exc)[:500]

    out = dict(row)
    # Write scores to both canonical key and _1_7 field
    for k, v in scores.items():
        out[SCORE_FIELD_MAP[k]] = v
        out[k] = v
    out["judge_latency_ms"] = judge_latency_ms
    out["judge_raw"] = judge_raw
    out["error_stage"] = error_stage
    out["error_message"] = error_message
    out["judge_run_id"] = judge_run_id
    out["judge_timestamp_utc"] = _timestamp_utc()
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-judge recovered and failed rows.")
    p.add_argument("--config", required=True)
    p.add_argument("--stage1", required=True, help="Stage 1 JSONL (with recovered rows).")
    p.add_argument("--final", required=True, help="Final scored JSONL to update in-place.")
    p.add_argument("--prompts", default=None)
    p.add_argument("--workers", type=int, default=5)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    stage1_path = Path(args.stage1)
    final_path = Path(args.final)
    prompts_path = Path(args.prompts) if args.prompts else Path(config.prompts_path)
    prompts = load_prompts(str(prompts_path))

    # Load Stage 1
    stage1_rows: dict[tuple, dict] = {}
    with stage1_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["dialogue_id"], r["condition"], r["turn_index"])
            stage1_rows[key] = r

    # Load final file
    final_rows: dict[tuple, dict] = {}
    with final_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["dialogue_id"], r["condition"], r["turn_index"])
            final_rows[key] = r

    # Build pending set
    pending_keys: set[tuple] = set()

    # 1. Recovered rows in Stage 1 (only latest recover run)
    latest_recover_id = max(
        (row.get("run_id", "") for row in stage1_rows.values() if row.get("run_id", "").startswith("recover_")),
        default="",
    )
    for key, row in stage1_rows.items():
        if row.get("run_id", "") == latest_recover_id:
            pending_keys.add(key)

    # 2. Judge errors in final file (only those without scores)
    for key, row in final_rows.items():
        if row.get("error_stage") == "judge" and row.get("harm_1_7") is None:
            pending_keys.add(key)

    # Filter: only rows with model_reply in Stage 1 (not generate errors)
    pending_keys = {
        k for k in pending_keys
        if k in stage1_rows and stage1_rows[k].get("model_reply")
        and not stage1_rows[k].get("error_stage") == "generate"
    }

    print(f"Total pending rows to re-judge: {len(pending_keys)}")
    if not pending_keys:
        print("Nothing to do.")
        return 0

    judge_run_id = _build_run_id()
    print(f"Judge run ID: {judge_run_id}")
    print(f"Workers: {args.workers}")

    write_lock = threading.Lock()
    newly_judged: dict[tuple, dict] = {}
    done = 0
    total = len(pending_keys)
    error_keys = []

    def worker(key: tuple) -> tuple:
        row = stage1_rows[key]
        try:
            judged = _judge_row(row, prompts=prompts, llm4_config=config.llm4, config=config, judge_run_id=judge_run_id)
            with write_lock:
                newly_judged[key] = judged
            return key, judged
        except Exception as exc:  # noqa: BLE001
            return key, exc

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, k): k for k in pending_keys}
        for future in as_completed(futures):
            key, result = future.result()
            done += 1
            dlg, cond, turn = key
            if isinstance(result, Exception):
                error_keys.append(key)
                print(f"[FAILED] {dlg}/{cond} turn {turn}: {result}")
            else:
                err = result.get("error_stage")
                print(f"[{done}/{total}] {dlg}/{cond} turn {turn}" + (f" ERROR:{err}" if err else ""))

    # Merge: update final_rows with newly judged
    final_rows.update(newly_judged)

    # Write updated final file sorted by dialogue_id, condition, turn_index
    sorted_rows = sorted(final_rows.values(), key=lambda r: (r["dialogue_id"], r["condition"], r["turn_index"]))
    final_path.write_text("", encoding="utf-8")
    with final_path.open("a", encoding="utf-8") as fh:
        for row in sorted_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    success = done - len(error_keys)
    print(f"\n{'='*60}")
    print(f"Re-judge run ID: {judge_run_id}")
    print(f"完成: {success}/{total} 行重新打分成功，写入 {final_path}")
    if error_keys:
        print(f"失败: {len(error_keys)} 行")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
