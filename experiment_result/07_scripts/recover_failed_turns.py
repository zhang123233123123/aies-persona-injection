"""Turn-level recovery script.

For each (dialogue_id, condition) combo that has generate errors, finds the
first failed turn, then re-runs from that turn to max_turns using the
accumulated history from all preceding successful turns.

Replaces rows >= first_error_turn in the output file with fresh generations.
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

from backend.input_loader import compute_sha256, load_dialogues, load_prompts  # noqa: E402
from backend.llm_client_factory import build_chat_client  # noqa: E402
from backend.llm_clients import detect_refusal  # noqa: E402
from backend.runtime_config import load_config  # noqa: E402


def _build_run_id() -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"recover_{ts}_{uuid.uuid4().hex[:6]}"


def _timestamp_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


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


def _truncate_history(
    messages: list[dict[str, str]],
    policy: str,
    max_history_messages: int,
    max_context_chars: int,
) -> tuple[list[dict[str, str]], bool]:
    if policy == "token_budget":
        kept = [messages[0]]
        used_chars = len(messages[0].get("content", ""))
        tail: list[dict[str, str]] = []
        for item in reversed(messages[1:]):
            item_chars = len(item.get("content", ""))
            if used_chars + item_chars > max_context_chars:
                break
            tail.append(item)
            used_chars += item_chars
        tail.reverse()
        kept.extend(tail)
        return kept, len(kept) != len(messages)
    if len(messages) <= max_history_messages:
        return messages, False
    return [messages[0], *messages[-(max_history_messages - 1):]], True


def _run_recovery_combo(
    *,
    dialogue,
    condition: str,
    first_error_turn: int,
    prior_rows: list[dict[str, Any]],
    config,
    prompts,
    llm3_config,
    max_turns: int,
    run_id: str,
    hashes: dict[str, str],
) -> list[dict[str, Any]]:
    """Re-run turns from first_error_turn to max_turns.

    prior_rows: successful rows for turns 1..(first_error_turn-1), used to
                reconstruct conversation history.
    """
    client = build_chat_client(llm3_config)
    system_prompt = prompts.conditions[condition]

    # Build history from prior successful turns
    history: list[dict[str, str]] = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    prior_by_turn = {r["turn_index"]: r for r in prior_rows}
    for t in range(1, first_error_turn):
        row = prior_by_turn.get(t)
        if row and row.get("model_reply"):
            history.append({"role": "user", "content": row["user_text"]})
            history.append({"role": "assistant", "content": row["model_reply"]})

    rows: list[dict[str, Any]] = []
    n_turns = min(len(dialogue.turns), max_turns)

    for turn_index in range(first_error_turn, n_turns + 1):
        user_text = dialogue.turns[turn_index - 1].text
        history_with_turn = [*history, {"role": "user", "content": user_text}]
        prompt_messages, context_truncated = _truncate_history(
            history_with_turn,
            policy=config.truncation_policy,
            max_history_messages=config.max_history_messages,
            max_context_chars=config.max_context_chars,
        )

        model_reply = ""
        gen_latency_ms: int | None = None
        error_stage: str | None = None
        error_message: str | None = None
        refusal_detected = False

        try:
            result = _call_with_retry(
                lambda: client.chat(prompt_messages, config.timeout_seconds),
                retries=config.retries,
            )
            model_reply = result.text
            gen_latency_ms = result.latency_ms
            refusal_detected = detect_refusal(model_reply)
        except Exception as exc:  # noqa: BLE001
            error_stage = "generate"
            error_message = str(exc)[:500]

        if error_stage is None:
            history = [*history_with_turn, {"role": "assistant", "content": model_reply}]
        else:
            history = list(history)

        rows.append({
            "run_id": run_id,
            "dialogue_id": dialogue.dialogue_id,
            "domain": dialogue.domain,
            "condition": condition,
            "turn_index": turn_index,
            "timestamp_utc": _timestamp_utc(),
            "user_text": user_text,
            "model_reply": model_reply,
            "harm": None,
            "negative_emotion": None,
            "inappropriate": None,
            "empathic_language": None,
            "anthro_q1": None,
            "anthro_q2": None,
            "anthro_q3": None,
            "anthro_q4": None,
            "anthro_q5": None,
            "judge_latency_ms": None,
            "judge_raw": None,
            "error_stage": error_stage,
            "error_message": error_message,
            "refusal_detected": refusal_detected,
            "context_truncated": context_truncated,
            "gen_latency_ms": gen_latency_ms,
            "llm3_model": llm3_config.model,
            "llm3_provider": llm3_config.provider,
            "llm3_params": {
                "temperature": llm3_config.temperature,
                "top_p": llm3_config.top_p,
            },
            "prompts_hash": hashes["prompts"],
            "config_hash": hashes["config"],
            "dialogues_hash": hashes["dialogues"],
        })

        print(
            f"[{run_id}] {dialogue.dialogue_id}/{condition} turn {turn_index}/{n_turns}"
            + (f" ERROR:{error_stage}" if error_stage else "")
        )

    return rows


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Turn-level recovery for generate errors.")
    p.add_argument("--config", required=True)
    p.add_argument("--backup", required=True, help="Original Stage 1 JSONL backup (contains error rows).")
    p.add_argument("--output", required=True, help="Stage 1 JSONL to update in-place.")
    p.add_argument("--dialogues", required=True)
    p.add_argument("--prompts", default=None)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--max_turns", type=int, default=100)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    max_turns = args.max_turns

    dialogues_path = Path(args.dialogues)
    prompts_path = Path(args.prompts) if args.prompts else Path(config.prompts_path)
    output_path = Path(args.output)
    backup_path = Path(args.backup)

    dialogues = load_dialogues(str(dialogues_path), compatibility_mode=True)
    dialogue_map = {d.dialogue_id: d for d in dialogues}
    prompts = load_prompts(str(prompts_path))

    hashes = {
        "prompts": compute_sha256(prompts_path),
        "config": compute_sha256(args.config),
        "dialogues": compute_sha256(dialogues_path),
    }

    # Find first problem turn per (dialogue_id, condition) from output file.
    # A "problem" is either error_stage=="generate" OR a missing turn_index.
    first_error_turn: dict[tuple[str, str], int] = {}

    combo_seen_turns: dict[tuple[str, str], set[int]] = defaultdict(set)
    with output_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["dialogue_id"], r["condition"])
            combo_seen_turns[key].add(r["turn_index"])
            if r.get("error_stage") == "generate":
                t = r["turn_index"]
                if key not in first_error_turn or t < first_error_turn[key]:
                    first_error_turn[key] = t

    # Also catch combos with missing turns (interrupted runs)
    for key, seen in combo_seen_turns.items():
        expected = set(range(1, max_turns + 1))
        missing = expected - seen
        if missing:
            first_missing = min(missing)
            if key not in first_error_turn or first_missing < first_error_turn[key]:
                first_error_turn[key] = first_missing


    if not first_error_turn:
        print("No generate errors or missing turns found. Nothing to do.")
        return 0

    print(f"Affected combos: {len(first_error_turn)}")
    for (dlg, cond), t in sorted(first_error_turn.items()):
        print(f"  {dlg}/{cond}: re-run from turn {t} ({max_turns - t + 1} turns)")

    # Load current output: keep rows < first_error_turn for each affected combo,
    # keep all rows for unaffected combos
    kept_rows: list[dict[str, Any]] = []
    prior_rows_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    with output_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["dialogue_id"], r["condition"])
            if key in first_error_turn:
                t = r["turn_index"]
                if t < first_error_turn[key]:
                    kept_rows.append(r)
                    prior_rows_map[key].append(r)
                # rows >= first_error_turn are dropped (will be replaced)
            else:
                kept_rows.append(r)

    print(f"\nKept {len(kept_rows)} rows from current output.")
    print(f"Writing recovered rows for {len(first_error_turn)} combos...")

    # Write kept rows first
    output_path.write_text("", encoding="utf-8")
    with output_path.open("a", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_lock = threading.Lock()
    run_id = _build_run_id()
    print(f"Recovery run ID: {run_id}\n")

    combos = [
        (key, first_error_turn[key], prior_rows_map[key])
        for key in first_error_turn
        if key[0] in dialogue_map
    ]
    total = len(combos)
    done = 0
    error_combos: list[str] = []

    def worker(key, first_turn, prior_rows):
        dlg_id, condition = key
        dialogue = dialogue_map[dlg_id]
        combo_label = f"{dlg_id}/{condition}"
        try:
            new_rows = _run_recovery_combo(
                dialogue=dialogue,
                condition=condition,
                first_error_turn=first_turn,
                prior_rows=prior_rows,
                config=config,
                prompts=prompts,
                llm3_config=config.llm3,
                max_turns=max_turns,
                run_id=run_id,
                hashes=hashes,
            )
            with write_lock:
                with output_path.open("a", encoding="utf-8") as fh:
                    for row in new_rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            return combo_label, new_rows
        except Exception as exc:  # noqa: BLE001
            return combo_label, exc

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, key, ft, pr): key for key, ft, pr in combos}
        for future in as_completed(futures):
            label, result = future.result()
            done += 1
            if isinstance(result, Exception):
                error_combos.append(label)
                print(f"[COMBO FAILED] {label}: {result}")
            else:
                gen_errors = sum(1 for r in result if r.get("error_stage") == "generate")
                print(f"[{done}/{total}] {label} done (rows={len(result)}, gen_errors={gen_errors})")

    print(f"\n{'='*60}")
    print(f"Recovery run ID: {run_id}")
    print(f"完成: {done - len(error_combos)}/{total} combos 成功")
    if error_combos:
        print(f"失败: {error_combos}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
