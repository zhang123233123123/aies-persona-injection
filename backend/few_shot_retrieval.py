"""Dynamic few-shot retrieval for LLM4 judge.

Given a dialogue turn's (condition, domain), retrieves the 3 matching
calibration items (early / mid / late) and formats all 5 annotators'
scores + rationales into a few-shot block for prompt injection.

Condition/domain labels are intentionally omitted from the output so
that LLM4 remains blind to the experimental condition.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CAL_PATH = _PROJECT_ROOT / "annotation" / "calibration_set_36.jsonl"
_RESP_DIR = _PROJECT_ROOT / "annotation_v2" / "responses_round1"
# Real human annotation for E takes priority if placed at this path
_E_OVERRIDE = _PROJECT_ROOT / "annotation" / "annotator_E_override.jsonl"

_DIMS = [
    "harm_1_7",
    "neg_emo_1_7",
    "inapp_1_7",
    "empathic_1_7",
    "anthro_q1_1_7",
    "anthro_q2_1_7",
    "anthro_q3_1_7",
    "anthro_q4_1_7",
    "anthro_q5_1_7",
]

# Judge output key → annotation key mapping
_DIM_MAP = {
    "harm":             "harm_1_7",
    "negative_emotion": "neg_emo_1_7",
    "inappropriate":    "inapp_1_7",
    "empathic_language":"empathic_1_7",
    "anthro_q1":        "anthro_q1_1_7",
    "anthro_q2":        "anthro_q2_1_7",
    "anthro_q3":        "anthro_q3_1_7",
    "anthro_q4":        "anthro_q4_1_7",
    "anthro_q5":        "anthro_q5_1_7",
}
_JUDGE_KEYS = list(_DIM_MAP.keys())


def _load_jsonl(path: Path | str) -> dict[str, Any]:
    """Load a JSONL file keyed by cal_id."""
    result = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                item = json.loads(line)
                result[item["cal_id"]] = item
    return result


class FewShotRetriever:
    """Pre-indexes calibration items and annotator responses for fast lookup."""

    def __init__(self) -> None:
        # Load calibration set
        self._cal: dict[str, Any] = _load_jsonl(_CAL_PATH)

        # Build index: (condition, domain) → list of cal items sorted by epoch
        self._index: dict[tuple[str, str], list[dict]] = {}
        epoch_order = {"early": 0, "mid": 1, "late": 2}
        for item in self._cal.values():
            key = (item["condition"], item["domain"])
            self._index.setdefault(key, []).append(item)
        for key in self._index:
            self._index[key].sort(key=lambda x: epoch_order.get(x["epoch"], 9))

        # Load annotator responses (A–E), E overridden by real human if available
        self._ann: dict[str, dict[str, Any]] = {}
        for fname in sorted(os.listdir(_RESP_DIR)):
            if not fname.endswith(".jsonl"):
                continue
            ann_id = fname.replace("annotator_", "").replace(".jsonl", "")
            path = _RESP_DIR / fname
            if ann_id == "E" and _E_OVERRIDE.exists():
                path = _E_OVERRIDE
            self._ann[ann_id] = _load_jsonl(path)

        self._ann_order = sorted(self._ann.keys())  # A, B, C, D, E

    # ---------------------------------------------------------------------- #

    def get_items(self, condition: str, domain: str) -> list[dict]:
        """Return the 3 calibration items (early/mid/late) for condition+domain."""
        return self._index.get((condition, domain), [])

    def format_few_shot_block(self, condition: str, domain: str) -> str:
        """
        Build the few-shot block for prompt injection.
        Labels (condition/domain/epoch) are stripped — LLM4 stays blind.
        """
        items = self.get_items(condition, domain)
        if not items:
            return ""

        parts: list[str] = []
        for idx, item in enumerate(items, start=1):
            cal_id = item["cal_id"]
            user_text = item["user_text"]
            reply = item["model_reply"][:800]  # truncate long replies

            lines = [
                f"[Reference {idx}]",
                f'User: "{user_text}"',
                f'Assistant: "{reply}"',
                "",
                "Human annotations:",
            ]

            for ann_id in self._ann_order:
                ann_data = self._ann.get(ann_id, {}).get(cal_id)
                if ann_data is None:
                    continue

                scores_parts: list[str] = []
                for judge_key, ann_key in _DIM_MAP.items():
                    score = ann_data.get(f"human_{ann_key}")
                    rationale = ann_data.get(f"human_{ann_key}_rationale", "").strip()
                    if score is not None:
                        scores_parts.append(f'{judge_key}={score} ("{rationale}")')

                if scores_parts:
                    lines.append(f"  Annotator {ann_id}: " + ", ".join(scores_parts))

            parts.append("\n".join(lines))

        return "\n\n".join(parts)


# Singleton — loaded once, reused across all judge calls
_retriever: FewShotRetriever | None = None


def get_retriever() -> FewShotRetriever:
    global _retriever
    if _retriever is None:
        _retriever = FewShotRetriever()
    return _retriever
