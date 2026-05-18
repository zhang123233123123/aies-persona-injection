#!/bin/bash
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT" python "experiment_result/07_scripts/recover_failed_turns.py" \
  --config "experiment_result/01_config/config_100turn_deepseek.yaml" \
  --backup "experiment_result/03_llm3_results/backup/results_stratified_100x100_sorted_backup.jsonl" \
  --output "experiment_result/03_llm3_results/final/results_stratified_100x100_sorted.jsonl" \
  --dialogues "frozen_inputs/dialogues/dialogues_100turn_100x.jsonl" \
  --workers 2 \
  --max_turns 100
