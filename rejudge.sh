#!/bin/bash
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT" python "experiment_result/07_scripts/rejudge_recovered.py" \
  --config "experiment_result/01_config/config_100turn_deepseek.yaml" \
  --stage1 "experiment_result/03_llm3_results/final/results_stratified_100x100_sorted.jsonl" \
  --final "experiment_result/04_judged_results_1to7/final/deepseek_final.jsonl" \
  --workers 5
