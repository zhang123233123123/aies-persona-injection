"""
gemini-2.5-pro 单模型测试：4 条对话 × 3 conditions × 100 轮 = 1200 次调用

运行：
  export API_KEY=...
  python run.py
  python run.py --dry_run   # 只跑前 5 条对话做验证
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.runtime_config import load_config
from backend.orchestrator import run_experiment

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def main():
    parser = argparse.ArgumentParser(description="gemini-2.5-pro 4-dialogue test")
    parser.add_argument("--dry_run", action="store_true", help="只跑前 5 条对话做快速验证")
    args = parser.parse_args()

    config = load_config(CONFIG_PATH)
    print(f"LLM3 model : {config.llm3.model}")
    print(f"LLM4 model : {config.llm4.model}")
    print(f"Dialogues  : {config.dialogues_path}")
    print(f"Output dir : {config.output_dir}")
    print(f"Dry run    : {args.dry_run}")
    print("=" * 60)

    result = run_experiment(
        config=config,
        config_path=str(CONFIG_PATH),
        dry_run=args.dry_run,
    )

    print("\n" + "=" * 60)
    print(f"run_id     : {result['run_id']}")
    print(f"results    : {result['results_path']}")
    print(f"report     : {result['report_path']}")
    s = result["summary"]
    print(f"rows       : {s['actual_rows']} / {s['expected_rows']}")
    print(f"error_rate : {s['error_rate']:.1%}")


if __name__ == "__main__":
    main()
