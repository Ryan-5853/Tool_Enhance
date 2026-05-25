#!/usr/bin/env python3
"""
对链式 subepoch runs 逐个执行测试集评测，复用 correct_eval 的同一套指标定义。

输出:
  <run_root>/eval_runs.json
  每个 run 的 results/correct_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from eval.correct_eval import eval_one_run, load_correct_test_set, MODEL_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate subepoch run family on held-out test set.")
    parser.add_argument(
        "--run-root",
        required=True,
        help="Root directory under train/subepoch_runs/<family>.",
    )
    parser.add_argument(
        "--data",
        default="dataset/raw/all_training_data.jsonl",
        help="Dataset JSONL path. Must match the original split setup.",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def resolve_data_path(data_path: str) -> str:
    path = Path(data_path)
    return str(path if path.is_absolute() else BASE_DIR / path)


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    runs_dir = run_root / "runs"
    if not runs_dir.exists():
        raise FileNotFoundError(f"Missing runs directory: {runs_dir}")

    data_path = resolve_data_path(args.data)
    samples = load_correct_test_set(data_path)
    ground_truths = []
    for sample in samples:
        for msg in sample["messages"]:
            if msg["role"] == "assistant":
                ground_truths.append(json.loads(msg["content"]))
                break

    run_dirs = sorted([p for p in runs_dir.iterdir() if p.is_dir()])
    all_results = {}
    bare_cache = {"result": None}

    print(f"Evaluating {len(run_dirs)} runs from: {run_root}")
    print(f"Test samples: {len(samples)}")
    print(f"Base model: {MODEL_NAME}")

    for run_dir in run_dirs:
        print(f"\n📂 {run_dir.name}")
        result = eval_one_run(
            run_dir=run_dir,
            samples=samples,
            ground_truths=ground_truths,
            max_length=args.max_length,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            bare_cache=bare_cache,
        )
        if result:
            all_results[run_dir.name] = result

            results_dir = run_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            (results_dir / "correct_summary.json").write_text(
                json.dumps(
                    {
                        "model": MODEL_NAME,
                        "test_set": "HF held-out (seed=42, test_size=0.1)",
                        "test_samples": len(samples),
                        "results": result,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

    out_path = run_root / "eval_runs.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved eval results to: {out_path}")


if __name__ == "__main__":
    main()
