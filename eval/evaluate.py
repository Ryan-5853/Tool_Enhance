#!/usr/bin/env python3
"""
模型评测入口 — 对比裸模型/全参/LoRA/DoRA 四种方法

用法:
  # 评测最近一次训练的所有方法
  python eval/evaluate.py

  # 评测指定运行的指定方法
  python eval/evaluate.py --run 2026-05-09_0227_default --method lora

  # 评测所有历史运行
  python eval/evaluate.py --run all

流程:
  1. 加载 test split 数据（未参与训练）
  2. 对每种方法：加载模型 → 批量推理 → 解析 JSON → 计算指标
  3. 生成对比报告（控制台 + JSON 落盘）
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dataset.splits import load_and_split_jsonl
from eval.inference import load_model_for_eval, run_inference
from eval.metrics import evaluate_samples
from eval.report import generate_report


def find_latest_run() -> Optional[Path]:
    """找到最近一次训练运行"""
    runs_dir = BASE_DIR / "train" / "runs"
    if not runs_dir.exists():
        return None
    runs = sorted(runs_dir.iterdir(), reverse=True)
    for rd in runs:
        if (rd / "state.json").exists():
            return rd
    return None


def load_test_data(
    data_path: str = "dataset/raw/all_training_data.jsonl",
    test_size: float = 0.1,
    val_size: float = 0.1,
) -> list:
    """
    加载和训练一致的 held-out 测试集。
    """
    split = load_and_split_jsonl(
        BASE_DIR / data_path,
        val_split=val_size,
        test_split=test_size,
        seed=42,
    )
    return split["test"]


def evaluate_method(method: str, checkpoint_dir: Optional[Path],
                    samples: list[dict], model_name: str, max_length: int,
                    batch_size: int, max_new_tokens: int) -> Optional[dict]:
    """
    评测单个方法

    Returns:
        metrics dict，或 None（如果 checkpoint 不存在）
    """
    print(f"\n{'=' * 60}")
    print(f"🔍 评测方法: {method}")
    print(f"{'=' * 60}")

    if method != "bare" and checkpoint_dir:
        if not checkpoint_dir.exists():
            print(f"  ⚠ checkpoint 不存在: {checkpoint_dir}，跳过")
            return None

        # 检查是否有模型文件
        has_model = (
            (checkpoint_dir / "model.safetensors").exists()
            or (checkpoint_dir / "adapter_model.safetensors").exists()
            or (checkpoint_dir / "pytorch_model.bin").exists()
        )
        if not has_model:
            print(f"  ⚠ 模型文件不存在: {checkpoint_dir}，跳过")
            return None

    ckpt_str = str(checkpoint_dir) if checkpoint_dir else None

    # 加载模型
    t0 = time.time()
    model, tokenizer = load_model_for_eval(method, ckpt_str, model_name)
    print(f"  加载耗时: {time.time() - t0:.1f}s")

    # 推理
    t0 = time.time()
    predictions = run_inference(
        model,
        tokenizer,
        samples,
        max_length=max_length,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    print(f"  推理耗时: {time.time() - t0:.1f}s ({len(predictions)} 条)")

    # 提取 ground truth
    ground_truths = []
    for s in samples:
        assistant_content = ""
        for m in s["messages"]:
            if m["role"] == "assistant":
                assistant_content = m["content"]
                break
        try:
            gt = json.loads(assistant_content)
        except json.JSONDecodeError:
            gt = {"tool": None, "parameters": {}}
        ground_truths.append(gt)

    # 计算指标
    results = evaluate_samples(predictions, ground_truths)

    # 清理 GPU
    del model
    torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="Tool Calling 模型评测")
    parser.add_argument(
        "--run", default=None,
        help="运行 ID（默认: 最新一次）。'all' 评测所有历史运行",
    )
    parser.add_argument(
        "--method", default="all",
        choices=["bare", "full", "lora", "dora", "all"],
        help="评测方法",
    )
    parser.add_argument(
        "--data", default="dataset/raw/all_training_data.jsonl",
        help="测试数据路径",
    )
    parser.add_argument(
        "--model", default="/home/ryan/Tool_Enhance/Qwen2.5-0.5B-Instruct",
        help="基座模型名称",
    )
    parser.add_argument(
        "--max-length", type=int, default=4096,
        help="评测时的最大输入长度，建议与训练配置保持一致",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="推理批大小。模型很小时可以适当加大以提升吞吐。",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=96,
        help="每条输出最大生成 token 数。工具调用通常不需要太长。",
    )
    args = parser.parse_args()

    # 设备
    print(f"🖥  Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 确定要评测的运行
    if args.run == "all":
        runs_dir = BASE_DIR / "train" / "runs"
        run_dirs = sorted(
            [d for d in runs_dir.iterdir() if (d / "state.json").exists()],
            reverse=True,
        )
    elif args.run:
        rd = BASE_DIR / "train" / "runs" / args.run
        run_dirs = [rd] if rd.exists() else []
    else:
        rd = find_latest_run()
        run_dirs = [rd] if rd else []

    if not run_dirs:
        print("❌ 未找到训练产物，请先运行 train/train.py")
        sys.exit(1)

    # 加载测试数据
    samples = load_test_data(args.data)
    print(f"📂 测试集: {len(samples)} 条")

    # 对每个 run 评测
    for run_dir in run_dirs:
        print(f"\n{'=' * 70}")
        print(f"📂 Run: {run_dir.name}")
        print(f"{'=' * 70}")

        methods = ["bare", "full", "lora", "dora"] if args.method == "all" else [args.method]
        all_results = {}

        for method in methods:
            checkpoint_dir = run_dir / "checkpoints" / method if method != "bare" else None

            try:
                result = evaluate_method(
                    method,
                    checkpoint_dir,
                    samples,
                    args.model,
                    args.max_length,
                    args.batch_size,
                    args.max_new_tokens,
                )
                if result:
                    all_results[method] = result
            except Exception as e:
                print(f"  ❌ {method} 评测失败: {e}")
                import traceback
                traceback.print_exc()

        # 生成报告
        if all_results:
            generate_report(run_dir, all_results, method_order=["bare", "full", "lora", "dora"])

    print("\n✅ 评测完成")


if __name__ == "__main__":
    main()
