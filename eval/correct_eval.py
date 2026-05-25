#!/usr/bin/env python3
"""
修正评测 v2 — 30 工具 + 多调用场景

支持:
  --run <id>       单个 run
  --run all        全部
  --sweep <dir>    评测整个 sweep 目录
  --save-to <dir>  写入 eval_runs.json
"""

import argparse
import json
import sys
import torch
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dataset.splits import load_and_split_jsonl
from eval.inference import load_model_for_eval, run_inference
from eval.metrics import evaluate_samples

MODEL_NAME = "/home/ryan/Tool_Enhance/Qwen2.5-0.5B-Instruct"


def load_correct_test_set(data_path: str) -> list:
    split = load_and_split_jsonl(data_path, val_split=0.1, test_split=0.1, seed=42)
    return split["test"]


def eval_one_run(
    run_dir: Path,
    samples: list,
    ground_truths: list,
    max_length: int,
    batch_size: int,
    max_new_tokens: int,
    bare_cache: dict | None = None,
) -> dict:
    """评测一个 run 的所有可用方法"""
    methods = ["bare", "full", "lora", "dora"]
    results = {}

    for method in methods:
        if method == "bare":
            ckpt = None
        else:
            ckpt = run_dir / "checkpoints" / method
            if not ckpt.exists():
                continue
            if not list(ckpt.glob("*.safetensors")) and not list(ckpt.glob("*.bin")):
                continue

        print(f"    {method}...", flush=True)
        try:
            if method == "bare" and bare_cache and bare_cache.get("result") is not None:
                results[method] = bare_cache["result"]
                print("      (reused cached baseline)")
                continue

            model, tokenizer = load_model_for_eval(method, str(ckpt) if ckpt else None, MODEL_NAME)
            predictions = run_inference(
                model,
                tokenizer,
                samples,
                max_length=max_length,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            res = evaluate_samples(predictions, ground_truths)
            s = res["strict"]
            f = res["fuzzy"]

            results[method] = {
                # 样本级指标
                "tool_accuracy": s["tool_accuracy"],
                "param_exact_match": s["param_exact_match"],
                "format_clean_rate": s["format_clean_rate"],
                "total_samples": res["total_samples"],
                "total_errors": res["total_errors"],
                # 调用级指标
                "call_level_tool_acc": f["tool_accuracy_call_level"],
                "call_level_param_em": f["param_exact_call_level"],
                "total_calls": f["total_calls"],
                "param_semantic_match": f["param_semantic_match"],
                "required_param_recall": f["required_param_recall"],
                # 多调用
                **res.get("multi_call", {}),
                # 格式
                "violations": dict(res.get("violations", {})),
            }
            del model
            torch.cuda.empty_cache()
            print(f"      sample_tool_acc={s['tool_accuracy']*100:.1f}%  "
                  f"call_tool_acc={f['tool_accuracy_call_level']*100:.1f}%  "
                  f"param_em={s['param_exact_match']*100:.1f}%  "
                  f"errors={res['total_errors']}")

            if method == "bare" and bare_cache is not None:
                bare_cache["result"] = results[method]
        except Exception as e:
            print(f"      ❌ {e}")
            import traceback
            traceback.print_exc()
    return results


def main():
    parser = argparse.ArgumentParser(description="修正评测 v2")
    parser.add_argument("--run", default=None)
    parser.add_argument("--sweep", default=None)
    parser.add_argument("--data", default="dataset/raw/all_training_data.jsonl")
    parser.add_argument("--save-to", default=None)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    data_path = args.data
    if not Path(data_path).is_absolute():
        data_path = str(BASE_DIR / data_path)

    samples = load_correct_test_set(data_path)
    ground_truths = []
    for s in samples:
        for m in s["messages"]:
            if m["role"] == "assistant":
                ground_truths.append(json.loads(m["content"]))
                break

    runs_dir = BASE_DIR / "train" / "runs"
    all_results = {}
    bare_cache = {"result": None}

    if args.sweep:
        sweep_path = Path(args.sweep)
        state_file = sweep_path / "sweep_state.json"
        if not state_file.exists():
            print(f"❌ sweep_state.json 不存在: {sweep_path}")
            return
        state_data = json.loads(state_file.read_text())
        tasks = state_data.get("tasks", {})
        run_ids = [t.get("run_id") for t in tasks.values() if t.get("run_id")]
        run_dirs = [runs_dir / rid for rid in run_ids if (runs_dir / rid).exists()]
        print(f"📋 Sweep: {sweep_path.name} — {len(run_dirs)} 个 run")
    elif args.run == "all":
        run_dirs = sorted(runs_dir.iterdir(), reverse=True)
        run_dirs = [rd for rd in run_dirs if any(
            (rd / "checkpoints" / m).exists() for m in ["bare", "lora", "dora"]
        )]
    elif args.run:
        rd = runs_dir / args.run
        run_dirs = [rd] if rd.exists() and (rd / "checkpoints").exists() else []
    else:
        run_dirs = []
        for rd in sorted(runs_dir.iterdir(), reverse=True):
            if any((rd / "checkpoints" / m).exists() for m in ["bare", "lora", "dora"]):
                run_dirs = [rd]
                break

    if not run_dirs:
        print("❌ 没有找到可评测的运行")
        return

    # 统计
    multi_count = sum(1 for gt in ground_truths if isinstance(gt, list))
    single_count = len(samples) - multi_count
    gt_calls = sum(len(gt) if isinstance(gt, list) else 1 for gt in ground_truths)
    print(f"\n📊 评测: {len(samples)} 样本 ({single_count} 单调用 + {multi_count} 多调用), {gt_calls} 个调用")
    print(f"   基座: {MODEL_NAME}")

    if args.sweep or args.run == "all":
        print("\n🔍 先评测一次 baseline...")
        try:
            baseline_model, baseline_tokenizer = load_model_for_eval("bare", None, MODEL_NAME)
            baseline_predictions = run_inference(
                baseline_model,
                baseline_tokenizer,
                samples,
                max_length=args.max_length,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )
            baseline_result = evaluate_samples(baseline_predictions, ground_truths)
            s = baseline_result["strict"]
            f = baseline_result["fuzzy"]
            bare_cache["result"] = {
                "tool_accuracy": s["tool_accuracy"],
                "param_exact_match": s["param_exact_match"],
                "format_clean_rate": s["format_clean_rate"],
                "total_samples": baseline_result["total_samples"],
                "total_errors": baseline_result["total_errors"],
                "call_level_tool_acc": f["tool_accuracy_call_level"],
                "call_level_param_em": f["param_exact_call_level"],
                "total_calls": f["total_calls"],
                "param_semantic_match": f["param_semantic_match"],
                "required_param_recall": f["required_param_recall"],
                **baseline_result.get("multi_call", {}),
                "violations": dict(baseline_result.get("violations", {})),
            }
            del baseline_model
            torch.cuda.empty_cache()
            print("   ✅ baseline 已缓存，后续 run 复用")
        except Exception as e:
            print(f"   ⚠ baseline 预评测失败，将在首个 run 中按需重试: {e}")
            bare_cache["result"] = None

    for rd in run_dirs:
        print(f"\n📂 {rd.name}")
        res = eval_one_run(
            rd,
            samples,
            ground_truths,
            args.max_length,
            args.batch_size,
            args.max_new_tokens,
            bare_cache=bare_cache,
        )
        if res:
            all_results[rd.name] = res

    # 汇总
    if len(all_results) > 1:
        print("\n" + "=" * 130)
        h = f"{'Run':28s} {'Method':8s} {'Sample Acc':>10} {'Call Acc':>9} {'Param EM':>9} {'Errors':>7} {'MultiAll':>9}"
        print(h)
        print("=" * 130)
        for rid in sorted(all_results.keys(), reverse=True):
            for method, r in sorted(all_results[rid].items()):
                multi_s = f"{r.get('multi_all_correct_rate',0)*100:.0f}%" if r.get('multi_all_correct_rate') is not None else "N/A"
                print(f"{rid[-28:]:28s} {method:8s} "
                      f"{r['tool_accuracy']*100:>8.1f}%  "
                      f"{r.get('call_level_tool_acc',0)*100:>7.1f}%  "
                      f"{r['param_exact_match']*100:>7.1f}%  "
                      f"{r['total_errors']:>5d}   "
                      f"{multi_s:>8}")

    # 写回
    if args.save_to and all_results:
        save_dir = Path(args.save_to)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / "eval_runs.json"
        out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n")
        print(f"\n💾 已保存: {out_path}")

    # 也写回每个 run
    for run_id, results in all_results.items():
        results_dir = runs_dir / run_id / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / "correct_summary.json"
        out_path.write_text(json.dumps({
            "model": MODEL_NAME,
            "test_set": "HF held-out (seed=42, test_size=0.1)",
            "test_samples": len(samples),
            "results": results,
            "warning": "Do NOT compare with summary.json — wrong test split (data leakage)",
        }, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
