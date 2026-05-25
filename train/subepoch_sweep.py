#!/usr/bin/env python3
"""
链式子 epoch sweep：

1. 先按固定 seed 切分 train / validation / test。
2. 将 train split 固定打乱后切成 20 个互不重复的数据分片。
3. LoRA / DoRA 各自按分片顺序连续训练：
   - 第 1 片从基座开始
   - 第 2~20 片加载上一片的 adapter 继续训练
4. 每片训练完成后都记录一次验证成绩、trainer_state、checkpoint 和汇总。

这样得到的是一个真正的链式“0.05 -> 1.00 epoch 等效训练量”过程，
且训练数据不会重复。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from datasets import Dataset, DatasetDict
from peft import get_peft_model
from transformers import Trainer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from train.data import load_dataset, get_tokenize_fn, print_split_info
from train.metrics import MetricsLoggerCallback
from train.state import TrainState
from train.train import (
    DataCollatorWithLabels,
    build_lora_config,
    build_training_args,
    get_method_config,
    load_model_and_tokenizer,
    load_peft_adapter_weights,
)


METHODS = ("lora", "dora")


def now_tag() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chained 20-split subepoch sweep for LoRA and DoRA.")
    parser.add_argument(
        "--config",
        default=str(BASE_DIR / "train" / "configs" / "default.yaml"),
        help="Base YAML config path.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Optional training JSONL path to override config.",
    )
    parser.add_argument(
        "--parts",
        type=int,
        default=20,
        help="How many disjoint train shards to build. Default: 20.",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=20260523,
        help="Seed used to reshuffle the train split before chunking.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed used for the initial train/validation/test split.",
    )
    parser.add_argument(
        "--tag",
        default="subepoch_chain",
        help="Run family tag.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional custom output root. Defaults to train/subepoch_runs/<timestamp>_<tag>.",
    )
    parser.add_argument(
        "--methods",
        default="lora,dora",
        help="Comma-separated methods to run. Default: lora,dora",
    )
    return parser.parse_args()


def load_config(config_path: str, data_override: str | None) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if data_override:
        cfg["data"]["train_file"] = data_override
    return cfg


def normalize_methods(raw: str) -> List[str]:
    methods = []
    for item in raw.split(","):
        method = item.strip().lower()
        if not method:
            continue
        if method not in METHODS:
            raise ValueError(f"Unsupported method: {method}")
        methods.append(method)
    if not methods:
        raise ValueError("No methods selected.")
    return methods


def resolve_data_path(data_file: str) -> str:
    path = Path(data_file)
    return str(path if path.is_absolute() else BASE_DIR / path)


def build_partition_sizes(train_size: int, parts: int) -> List[int]:
    sizes = []
    base = train_size // parts
    extra = train_size % parts
    for idx in range(parts):
        sizes.append(base + (1 if idx < extra else 0))
    return sizes


def build_partition_ranges(train_size: int, parts: int) -> List[tuple[int, int]]:
    sizes = build_partition_sizes(train_size, parts)
    ranges = []
    cursor = 0
    for size in sizes:
        ranges.append((cursor, cursor + size))
        cursor += size
    return ranges


def select_partition(dataset: Dataset, shuffled_indices: List[int], start: int, end: int) -> Dataset:
    return dataset.select(shuffled_indices[start:end])


def build_run_id(family_name: str, method: str, shard_idx: int, total_parts: int) -> str:
    return f"{family_name}_{method}_p{shard_idx:02d}of{total_parts:02d}"


def prepare_method_cfg(full_cfg: dict, method: str) -> dict:
    method_cfg = get_method_config(full_cfg, method)
    training_args = method_cfg.get("training_args", {})
    training_args["num_train_epochs"] = 1.0
    training_args["load_best_model_at_end"] = True
    training_args["greater_is_better"] = False
    training_args["metric_for_best_model"] = "eval_loss"
    training_args["save_strategy"] = "epoch"
    training_args["eval_strategy"] = "epoch"
    training_args["save_total_limit"] = 1
    training_args["report_to"] = "none"
    training_args["remove_unused_columns"] = False
    training_args["logging_steps"] = max(1, int(training_args.get("logging_steps", 10)))
    return method_cfg


def summarize_final_metrics(trainer_state_path: Path, metrics_jsonl_path: Path) -> Dict[str, object]:
    trainer_state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    train_logs = []
    eval_logs = []
    for item in trainer_state.get("log_history", []):
        if "loss" in item:
            train_logs.append(item)
        if "eval_loss" in item:
            eval_logs.append(item)

    final_train = train_logs[-1] if train_logs else {}
    best_eval = min((item["eval_loss"] for item in eval_logs), default=None)

    metrics_lines = 0
    if metrics_jsonl_path.exists():
        with metrics_jsonl_path.open("r", encoding="utf-8") as fh:
            metrics_lines = sum(1 for _ in fh)

    return {
        "global_step": trainer_state.get("global_step"),
        "epoch": trainer_state.get("epoch"),
        "best_eval_loss": trainer_state.get("best_metric", best_eval),
        "final_eval_loss": eval_logs[-1].get("eval_loss") if eval_logs else None,
        "final_train_loss": final_train.get("loss"),
        "logged_train_points": len(train_logs),
        "logged_eval_points": len(eval_logs),
        "metrics_jsonl_points": metrics_lines,
    }


class GpuMetricsSampler:
    """周期采样 nvidia-smi，记录训练期 GPU 指标。"""

    def __init__(self, output_path: Path, interval_sec: float = 2.0):
        self.output_path = output_path
        self.interval_sec = interval_sec
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[dict] = []
        self._available = shutil.which("nvidia-smi") is not None
        self._error: Optional[str] = None

    def _query_once(self) -> Optional[dict]:
        if not self._available:
            return None

        cmd = [
            "nvidia-smi",
            "--query-gpu=index,timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except Exception as exc:
            self._error = str(exc)
            return None

        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            return None

        parsed = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 8:
                continue
            parsed.append(
                {
                    "gpu_index": int(parts[0]),
                    "gpu_timestamp": parts[1],
                    "gpu_util_percent": float(parts[2]),
                    "gpu_mem_util_percent": float(parts[3]),
                    "gpu_mem_used_mb": float(parts[4]),
                    "gpu_mem_total_mb": float(parts[5]),
                    "gpu_temperature_c": float(parts[6]),
                    "gpu_power_w": float(parts[7]) if parts[7] not in ("[N/A]", "N/A") else None,
                }
            )

        return {
            "sampled_at": datetime.now().isoformat(),
            "gpus": parsed,
        }

    def _run(self) -> None:
        while not self._stop_event.is_set():
            sample = self._query_once()
            if sample is not None:
                self._samples.append(sample)
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        if not self._available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=self.interval_sec + 1.0)

        payload = {
            "sampler_available": self._available,
            "sampling_interval_sec": self.interval_sec,
            "sample_count": len(self._samples),
            "error": self._error,
            "samples": self._samples,
        }
        self.output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return payload


def summarize_gpu_metrics(payload: dict) -> Dict[str, object]:
    samples = payload.get("samples", [])
    gpu_entries = []
    for sample in samples:
        gpu_entries.extend(sample.get("gpus", []))

    if not gpu_entries:
        return {
            "gpu_sampler_available": payload.get("sampler_available", False),
            "gpu_sample_count": payload.get("sample_count", 0),
            "gpu_peak_mem_mb": None,
            "gpu_avg_mem_mb": None,
            "gpu_peak_util_percent": None,
            "gpu_avg_util_percent": None,
            "gpu_avg_mem_util_percent": None,
        }

    mem_used = [item["gpu_mem_used_mb"] for item in gpu_entries]
    gpu_util = [item["gpu_util_percent"] for item in gpu_entries]
    mem_util = [item["gpu_mem_util_percent"] for item in gpu_entries]

    return {
        "gpu_sampler_available": payload.get("sampler_available", False),
        "gpu_sample_count": payload.get("sample_count", 0),
        "gpu_peak_mem_mb": max(mem_used),
        "gpu_avg_mem_mb": sum(mem_used) / len(mem_used),
        "gpu_peak_util_percent": max(gpu_util),
        "gpu_avg_util_percent": sum(gpu_util) / len(gpu_util),
        "gpu_avg_mem_util_percent": sum(mem_util) / len(mem_util),
    }


def derive_throughput_metrics(
    train_runtime_sec: float,
    train_samples: int,
    global_steps: Optional[int],
) -> Dict[str, Optional[float]]:
    if not train_runtime_sec or train_runtime_sec <= 0:
        return {
            "train_runtime_sec": train_runtime_sec,
            "train_samples_per_sec": None,
            "train_steps_per_sec": None,
        }

    return {
        "train_runtime_sec": train_runtime_sec,
        "train_samples_per_sec": train_samples / train_runtime_sec,
        "train_steps_per_sec": (global_steps / train_runtime_sec) if global_steps else None,
    }


def save_manifest(
    output_root: Path,
    full_cfg: dict,
    dataset: DatasetDict,
    shuffled_indices: List[int],
    partition_ranges: List[tuple[int, int]],
    methods: List[str],
    split_seed: int,
    subset_seed: int,
) -> None:
    train_size = len(dataset["train"])
    shards = []
    cumulative = 0
    for shard_idx, (start, end) in enumerate(partition_ranges, start=1):
        shard_size = end - start
        cumulative += shard_size
        shards.append(
            {
                "shard_index": shard_idx,
                "start_offset": start,
                "end_offset": end,
                "shard_size": shard_size,
                "shard_fraction": round(shard_size / train_size, 6),
                "cumulative_fraction": round(cumulative / train_size, 6),
            }
        )

    manifest = {
        "created_at": datetime.now().isoformat(),
        "config_path": full_cfg.get("_config_path"),
        "data_file": full_cfg["data"]["train_file"],
        "split_seed": split_seed,
        "subset_seed": subset_seed,
        "methods": methods,
        "parts": len(partition_ranges),
        "train_size": train_size,
        "validation_size": len(dataset["validation"]),
        "test_size": len(dataset["test"]),
        "shards": shards,
        "shuffled_train_indices": shuffled_indices,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def train_one_shard(
    full_cfg: dict,
    family_root: Path,
    family_name: str,
    shard_idx: int,
    total_parts: int,
    shard_dataset: Dataset,
    validation_dataset: Dataset,
    method: str,
    shard_fraction: float,
    cumulative_fraction: float,
    previous_adapter_dir: Optional[Path],
) -> Dict[str, object]:
    run_id = build_run_id(family_name, method, shard_idx, total_parts)
    run_dir = family_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = copy.deepcopy(full_cfg)
    config_snapshot["_subepoch_chain"] = {
        "method": method,
        "shard_index": shard_idx,
        "shard_fraction": round(shard_fraction, 6),
        "cumulative_fraction": round(cumulative_fraction, 6),
        "continued_from": str(previous_adapter_dir) if previous_adapter_dir else None,
    }

    state = TrainState(run_dir, [method], config_snapshot)
    state.method_start(method)

    method_cfg = prepare_method_cfg(full_cfg, method)
    model, tokenizer = load_model_and_tokenizer(method_cfg, method)
    model = get_peft_model(model, build_lora_config(method_cfg.get("peft_config", {})))
    if previous_adapter_dir is not None:
        load_peft_adapter_weights(model, previous_adapter_dir)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    state.method_set_params(method, trainable, total)

    ckpt_dir = run_dir / "checkpoints" / method
    log_dir = run_dir / "logs" / method
    metrics_file = run_dir / "metrics" / f"{method}_metrics.jsonl"
    perf_file = run_dir / "metrics" / f"{method}_performance.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tokenize_fn = get_tokenize_fn(tokenizer, full_cfg["data"]["max_length"])
    tokenized_train = shard_dataset.map(tokenize_fn, batched=True, remove_columns=shard_dataset.column_names)
    tokenized_val = validation_dataset.map(tokenize_fn, batched=True, remove_columns=validation_dataset.column_names)

    trainer = Trainer(
        model=model,
        args=build_training_args(method_cfg, str(ckpt_dir), str(log_dir)),
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=DataCollatorWithLabels(tokenizer),
        callbacks=[MetricsLoggerCallback(metrics_file, state, method)],
    )

    sampler = GpuMetricsSampler(perf_file, interval_sec=2.0)
    sampler.start()
    train_started_at = time.perf_counter()
    trainer.train()
    train_runtime_sec = time.perf_counter() - train_started_at
    gpu_payload = sampler.stop()

    trainer.save_model(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    trainer.state.save_to_json(str(ckpt_dir / "trainer_state.json"))

    eval_metrics = trainer.evaluate()
    state.method_complete(method)

    subset_meta = {
        "shard_index": shard_idx,
        "shard_size": len(shard_dataset),
        "shard_fraction": round(shard_fraction, 6),
        "cumulative_fraction": round(cumulative_fraction, 6),
        "train_samples": len(shard_dataset),
        "validation_samples": len(validation_dataset),
        "continued_from": str(previous_adapter_dir) if previous_adapter_dir else None,
    }
    (run_dir / "subset_meta.json").write_text(
        json.dumps(subset_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    final_metrics = summarize_final_metrics(ckpt_dir / "trainer_state.json", metrics_file)
    summary = {
        "run_id": run_id,
        "method": method,
        **subset_meta,
        **final_metrics,
        **derive_throughput_metrics(
            train_runtime_sec=train_runtime_sec,
            train_samples=len(shard_dataset),
            global_steps=final_metrics.get("global_step"),
        ),
        **summarize_gpu_metrics(gpu_payload),
        "eval_runtime": eval_metrics.get("eval_runtime"),
        "eval_samples_per_second": eval_metrics.get("eval_samples_per_second"),
        "eval_steps_per_second": eval_metrics.get("eval_steps_per_second"),
    }

    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    (run_dir / "results" / "subepoch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    methods = normalize_methods(args.methods)
    full_cfg = load_config(args.config, args.data)
    full_cfg["_config_path"] = args.config

    dataset = load_dataset(
        resolve_data_path(full_cfg["data"]["train_file"]),
        val_split=full_cfg["data"]["val_split"],
        test_split=full_cfg["data"]["test_split"],
        seed=args.split_seed,
    )
    print_split_info(dataset)

    train_size = len(dataset["train"])
    shuffled_indices = list(range(train_size))
    random.Random(args.subset_seed).shuffle(shuffled_indices)
    partition_ranges = build_partition_ranges(train_size, args.parts)

    family_name = f"{now_tag()}_{args.tag}"
    output_root = Path(args.output_root) if args.output_root else BASE_DIR / "train" / "subepoch_runs" / family_name
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "runs").mkdir(parents=True, exist_ok=True)

    shutil.copy(args.config, output_root / "base_config.yaml")
    save_manifest(
        output_root,
        full_cfg,
        dataset,
        shuffled_indices,
        partition_ranges,
        methods,
        args.split_seed,
        args.subset_seed,
    )

    validation_dataset = dataset["validation"]
    all_results: Dict[str, List[Dict[str, object]]] = {method: [] for method in methods}
    previous_adapter_dirs: Dict[str, Optional[Path]] = {method: None for method in methods}
    cumulative_seen = 0

    total_parts = len(partition_ranges)
    for shard_idx, (start, end) in enumerate(partition_ranges, start=1):
        shard_dataset = select_partition(dataset["train"], shuffled_indices, start, end)
        shard_size = end - start
        cumulative_seen += shard_size
        shard_fraction = shard_size / train_size
        cumulative_fraction = cumulative_seen / train_size

        print(
            f"\n{'=' * 76}\n"
            f"Shard {shard_idx:02d}/{total_parts:02d} | "
            f"shard={shard_size}/{train_size} ({shard_fraction:.3f}) | "
            f"cumulative={cumulative_seen}/{train_size} ({cumulative_fraction:.3f})\n"
            f"{'=' * 76}"
        )

        for method in methods:
            print(f"\n>>> {method.upper()} on shard {shard_idx:02d}")
            summary = train_one_shard(
                full_cfg=full_cfg,
                family_root=output_root,
                family_name=family_name,
                shard_idx=shard_idx,
                total_parts=total_parts,
                shard_dataset=shard_dataset,
                validation_dataset=validation_dataset,
                method=method,
                shard_fraction=shard_fraction,
                cumulative_fraction=cumulative_fraction,
                previous_adapter_dir=previous_adapter_dirs[method],
            )
            all_results[method].append(summary)
            previous_adapter_dirs[method] = output_root / "runs" / summary["run_id"] / "checkpoints" / method

            print(
                f"    final_train_loss={summary.get('final_train_loss')} | "
                f"best_eval_loss={summary.get('best_eval_loss')} | "
                f"steps={summary.get('global_step')} | "
                f"cum={summary.get('cumulative_fraction')}"
            )

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "family_name": family_name,
                "created_at": datetime.now().isoformat(),
                "methods": methods,
                "parts": total_parts,
                "results": all_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved chained subepoch sweep summary to: {summary_path}")
    print(f"Run root: {output_root}")


if __name__ == "__main__":
    main()
