#!/usr/bin/env python3
"""
全参数微调链式 sweep。

设计目标:
1. 复用现有 train/validation/test 切分方式，保证和 LoRA/DoRA subepoch 结果可比。
2. 0.05 -> 1.00 epoch 阶段沿用 20 个互斥 train shard，每个 shard 训练 1 个局部 epoch。
3. 大于 1 epoch 后按累计真实 epoch 训练到 3/5/7/10，且每段只训练增量 epoch。
4. 每个里程碑单独保存 run、checkpoint、trainer_state、训练/评估 JSONL、GPU 采样和汇总。
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
from datasets import Dataset, DatasetDict
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from train.data import get_tokenize_fn, load_dataset, print_split_info
from train.state import TrainState
from train.subepoch_sweep import (
    GpuMetricsSampler,
    build_partition_ranges,
    derive_throughput_metrics,
    now_tag,
    resolve_data_path,
    save_manifest,
    select_partition,
    summarize_final_metrics,
    summarize_gpu_metrics,
)
from train.train import DataCollatorWithLabels, build_training_args, get_method_config, load_model_and_tokenizer


FULL_METHOD = "full"
DEFAULT_EPOCH_MILESTONES = [3.0, 5.0, 7.0, 10.0]


class DetailedJsonlCallback(TrainerCallback):
    """把 Trainer 的 train/eval/save 事件都写到 JSONL，便于后续复盘。"""

    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def _write(self, event: str, state: TrainerState, payload: dict) -> None:
        if self._fh is None:
            self._fh = self.output_path.open("a", encoding="utf-8")
        record = {
            "event": event,
            "timestamp": datetime.now().isoformat(),
            "global_step": state.global_step,
            "epoch": state.epoch,
            **payload,
        }
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        self._write("log", state, dict(logs or {}))

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        self._write("evaluate", state, dict(metrics or {}))

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self._write("save", state, {"checkpoint": str(Path(args.output_dir) / f"checkpoint-{state.global_step}")})

    def on_train_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self._write("train_end", state, {"best_metric": state.best_metric, "best_model_checkpoint": state.best_model_checkpoint})
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chained full fine-tuning sweep from 0.05 to 10 true epochs.")
    parser.add_argument("--config", default=str(BASE_DIR / "train" / "configs" / "default.yaml"))
    parser.add_argument("--data", default=None, help="Optional training JSONL path to override config.")
    parser.add_argument("--parts", type=int, default=20, help="Subepoch shard count before 1 epoch.")
    parser.add_argument("--subset-seed", type=int, default=20260523)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--tag", default="full_chain", help="Run family tag.")
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Skip completed stages found under --output-root and continue the chain.",
    )
    parser.add_argument(
        "--epoch-milestones",
        default="3,5,7,10",
        help="Comma-separated cumulative epoch milestones after 1 epoch.",
    )
    parser.add_argument("--gpu-sample-interval", type=float, default=2.0)
    return parser.parse_args()


def load_config(config_path: str, data_override: str | None) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if data_override:
        cfg["data"]["train_file"] = data_override
    return cfg


def parse_epoch_milestones(raw: str) -> List[float]:
    milestones = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if value <= 1.0:
            raise ValueError("epoch milestones after 1 epoch must be > 1.0")
        milestones.append(value)
    if not milestones:
        milestones = DEFAULT_EPOCH_MILESTONES
    return sorted(set(milestones))


def prepare_full_cfg(full_cfg: dict, train_epochs: float) -> dict:
    method_cfg = get_method_config(full_cfg, FULL_METHOD)
    training_args = method_cfg.get("training_args", {})
    training_args["num_train_epochs"] = float(train_epochs)
    training_args["load_best_model_at_end"] = True
    training_args["greater_is_better"] = False
    training_args["metric_for_best_model"] = "eval_loss"
    training_args["save_strategy"] = "epoch"
    training_args["eval_strategy"] = "epoch"
    training_args["save_total_limit"] = 1
    training_args["save_only_model"] = True
    training_args["report_to"] = "none"
    training_args["remove_unused_columns"] = False
    training_args["logging_steps"] = max(1, int(training_args.get("logging_steps", 10)))
    return method_cfg


def build_run_id(family_name: str, stage_index: int, target_epoch: float) -> str:
    epoch_tag = f"e{target_epoch:.2f}".replace(".", "p")
    return f"{family_name}_full_s{stage_index:02d}_{epoch_tag}"


def load_full_model_and_tokenizer(method_cfg: dict, previous_checkpoint: Optional[Path]):
    if previous_checkpoint is None:
        return load_model_and_tokenizer(method_cfg, FULL_METHOD)

    print(f"\n🔗 链式加载全参权重: {previous_checkpoint}")
    model_cfg = dict(method_cfg)
    model_cfg["name_or_path"] = str(previous_checkpoint)
    model, tokenizer = load_model_and_tokenizer(model_cfg, FULL_METHOD)
    return model, tokenizer


def save_chain_meta(run_dir: Path, meta: dict) -> None:
    payload = {
        "created_at": datetime.now().isoformat(),
        "method": FULL_METHOD,
        **meta,
    }
    (run_dir / "chain_meta.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def model_checkpoint_complete(ckpt_dir: Path) -> bool:
    return (
        (ckpt_dir / "model.safetensors").exists()
        and (ckpt_dir / "config.json").exists()
        and (ckpt_dir / "trainer_state.json").exists()
    )


def load_existing_stage(
    family_root: Path,
    family_name: str,
    stage_index: int,
    target_cumulative_epoch: float,
) -> Optional[Dict[str, object]]:
    run_id = build_run_id(family_name, stage_index, target_cumulative_epoch)
    run_dir = family_root / "runs" / run_id
    summary_path = run_dir / "results" / "full_chain_summary.json"
    ckpt_dir = run_dir / "checkpoints" / FULL_METHOD
    if not summary_path.exists() or not model_checkpoint_complete(ckpt_dir):
        return None

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if abs(float(summary.get("target_cumulative_epoch", -1)) - target_cumulative_epoch) > 1e-6:
        return None
    return summary


def train_one_stage(
    full_cfg: dict,
    family_root: Path,
    family_name: str,
    stage_index: int,
    target_cumulative_epoch: float,
    previous_cumulative_epoch: float,
    local_train_epochs: float,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    previous_checkpoint: Optional[Path],
    gpu_sample_interval: float,
) -> Dict[str, object]:
    true_increment_epoch = target_cumulative_epoch - previous_cumulative_epoch
    if true_increment_epoch <= 0 or local_train_epochs <= 0:
        raise ValueError(
            f"invalid epoch increment: target={target_cumulative_epoch}, previous={previous_cumulative_epoch}"
        )

    run_id = build_run_id(family_name, stage_index, target_cumulative_epoch)
    run_dir = family_root / "runs" / run_id
    if run_dir.exists() and not model_checkpoint_complete(run_dir / "checkpoints" / FULL_METHOD):
        backup_dir = run_dir.with_name(f"{run_dir.name}.failed_{now_tag()}")
        print(f"  ⚠ 发现未完成阶段目录，移动到: {backup_dir}")
        shutil.move(str(run_dir), str(backup_dir))
    run_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = copy.deepcopy(full_cfg)
    config_snapshot["_full_chain"] = {
        "stage_index": stage_index,
        "target_cumulative_epoch": round(target_cumulative_epoch, 8),
        "previous_cumulative_epoch": round(previous_cumulative_epoch, 8),
        "increment_epoch": round(true_increment_epoch, 8),
        "local_train_epochs": round(local_train_epochs, 8),
        "continued_from": str(previous_checkpoint) if previous_checkpoint else None,
    }

    state = TrainState(run_dir, [FULL_METHOD], config_snapshot)
    state.method_start(FULL_METHOD)

    method_cfg = prepare_full_cfg(full_cfg, local_train_epochs)
    model, tokenizer = load_full_model_and_tokenizer(method_cfg, previous_checkpoint)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    state.method_set_params(FULL_METHOD, trainable, total)
    print(f"  可训: {trainable/1e6:.2f}M / 总: {total/1e6:.2f}M ({trainable/total*100:.1f}%)")

    ckpt_dir = run_dir / "checkpoints" / FULL_METHOD
    log_dir = run_dir / "logs" / FULL_METHOD
    metrics_dir = run_dir / "metrics"
    metrics_file = metrics_dir / f"{FULL_METHOD}_metrics.jsonl"
    events_file = metrics_dir / f"{FULL_METHOD}_events.jsonl"
    perf_file = metrics_dir / f"{FULL_METHOD}_performance.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tokenize_fn = get_tokenize_fn(tokenizer, full_cfg["data"]["max_length"])
    tokenized_train = train_dataset.map(tokenize_fn, batched=True, remove_columns=train_dataset.column_names)
    tokenized_val = validation_dataset.map(tokenize_fn, batched=True, remove_columns=validation_dataset.column_names)

    from train.metrics import MetricsLoggerCallback

    trainer = Trainer(
        model=model,
        args=build_training_args(method_cfg, str(ckpt_dir), str(log_dir)),
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=DataCollatorWithLabels(tokenizer),
        callbacks=[
            MetricsLoggerCallback(metrics_file, state, FULL_METHOD),
            DetailedJsonlCallback(events_file),
        ],
    )

    chain_meta = {
        "stage_index": stage_index,
        "run_id": run_id,
        "target_cumulative_epoch": round(target_cumulative_epoch, 8),
        "previous_cumulative_epoch": round(previous_cumulative_epoch, 8),
        "increment_epoch": round(true_increment_epoch, 8),
        "local_train_epochs": round(local_train_epochs, 8),
        "cumulative_epoch": round(target_cumulative_epoch, 8),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "continued_from": str(previous_checkpoint) if previous_checkpoint else None,
    }
    save_chain_meta(run_dir, chain_meta)

    sampler = GpuMetricsSampler(perf_file, interval_sec=gpu_sample_interval)
    sampler.start()
    train_started_at = time.perf_counter()
    trainer.train()
    train_runtime_sec = time.perf_counter() - train_started_at
    gpu_payload = sampler.stop()

    trainer.save_model(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    trainer.state.save_to_json(str(ckpt_dir / "trainer_state.json"))

    eval_metrics = trainer.evaluate()
    state.method_complete(FULL_METHOD)

    final_metrics = summarize_final_metrics(ckpt_dir / "trainer_state.json", metrics_file)
    summary = {
        **chain_meta,
        **final_metrics,
        **derive_throughput_metrics(
            train_runtime_sec=train_runtime_sec,
            train_samples=len(train_dataset) * local_train_epochs,
            global_steps=final_metrics.get("global_step"),
        ),
        **summarize_gpu_metrics(gpu_payload),
        "eval_loss_after_save": eval_metrics.get("eval_loss"),
        "eval_runtime": eval_metrics.get("eval_runtime"),
        "eval_samples_per_second": eval_metrics.get("eval_samples_per_second"),
        "eval_steps_per_second": eval_metrics.get("eval_steps_per_second"),
    }

    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    (run_dir / "results" / "full_chain_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    del trainer
    del model
    torch.cuda.empty_cache()

    return summary


def save_full_manifest(
    output_root: Path,
    full_cfg: dict,
    dataset: DatasetDict,
    shuffled_indices: List[int],
    partition_ranges: List[tuple[int, int]],
    split_seed: int,
    subset_seed: int,
    epoch_milestones: List[float],
) -> None:
    save_manifest(
        output_root,
        full_cfg,
        dataset,
        shuffled_indices,
        partition_ranges,
        [FULL_METHOD],
        split_seed,
        subset_seed,
    )
    manifest_path = output_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["chain_type"] = "full_finetune_true_epoch_chain"
    manifest["subepoch_targets"] = [round((idx + 1) / len(partition_ranges), 8) for idx in range(len(partition_ranges))]
    manifest["post_one_epoch_targets"] = epoch_milestones
    manifest["all_targets"] = manifest["subepoch_targets"] + epoch_milestones
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    epoch_milestones = parse_epoch_milestones(args.epoch_milestones)
    full_cfg = load_config(args.config, args.data)
    full_cfg["_config_path"] = args.config
    (BASE_DIR / "train" / "full_chain_runs").mkdir(parents=True, exist_ok=True)

    print(f"🖥  Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"   显存: {gb:.1f} GB")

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

    output_root = Path(args.output_root) if args.output_root else None
    family_name = output_root.name if output_root else f"{now_tag()}_{args.tag}"
    output_root = output_root or BASE_DIR / "train" / "full_chain_runs" / family_name
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "runs").mkdir(parents=True, exist_ok=True)

    if not args.resume_existing or not (output_root / "base_config.yaml").exists():
        shutil.copy(args.config, output_root / "base_config.yaml")
    if not args.resume_existing or not (output_root / "manifest.json").exists():
        save_full_manifest(
            output_root,
            full_cfg,
            dataset,
            shuffled_indices,
            partition_ranges,
            args.split_seed,
            args.subset_seed,
            epoch_milestones,
        )

    validation_dataset = dataset["validation"]
    previous_checkpoint: Optional[Path] = None
    previous_cumulative_epoch = 0.0
    cumulative_seen = 0
    all_results: List[Dict[str, object]] = []

    total_parts = len(partition_ranges)
    stage_index = 0
    for shard_idx, (start, end) in enumerate(partition_ranges, start=1):
        stage_index += 1
        shard_dataset = select_partition(dataset["train"], shuffled_indices, start, end)
        shard_size = end - start
        cumulative_seen += shard_size
        target_cumulative_epoch = cumulative_seen / train_size

        print(
            f"\n{'=' * 76}\n"
            f"Full stage {stage_index:02d} | shard {shard_idx:02d}/{total_parts:02d} | "
            f"target_epoch={target_cumulative_epoch:.4f} | "
            f"increment={target_cumulative_epoch - previous_cumulative_epoch:.4f}\n"
            f"{'=' * 76}"
        )

        existing = load_existing_stage(output_root, family_name, stage_index, target_cumulative_epoch)
        if args.resume_existing and existing is not None:
            print(f"    skip completed stage: {existing['run_id']}")
            all_results.append(existing)
            previous_checkpoint = output_root / "runs" / existing["run_id"] / "checkpoints" / FULL_METHOD
            previous_cumulative_epoch = target_cumulative_epoch
            continue

        summary = train_one_stage(
            full_cfg=full_cfg,
            family_root=output_root,
            family_name=family_name,
            stage_index=stage_index,
            target_cumulative_epoch=target_cumulative_epoch,
            previous_cumulative_epoch=previous_cumulative_epoch,
            local_train_epochs=1.0,
            train_dataset=shard_dataset,
            validation_dataset=validation_dataset,
            previous_checkpoint=previous_checkpoint,
            gpu_sample_interval=args.gpu_sample_interval,
        )
        all_results.append(summary)
        previous_checkpoint = output_root / "runs" / summary["run_id"] / "checkpoints" / FULL_METHOD
        previous_cumulative_epoch = target_cumulative_epoch
        print(
            f"    final_train_loss={summary.get('final_train_loss')} | "
            f"best_eval_loss={summary.get('best_eval_loss')} | "
            f"steps={summary.get('global_step')} | "
            f"cum_epoch={summary.get('cumulative_epoch')}"
        )

    full_train_dataset = dataset["train"]
    for target_epoch in epoch_milestones:
        stage_index += 1
        increment = target_epoch - previous_cumulative_epoch
        if increment <= 0:
            continue

        print(
            f"\n{'=' * 76}\n"
            f"Full stage {stage_index:02d} | full train split | "
            f"target_epoch={target_epoch:.4f} | increment={increment:.4f}\n"
            f"{'=' * 76}"
        )

        existing = load_existing_stage(output_root, family_name, stage_index, target_epoch)
        if args.resume_existing and existing is not None:
            print(f"    skip completed stage: {existing['run_id']}")
            all_results.append(existing)
            previous_checkpoint = output_root / "runs" / existing["run_id"] / "checkpoints" / FULL_METHOD
            previous_cumulative_epoch = target_epoch
            continue

        summary = train_one_stage(
            full_cfg=full_cfg,
            family_root=output_root,
            family_name=family_name,
            stage_index=stage_index,
            target_cumulative_epoch=target_epoch,
            previous_cumulative_epoch=previous_cumulative_epoch,
            local_train_epochs=increment,
            train_dataset=full_train_dataset,
            validation_dataset=validation_dataset,
            previous_checkpoint=previous_checkpoint,
            gpu_sample_interval=args.gpu_sample_interval,
        )
        all_results.append(summary)
        previous_checkpoint = output_root / "runs" / summary["run_id"] / "checkpoints" / FULL_METHOD
        previous_cumulative_epoch = target_epoch
        print(
            f"    final_train_loss={summary.get('final_train_loss')} | "
            f"best_eval_loss={summary.get('best_eval_loss')} | "
            f"steps={summary.get('global_step')} | "
            f"cum_epoch={summary.get('cumulative_epoch')}"
        )

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "family_name": family_name,
                "created_at": datetime.now().isoformat(),
                "method": FULL_METHOD,
                "split_seed": args.split_seed,
                "subset_seed": args.subset_seed,
                "parts": total_parts,
                "targets": [item["target_cumulative_epoch"] for item in all_results],
                "results": all_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved full fine-tuning chain summary to: {summary_path}")
    print(f"Run root: {output_root}")
    print("\n评估命令:")
    print(f"  python eval/eval_subepoch_runs.py --run-root {output_root} --data {full_cfg['data']['train_file']}")


if __name__ == "__main__":
    main()
