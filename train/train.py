#!/usr/bin/env python3
"""
模型训练入口 — 支持裸模型/全参/LoRA/DoRA 四种方法对比

核心能力:
  - 断点续训: 训练中断后自动从最新 checkpoint 恢复
  - 状态追踪: train/runs/{run_id}/state.json 完整记录
  - Metrics 落盘: 每个 step 的 loss/lr 写入 JSONL
  - 多轮管理: 每次运行生成独立 run_id，参数改动自动隔离

用法:
  python train/train.py --method all                    # 全量对比
  python train/train.py --method lora                   # 单方法
  python train/train.py --method all --tag higher_lr   # 自定义标签
  python train/train.py --method all --no-resume        # 强制从头开始
  python train/train.py --status                        # 查看最近运行状态

输出结构:
  train/runs/{run_id}/
  ├── state.json              # 运行状态（断点续训的依据）
  ├── config.yaml             # 本次使用的完整配置快照
  ├── checkpoints/{method}/   # 训练产物
  │   ├── bare/               #   元信息
  │   ├── full/               #   全参权重
  │   ├── lora/               #   LoRA adapter
  │   └── dora/               #   DoRA adapter
  ├── metrics/{method}_metrics.jsonl  # 逐 step 训练指标
  ├── logs/{method}/          # TensorBoard 日志
  └── results/
      ├── summary.json        # 最终汇总指标
      └── {method}_eval.jsonl # 逐方法评测详情
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    load_peft_weights,
    set_peft_model_state_dict,
)

# ── 项目路径 ──────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from train.data import load_dataset, get_tokenize_fn, print_split_info
from train.state import TrainState, now_iso
from train.metrics import MetricsLoggerCallback


def checkpoint_step(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    """Return the numerically latest Hugging Face checkpoint directory."""
    if not ckpt_dir.exists():
        return None
    checkpoints = sorted(ckpt_dir.glob("checkpoint-*"), key=checkpoint_step)
    return checkpoints[-1] if checkpoints else None


def adapter_source_dir(path: Path) -> Optional[Path]:
    """Find a PEFT adapter directory, preferring the latest HF checkpoint."""
    path = Path(path)
    candidates = []
    latest = latest_checkpoint(path)
    if latest is not None:
        candidates.append(latest)
    candidates.append(path)

    for candidate in candidates:
        if (candidate / "adapter_model.safetensors").exists() and (candidate / "adapter_config.json").exists():
            return candidate
    return None


def completed_epochs(checkpoint_dir: Path) -> float:
    checkpoint_dir = Path(checkpoint_dir)
    for meta_name in ("chain_meta.json", "subset_meta.json"):
        candidate_dirs = [checkpoint_dir, *checkpoint_dir.parents]
        for candidate_dir in candidate_dirs:
            meta_path = candidate_dir / meta_name
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for key in ("cumulative_epoch", "target_cumulative_epoch", "cumulative_fraction"):
                    value = meta.get(key)
                    if value is not None:
                        return float(value)
            except Exception:
                pass

    state_path = checkpoint_dir / "trainer_state.json"
    if not state_path.exists():
        return 0.0
    try:
        return float(json.loads(state_path.read_text()).get("epoch") or 0.0)
    except Exception:
        return 0.0


def adjust_chain_training_epochs(method_cfg: dict, checkpoint_dir: Path):
    """When loading model-only chain weights, train only the remaining true epochs."""
    training_args = method_cfg.get("training_args", {})
    target_epochs = float(training_args.get("num_train_epochs") or 0)
    done_epochs = completed_epochs(checkpoint_dir)
    if target_epochs <= 0 or done_epochs <= 0:
        return

    remaining = target_epochs - done_epochs
    if remaining <= 0:
        print(f"   ⚠ 前置 checkpoint 已完成 {done_epochs:.2f} epoch，不再减少训练轮数")
        return

    training_args["num_train_epochs"] = remaining
    print(f"   ⏱ 链式续训轮数: target={target_epochs:g}, done={done_epochs:g}, remaining={remaining:g}")


def load_peft_adapter_weights(model, resume_from: Path) -> Optional[Path]:
    """Load only PEFT adapter weights for chain continuation, not Trainer optimizer state."""
    adapter_dir = adapter_source_dir(resume_from)
    if adapter_dir is None:
        print(f"\n⚠ 指定的 resume-from 路径无 PEFT adapter 权重: {resume_from}")
        return None

    print(f"\n🔗 链式加载 adapter 权重: {adapter_dir}")
    weights = load_peft_weights(str(adapter_dir), device="cpu")
    result = set_peft_model_state_dict(model, weights)
    missing = getattr(result, "missing_keys", [])
    unexpected = getattr(result, "unexpected_keys", [])
    if missing or unexpected:
        print(f"   ⚠ adapter 权重加载提示: missing={len(missing)} unexpected={len(unexpected)}")
    return adapter_dir


# ══════════════════════════════════════════════════════
# 自定义 DataCollator — 手动 pad labels（绕过 tokenizer）
# ══════════════════════════════════════════════════════

class DataCollatorWithLabels:
    """处理 input_ids + attention_mask + labels 的批次填充"""
    def __init__(self, tokenizer, label_pad_token_id=-100):
        self.tokenizer = tokenizer
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: list) -> dict:
        labels_list = [f.pop("labels") for f in features]
        # 用 tokenizer 的 pad 处理 input_ids 和 attention_mask
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        # 手动 pad labels
        max_len = batch["input_ids"].shape[1]
        padded_labels = torch.full(
            (len(labels_list), max_len), self.label_pad_token_id, dtype=torch.long
        )
        for i, lbl in enumerate(labels_list):
            padded_labels[i, :len(lbl)] = torch.tensor(lbl, dtype=torch.long)
        batch["labels"] = padded_labels
        return batch


# ══════════════════════════════════════════════════════
# 辅助函数
# ══════════════════════════════════════════════════════

def make_run_id(tag: str = "") -> str:
    """生成运行 ID: YYYY-MM-DD_HHMMSS_{tag}，秒级精度避免碰撞"""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return f"{ts}_{tag}" if tag else ts


def get_method_config(cfg: dict, method: str) -> dict:
    """提取特定方法的训练参数（不修改原 cfg）"""
    merged = {}
    for section in ["model", "data"]:
        if section in cfg:
            merged.update(cfg[section])
    if method in cfg:
        method_cfg = dict(cfg[method])
        merged["peft_config"] = dict(method_cfg.pop("peft", {}))
        merged["training_args"] = method_cfg
    return merged


def build_training_args(method_cfg: dict, output_dir: str, logging_dir: str) -> TrainingArguments:
    """构造 TrainingArguments"""
    ta = dict(method_cfg.get("training_args", {}))
    ta["output_dir"] = output_dir
    ta["logging_dir"] = logging_dir
    return TrainingArguments(**ta)


def build_lora_config(peft_cfg: dict) -> LoraConfig:
    """构造 LoRA/DoRA 配置"""
    return LoraConfig(
        r=peft_cfg.get("r", 16),
        lora_alpha=peft_cfg.get("lora_alpha", 32),
        lora_dropout=peft_cfg.get("lora_dropout", 0.05),
        bias=peft_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=peft_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        use_dora=peft_cfg.get("use_dora", False),
    )


def load_model_and_tokenizer(model_cfg: dict, method: str) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """加载基座模型和 tokenizer"""
    model_name = model_cfg.get("name_or_path")
    print(f"\n📦 加载模型: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        padding_side=model_cfg.get("padding_side", "right"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype_kwargs = {}
    if method != "full":
        dtype_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        **dtype_kwargs,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params / 1e6:.1f}M")
    return model, tokenizer


# ══════════════════════════════════════════════════════
# 训练方法
# ══════════════════════════════════════════════════════

def train_bare(method_cfg: dict, model_cfg: dict, data_cfg: dict,
               run_dir: Path, state: TrainState):
    """裸模型 — 只记录基准，不训练"""
    method = "bare"
    print("\n" + "=" * 60)
    print("📊 方法: 裸模型基准 (Bare Model Baseline)")
    print("=" * 60)

    state.method_start(method)

    try:
        model, tokenizer = load_model_and_tokenizer(model_cfg, method)
        ckpt_dir = run_dir / "checkpoints" / method
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        info = {
            "method": "bare",
            "model": model_cfg["name_or_path"],
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": 0,
            "timestamp": now_iso(),
        }
        with open(ckpt_dir / "model_info.json", "w") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        state.method_set_params(method, 0, info["total_params"])
        state.method_complete(method)
        print(f"\n✅ 裸模型基准记录完成 → {ckpt_dir}")

    except Exception as e:
        state.method_failed(method, str(e))
        print(f"\n❌ 裸模型失败: {e}")
        raise


def train_full(method_cfg: dict, model_cfg: dict, data_cfg: dict,
               run_dir: Path, state: TrainState, resume: bool,
               resume_from: Optional[Path] = None):
    """全参数微调"""
    method = "full"
    print("\n" + "=" * 60)
    print("🔥 方法: 全参数微调 (Full Fine-Tuning)")
    print("=" * 60)

    state.method_start(method)

    try:
        model, tokenizer = load_model_and_tokenizer(model_cfg, method)
        dataset = load_dataset(
            str(BASE_DIR / data_cfg["train_file"]),
            val_split=data_cfg["val_split"],
            test_split=data_cfg["test_split"],
        )
        print_split_info(dataset)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        state.method_set_params(method, trainable, total)

        ckpt_dir = run_dir / "checkpoints" / method
        log_dir = run_dir / "logs" / method
        metrics_file = run_dir / "metrics" / f"{method}_metrics.jsonl"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        training_args = build_training_args(method_cfg, str(ckpt_dir), str(log_dir))
        tokenize_fn = get_tokenize_fn(tokenizer, data_cfg["max_length"])
        tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)

        metrics_cb = MetricsLoggerCallback(metrics_file, state, method)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            data_collator=DataCollatorWithLabels(tokenizer),
            callbacks=[metrics_cb],
        )

        _do_train(trainer, state, method, resume, ckpt_dir, tokenizer, resume_from)
        print(f"\n✅ 全参微调完成 → {ckpt_dir}")

    except Exception as e:
        state.method_failed(method, str(e))
        print(f"\n❌ 全参微调失败: {e}")
        traceback.print_exc()
        raise


def train_peft(method_cfg: dict, model_cfg: dict, data_cfg: dict,
               run_dir: Path, state: TrainState, resume: bool, use_dora: bool,
               resume_from: Optional[Path] = None):
    """LoRA / DoRA 微调"""
    method = "dora" if use_dora else "lora"
    method_label = "DoRA" if use_dora else "LoRA"

    print("\n" + "=" * 60)
    print(f"🚀 方法: {method_label}")
    print("=" * 60)

    state.method_start(method)

    try:
        model, tokenizer = load_model_and_tokenizer(model_cfg, method)
        dataset = load_dataset(
            str(BASE_DIR / data_cfg["train_file"]),
            val_split=data_cfg["val_split"],
            test_split=data_cfg["test_split"],
        )
        print_split_info(dataset)

        peft_cfg = method_cfg.get("peft_config", {})
        lora_config = build_lora_config(peft_cfg)
        print(f"\n📐 PEFT: r={lora_config.r}, α={lora_config.lora_alpha}, DoRA={lora_config.use_dora}")

        model = get_peft_model(model, lora_config)
        if resume_from:
            adapter_dir = load_peft_adapter_weights(model, Path(resume_from))
            if adapter_dir is not None:
                adjust_chain_training_epochs(method_cfg, adapter_dir)
            resume_from = None

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        state.method_set_params(method, trainable, total)
        print(f"  可训: {trainable/1e6:.2f}M / 总: {total/1e6:.2f}M ({trainable/total*100:.1f}%)")

        ckpt_dir = run_dir / "checkpoints" / method
        log_dir = run_dir / "logs" / method
        metrics_file = run_dir / "metrics" / f"{method}_metrics.jsonl"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        training_args = build_training_args(method_cfg, str(ckpt_dir), str(log_dir))
        tokenize_fn = get_tokenize_fn(tokenizer, data_cfg["max_length"])
        tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)

        metrics_cb = MetricsLoggerCallback(metrics_file, state, method)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            data_collator=DataCollatorWithLabels(tokenizer),
            callbacks=[metrics_cb],
        )

        _do_train(trainer, state, method, resume, ckpt_dir, tokenizer, resume_from)
        print(f"\n✅ {method_label} 完成 → {ckpt_dir}")

    except Exception as e:
        state.method_failed(method, str(e))
        print(f"\n❌ {method_label} 失败: {e}")
        traceback.print_exc()
        raise


def _do_train(trainer: Trainer, state: TrainState, method: str,
              resume: bool, ckpt_dir: Path, tokenizer,
              resume_from: Optional[Path] = None):
    """执行训练，支持断点续训和链式续接"""
    # 优先使用外部传入的 resume-from path（链式续接）
    resume_path = None
    if resume_from:
        resume_from = Path(resume_from)
        # 从外部 checkpoint 恢复：复制到当前目录并恢复
        if latest_checkpoint(resume_from) is not None:
            for src in sorted(resume_from.glob("checkpoint-*"), key=checkpoint_step):
                dst = ckpt_dir / src.name
                if not dst.exists():
                    import shutil
                    print(f"\n🔗 链式续接: 从 {src} 复制到 {dst}")
                    shutil.copytree(src, dst)
            existing = latest_checkpoint(ckpt_dir)
            if existing:
                resume_path = str(existing)
                print(f"\n🔄 链式恢复: {resume_path}")
        else:
            print(f"\n⚠ 指定的 resume-from 路径无可恢复 checkpoint: {resume_from}")

    # 备选：自有 checkpoint 恢复
    if resume_path is None and resume:
        if state.can_resume(method):
            resume_path = state.data["methods"][method].get("last_checkpoint")
            if resume_path:
                print(f"\n🔄 从自有 checkpoint 恢复: {resume_path}")
        else:
            existing = latest_checkpoint(ckpt_dir)
            if existing:
                resume_path = str(existing)
                print(f"\n🔄 检测到已有 checkpoint: {resume_path}")

    if resume_path:
        trainer.train(resume_from_checkpoint=resume_path)
    else:
        trainer.train()

    # 保存最终模型
    trainer.save_model(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))

    # 保存 trainer_state（包含 optimizer/scaler 状态，方便继续训练）
    trainer.state.save_to_json(str(ckpt_dir / "trainer_state.json"))

    state.method_complete(method)


# ══════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════

def cmd_status():
    """查看最近运行状态"""
    runs_dir = BASE_DIR / "train" / "runs"
    if not runs_dir.exists():
        print("📭 暂无运行记录")
        return

    runs = sorted(runs_dir.iterdir(), reverse=True)
    for rd in runs[:5]:
        sf = rd / "state.json"
        if sf.exists():
            try:
                data = json.loads(sf.read_text())
                print(f"\n{'─' * 50}")
                print(f"📂 {rd.name}")
                print(f"   状态: {data.get('status', '?')}")
                for m, d in data.get("methods", {}).items():
                    icon = {"completed": "✅", "in_progress": "🔄", "failed": "❌"}.get(
                        d.get("status", ""), "⏳"
                    )
                    s = f"   {icon} {m:6s}"
                    if d.get("current_step"):
                        s += f"  step {d['current_step']}/{d.get('total_steps','?')}"
                    if d.get("best_metric"):
                        s += f"  best={d['best_metric']:.4f}"
                    print(s)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="Qwen2.5-0.5B Tool Calling 微调对比",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --method all                     # 全量对比
  %(prog)s --method lora                    # 单方法
  %(prog)s --method all --tag higher_lr    # 不同超参对比（需先改 config）
  %(prog)s --method all --no-resume         # 强制重头训练
  %(prog)s --status                         # 查看最近运行
        """,
    )
    parser.add_argument(
        "--method", default="all",
        choices=["bare", "full", "lora", "dora", "all"],
        help="训练方法",
    )
    parser.add_argument(
        "--config", default=str(BASE_DIR / "train" / "configs" / "default.yaml"),
        help="配置文件路径",
    )
    parser.add_argument(
        "--data", default=None,
        help="训练数据路径（覆盖 config）",
    )
    parser.add_argument(
        "--tag", default="",
        help="运行标签（用于区分不同超参的实验）",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="不从 checkpoint 恢复，强制重新训练",
    )
    parser.add_argument(
        "--resume-from", default=None,
        help="从指定 checkpoint 目录恢复（路径指向 checkpoints/{method}/）",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="查看最近运行状态",
    )
    args = parser.parse_args()

    if args.status:
        cmd_status()
        return

    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)
    if args.data:
        full_cfg["data"]["train_file"] = args.data

    # 设备信息
    print(f"🖥  Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"   显存: {gb:.1f} GB")

    # 运行管理
    run_id = make_run_id(args.tag)
    run_dir = BASE_DIR / "train" / "runs" / run_id
    config_snapshot_path = run_dir / "config.yaml"

    # 保存配置快照
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, config_snapshot_path)

    methods = ["bare", "full", "lora", "dora"] if args.method == "all" else [args.method]
    state = TrainState(run_dir, methods, full_cfg)

    print(f"\n📂 运行目录: {run_dir}")
    state.print_summary()

    resume = not args.no_resume
    resume_from = args.resume_from

    for method in methods:
        # 跳过已完成的方法
        if method != "bare" and not state.needs_run(method) and resume:
            print(f"\n⏭  跳过 {method}（已完成），如需重跑加 --no-resume")
            continue

        t0 = time.time()
        method_cfg = get_method_config(full_cfg, method)
        model_cfg = {k: v for k, v in full_cfg.get("model", {}).items()}

        try:
            if method == "bare":
                train_bare(method_cfg, model_cfg, full_cfg["data"], run_dir, state)
            elif method == "full":
                train_full(method_cfg, model_cfg, full_cfg["data"], run_dir, state, resume, resume_from or None)
            elif method == "lora":
                train_peft(method_cfg, model_cfg, full_cfg["data"], run_dir, state, resume, use_dora=False, resume_from=resume_from or None)
            elif method == "dora":
                train_peft(method_cfg, model_cfg, full_cfg["data"], run_dir, state, resume, use_dora=True, resume_from=resume_from or None)
        except Exception:
            # 错误已记录到 state，继续下一个方法
            pass

        elapsed = time.time() - t0
        print(f"⏱  耗时: {elapsed / 60:.1f} 分钟")

    # 最终汇总
    print("\n" + "=" * 60)
    state.print_summary()
    print(f"\n📂 所有产物: {run_dir}/")
    print("   子目录: checkpoints/ logs/ metrics/ state.json config.yaml")


if __name__ == "__main__":
    main()
