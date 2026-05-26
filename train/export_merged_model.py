#!/usr/bin/env python3
"""
Merge a PEFT adapter into the base model and export a standalone safetensors model.

Examples:
  .venv/bin/python3 train/export_merged_model.py \
    --adapter train/runs/2026-05-12_210224_dora_r1_a2_e3/checkpoints/dora \
    --output exports/dora_merged

  .venv/bin/python3 train/export_merged_model.py \
    --adapter train/runs/2026-05-13_091720_lora_r1_a2_e3/checkpoints/lora \
    --output exports/lora_merged
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a PEFT adapter into the base model.")
    parser.add_argument("--adapter", required=True, help="Path to adapter directory.")
    parser.add_argument("--output", required=True, help="Target export directory.")
    parser.add_argument(
        "--base-model",
        default=None,
        help="Override base model path. Defaults to adapter_config.json's base_model_name_or_path.",
    )
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    return parser.parse_args()


def resolve_dtype(name: str):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_adapter_config(adapter_dir: Path) -> dict:
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg = load_adapter_config(adapter_dir)
    base_model = args.base_model or adapter_cfg.get("base_model_name_or_path")
    if not base_model:
        raise ValueError("base model path is missing; pass --base-model explicitly")

    dtype = resolve_dtype(args.dtype)
    print(f"Loading tokenizer from base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=args.trust_remote_code,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )

    print(f"Loading adapter: {adapter_dir}")
    peft_model = PeftModel.from_pretrained(model, adapter_dir)
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    print(f"Saving merged model to: {output_dir}")
    merged_model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(output_dir)

    for extra_name in [
        "chat_template.jinja",
        "added_tokens.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ]:
        src = adapter_dir / extra_name
        if src.exists():
          shutil.copy2(src, output_dir / extra_name)

    export_meta = {
        "base_model": str(base_model),
        "adapter": str(adapter_dir),
        "merged_from": adapter_cfg.get("peft_type"),
        "use_dora": adapter_cfg.get("use_dora"),
        "dtype": args.dtype,
    }
    (output_dir / "export_meta.json").write_text(
        json.dumps(export_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Done.")
    print(f"Exported files in: {output_dir}")


if __name__ == "__main__":
    main()
