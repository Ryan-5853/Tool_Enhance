"""
推理模块 — 模型加载 + 批量推理

支持三种模型类型:
  - bare:   基座模型（无微调）
  - full:   全参微调 checkpoint
  - peft:   LoRA/DoRA adapter（基座 + adapter）
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


def load_model_for_eval(
    method: str,
    checkpoint_dir: Optional[str] = None,
    model_name: str = "/home/ryan/Tool_Enhance/Qwen2.5-0.5B-Instruct",
) -> tuple:
    """
    加载评测用模型

    Args:
        method: "bare" | "full" | "lora" | "dora"
        checkpoint_dir: 训练产物的目录路径
        model_name: 基座模型名称/路径

    Returns:
        (model, tokenizer)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if method == "bare" or (checkpoint_dir is None):
        print(f"  加载基座模型: {model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    elif method == "full":
        print(f"  加载全参 checkpoint: {checkpoint_dir}")
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    else:
        # LoRA / DoRA: 先加载基座，再挂 adapter
        print(f"  加载基座: {model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        print(f"  加载 adapter: {checkpoint_dir}")
        model = PeftModel.from_pretrained(base_model, checkpoint_dir)
        model = model.merge_and_unload()  # 合并以加速推理

    model = model.to(device)
    model.eval()
    return model, tokenizer


def run_inference(
    model,
    tokenizer,
    samples: list[dict],
    batch_size: int = 32,
    max_new_tokens: int = 96,
    max_length: int = 4096,
    sort_by_length: bool = True,
) -> list[dict]:
    """
    批量推理

    Args:
        samples: [{"messages": [...]}, ...]  训练格式的样本
        batch_size: 批大小
        max_new_tokens: 生成最大 token 数

    Returns:
        [{ "raw_output": "...", "input": "用户原始输入" }, ...]
    """
    device = next(model.parameters()).device
    system_prompt = _get_system_prompt_from_sample(samples[0])
    results: list[Optional[dict]] = [None] * len(samples)

    # 先构造全部 prompt，再按长度排序 batch，减少 padding 浪费。
    prepared = []
    for idx, s in enumerate(samples):
        msgs = s["messages"]
        user_text = ""
        for m in msgs:
            if m["role"] == "user":
                user_text = m["content"]
                break

        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        prompt = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        prepared.append((idx, prompt, user_text, len(prompt)))

    if sort_by_length:
        prepared.sort(key=lambda item: item[3], reverse=True)

    for i in range(0, len(prepared), batch_size):
        batch = prepared[i : i + batch_size]
        batch_indices = [item[0] for item in batch]
        prompts = [item[1] for item in batch]
        user_inputs = [item[2] for item in batch]

        # Tokenize
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        # 生成
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # 贪婪解码，评测用
                temperature=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # 解码（只取生成部分）
        input_lens = [len(ids) for ids in inputs["input_ids"]]
        for j, (out_ids, in_len, user_text) in enumerate(
            zip(outputs, input_lens, user_inputs)
        ):
            gen_ids = out_ids[in_len:]
            raw_output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results[batch_indices[j]] = {"raw_output": raw_output, "input": user_text}

    return [r for r in results if r is not None]


def _get_system_prompt_from_sample(sample: dict) -> str:
    """从训练样本中提取 system prompt"""
    for m in sample.get("messages", []):
        if m["role"] == "system":
            return m["content"]
    return ""
