"""
数据加载模块 — 读取 ChatML JSONL → HuggingFace Dataset

格式要求:
  每行: {"messages": [{"role": "system", "content": "..."},
                      {"role": "user", "content": "..."},
                      {"role": "assistant", "content": "..."}]}
"""

import json
from pathlib import Path
from typing import Optional, Tuple

from datasets import Dataset, DatasetDict
from dataset.splits import load_and_split_jsonl


def load_dataset(
    data_path: str,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> DatasetDict:
    """
    加载训练数据，切分为 train/val/test。

    Args:
        data_path:   JSONL 文件路径
        val_split:   验证集比例
        test_split:  测试集比例
        seed:        随机种子

    Returns:
        DatasetDict with keys: train, validation, test
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")

    split = load_and_split_jsonl(
        path,
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )

    def _validate_split(records: list[dict]) -> list[dict]:
        normalized = []
        for record in records:
            if "messages" not in record:
                raise ValueError(f"缺少 'messages' 字段: {str(record)[:100]}")
            normalized.append({"messages": record["messages"]})
        return normalized

    return DatasetDict({
        "train": Dataset.from_list(_validate_split(split["train"])),
        "validation": Dataset.from_list(_validate_split(split["validation"])),
        "test": Dataset.from_list(_validate_split(split["test"])),
    })


def get_tokenize_fn(tokenizer, max_length: int):
    """返回一个可用于 dataset.map 的 tokenize 函数"""

    def _tokenize(examples):
        # 使用 chat_template 将 messages 转为文本
        texts = []
        for msgs in examples["messages"]:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,  # 不添加 assistant 前缀，因为已有 assistant msg
            )
            texts.append(text)

        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        # Trainer 需要 labels 字段来计算 loss
        # 显式展平为 plain int list，避免 tokenizer.pad 无法处理
        tokenized["labels"] = [list(ids) for ids in tokenized["input_ids"]]
        return tokenized

    return _tokenize


def print_split_info(dataset: DatasetDict):
    """打印数据分割信息"""
    for split_name, ds in dataset.items():
        print(f"  {split_name:12s}: {len(ds):5d} 条")
