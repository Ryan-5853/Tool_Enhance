"""
Dataset split helpers.

This module provides a deterministic, lightweight stratified split that is
shared by training and evaluation.

Goals:
- keep held-out data stable across runs
- reduce bias from pure random splitting
- preserve a rough balance across tool type and input length
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, List


def _read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _assistant_output(record: dict) -> object:
    for msg in record.get("messages", []):
        if msg.get("role") == "assistant":
            try:
                return json.loads(msg.get("content", "{}"))
            except json.JSONDecodeError:
                return {"tool": None, "parameters": {}}
    return {"tool": None, "parameters": {}}


def _user_text(record: dict) -> str:
    for msg in record.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def _normalize_tool_name(output: object) -> str:
    if isinstance(output, list):
        if not output:
            return "multi_call:empty"
        first = output[0] if isinstance(output[0], dict) else {}
        return f"multi_call:{first.get('tool', 'unknown')}"
    if isinstance(output, dict):
        tool = output.get("tool")
        if tool is None:
            return "no_tool"
        return f"single_call:{tool}"
    return "invalid"


def _length_bucket(text: str) -> str:
    length = len(text)
    if length <= 32:
        return "len_0_32"
    if length <= 64:
        return "len_33_64"
    if length <= 128:
        return "len_65_128"
    return "len_129_plus"


def split_key(record: dict) -> str:
    """
    Deterministic stratification key.

    We keep the buckets coarse so that every stratum is large enough to split.
    """
    output = _assistant_output(record)
    kind = _normalize_tool_name(output)
    bucket = _length_bucket(_user_text(record))
    return f"{kind}|{bucket}"


def _rng_for_group(seed: int, group_key: str) -> random.Random:
    digest = hashlib.sha1(f"{seed}:{group_key}".encode("utf-8")).digest()
    group_seed = int.from_bytes(digest[:8], "big", signed=False)
    return random.Random(group_seed)


def stratified_split_records(
    records: list[dict],
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """
    Deterministically split records into train / validation / test.

    The split is stratified by a coarse key that captures:
    - sample type: single call / multi call / no-tool
    - rough input length bucket
    """
    if not records:
        return {"train": [], "validation": [], "test": []}

    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[split_key(record)].append(record)

    train: list[dict] = []
    validation: list[dict] = []
    test: list[dict] = []

    for group_key, group_records in grouped.items():
        rng = _rng_for_group(seed, group_key)
        group = list(group_records)
        rng.shuffle(group)

        group_size = len(group)
        n_test = int(round(group_size * test_split))
        n_val = int(round(group_size * val_split))

        if group_size >= 3:
            n_test = max(1, min(n_test, group_size - 2))
            n_val = max(1, min(n_val, group_size - n_test - 1))
        elif group_size == 2:
            n_test = 1
            n_val = 0
        else:
            n_test = 1 if test_split > 0 else 0
            n_val = 0

        n_test = min(n_test, group_size)
        remaining_after_test = group_size - n_test
        n_val = min(n_val, remaining_after_test)

        test.extend(group[:n_test])
        validation.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])

    # Final shuffle to avoid grouped ordering artifacts.
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)

    return {"train": train, "validation": validation, "test": test}


def load_and_split_jsonl(
    data_path: str | Path,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict]]:
    records = _read_jsonl(data_path)
    return stratified_split_records(
        records,
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )
