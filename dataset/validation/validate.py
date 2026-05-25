#!/usr/bin/env python3
"""
数据校验器 — 检查生成的数据集质量

用法:
  python3 validate.py                      # 校验所有 raw 文件
  python3 validate.py --file get_weather   # 校验指定工具
"""

import json
import sys
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "dataset" / "raw"


def validate_file(filepath: Path) -> dict:
    """校验单个 JSONL 文件，返回统计"""
    stats = {"total": 0, "valid": 0, "invalid": 0, "tool_counts": Counter(),
             "errors": [], "input_lengths": []}
    
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                stats["invalid"] += 1
                stats["errors"].append(f"L{i}: JSON解析失败: {e}")
                continue

            # 检查结构
            if "input" not in record or "output" not in record:
                stats["invalid"] += 1
                stats["errors"].append(f"L{i}: 缺少 input/output 字段")
                continue
            
            output = record["output"]
            if not isinstance(output, dict):
                stats["invalid"] += 1
                stats["errors"].append(f"L{i}: output 不是 dict")
                continue

            tool = output.get("tool")
            stats["tool_counts"][str(tool)] += 1
            stats["valid"] += 1
            stats["input_lengths"].append(len(record["input"]))

    return stats


def main():
    files = list(RAW_DIR.glob("*_samples.jsonl"))
    if not files:
        print("❌ 没有找到数据文件，请先运行 generate.py")
        sys.exit(1)

    total_valid = 0
    total_invalid = 0

    for fp in sorted(files):
        tool_name = fp.stem.replace("_samples", "")
        stats = validate_file(fp)
        total_valid += stats["valid"]
        total_invalid += stats["invalid"]

        avg_len = sum(stats["input_lengths"]) / len(stats["input_lengths"]) if stats["input_lengths"] else 0

        print(f"\n📄 {tool_name}")
        print(f"   有效: {stats['valid']} | 无效: {stats['invalid']} | 平均输入长度: {avg_len:.0f} 字符")
        
        for err in stats["errors"][:3]:
            print(f"   ⚠  {err}")

    print(f"\n{'='*50}")
    print(f"📊 总计: {total_valid} 有效 / {total_invalid} 无效")
    print(f"   分布: {len(set(f.stem for f in files))} 个工具")


if __name__ == "__main__":
    main()
