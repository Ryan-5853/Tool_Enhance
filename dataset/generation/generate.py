#!/usr/bin/env python3
"""
数据集生成器 v2 — 30 工具 + 50% 多调用场景

用法:
  export OPENAI_API_KEY=xxx OPENAI_BASE_URL=xxx
  python3 dataset/generation/generate.py --tool all    # 全部 30 工具
  python3 dataset/generation/generate.py --tool get_weather  # 单工具
  python3 dataset/generation/generate.py --multi-only  # 只生成多调用场景

输出:
  dataset/raw/{tool}_samples.jsonl  — 各工具独立样本
  dataset/raw/_multi_call_samples.jsonl — 多调用场景样本
  dataset/raw/all_training_data.jsonl — 合并后的训练数据
"""

import json
import os
import sys
import argparse
import re
import random
import time
from pathlib import Path
from typing import Optional, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = BASE_DIR / "configs"
RAW_DIR = BASE_DIR / "dataset" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _load_dotenv():
    dotenv_path = BASE_DIR / ".env"
    if not dotenv_path.exists():
        return
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.removeprefix("export ").strip()
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if " #" in val:
                val = val[: val.index(" #")]
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv()

API_KEY = os.environ.get("OPENAI_API_KEY", "sk-local")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("GENERATOR_MODEL", "deepseek-chat")
BATCH_SIZE = int(os.environ.get("GEN_BATCH_SIZE", "25"))
SLEEP_SEC = float(os.environ.get("GEN_SLEEP", "1.0"))
MAX_RETRY_ROUNDS = int(os.environ.get("GEN_MAX_RETRY_ROUNDS", "30"))


# ── 工具加载 ──────────────────────────────────────────

def load_tools() -> dict:
    import yaml
    with open(CONFIG_DIR / "tools.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {t["name"]: t for t in data["tools"]}


def load_system_prompt(short: bool = False) -> str:
    import yaml
    with open(CONFIG_DIR / "system_prompt.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["training_system_prompt"].strip()


def load_tools_by_category() -> dict:
    """按类别分组工具"""
    import yaml
    with open(CONFIG_DIR / "tools.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cats = {}
    for t in data["tools"]:
        cat = t.get("category", "other")
        if cat not in cats:
            cats[cat] = []
        cats[cat].append(t)
    return cats


def tool_to_text(tool: dict) -> str:
    p = tool["parameters"]
    params_str = ", ".join(
        f'{k}({v["type"]},{"必填" if v.get("required") else "可选"})'
        for k, v in p.items()
    )
    return f'{tool["name"]} - {tool["description"]}\n     参数: {params_str}'


# ── API 调用 ──────────────────────────────────────────

def call_llm(prompt: str) -> Optional[str]:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.85,
            max_tokens=8192,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"  ⚠ API 失败: {e}", file=sys.stderr)
        return None


def extract_json_array(text: str) -> Optional[list]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    m = re.search(r'\[[\s\S]*\]', text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ── 单工具数据生成 ────────────────────────────────────

def build_single_gen_prompt(tool: dict, system_prompt: str, num: int) -> str:
    tool_text = tool_to_text(tool)
    return f"""你是一个训练数据生成器。为以下工具调用任务生成{num}条训练样本。

## 目标工具
{tool_text}

## 系统提示词（训练时模型收到的）
{system_prompt}

## 任务
生成{num}条用户可能的自然语言输入，以及对应的正确JSON工具调用输出。

## 多样性要求
1. 简短直白（"北京天气怎么样"）
2. 口语化（"诶帮我看看明天深圳下不下雨"）
3. 含干扰信息（"我下周要出差，顺带帮我看下上海天气"）
4. 不同措辞表达同一意图
5. 包含与相近工具易混淆的表述（如用"搜新闻"语气搜普通内容，或反之）

## 输出格式
严格只输出一个JSON数组，不要markdown代码块，不要解释：

[{{"input": "用户输入", "output": {{"tool": "工具名", "parameters": {{...}} }} }}]"""


def validate_single_sample(sample: dict, tool_name: str, tool_def: dict) -> bool:
    if not isinstance(sample, dict):
        return False
    if "input" not in sample or "output" not in sample:
        return False
    output = sample["output"]
    if not isinstance(output, dict):
        return False
    if output.get("tool") != tool_name:
        return False
    params = output.get("parameters", {})
    if not isinstance(params, dict):
        return False
    for pname, pinfo in tool_def["parameters"].items():
        if pinfo.get("required") and pname not in params:
            return False
    return True


def generate_tool_dataset(tool_name: str, tool_def: dict,
                          system_prompt: str, total: int) -> list:
    samples = []
    round_idx = 0
    print(f"\n{'='*60}")
    print(f"🔧 单工具: {tool_name} → {total} 条")
    print(f"{'='*60}")
    while len(samples) < total and round_idx < MAX_RETRY_ROUNDS:
        remaining = total - len(samples)
        n = min(BATCH_SIZE, remaining)
        round_idx += 1
        print(f"  第{round_idx:2d}轮: 请求{n}条 (缺{remaining})...", end=" ", flush=True)
        prompt = build_single_gen_prompt(tool_def, system_prompt, n)
        raw = call_llm(prompt)
        if raw is None:
            print("❌")
            time.sleep(SLEEP_SEC)
            continue
        parsed = extract_json_array(raw)
        if parsed is None:
            print(f"❌ 解析失败")
            time.sleep(SLEEP_SEC)
            continue
        valid = 0
        for s in parsed:
            if len(samples) >= total:
                break
            if validate_single_sample(s, tool_name, tool_def):
                samples.append(s)
                valid += 1
        print(f"✅ {valid}/{n}")
        time.sleep(SLEEP_SEC)
    if len(samples) < total:
        print(f"  ⚠ {tool_name}: 仅生成 {len(samples)}/{total}", file=sys.stderr)
    print(f"  📊 {tool_name}: {len(samples)} 条")
    return samples


# ── 多调用场景数据生成 ────────────────────────────────

def build_multi_gen_prompt(tools_by_cat: dict, system_prompt: str, num: int) -> str:
    """构建多调用数据生成 prompt，展示相近工具组合示例"""
    cat_tools = []
    for cat, tools in tools_by_cat.items():
        names = [t["name"] for t in tools]
        cat_tools.append(f"  {cat}: {', '.join(names)}")
    cat_str = "\n".join(cat_tools)
    return f"""你是一个训练数据生成器。生成{num}条需要调用多个（2~4个）工具的复杂用户请求。

## 可用工具（按类别分组）
{cat_str}

## 系统提示词（训练时收到的）
{system_prompt}

## 要求
1. 每条请求应自然地需要调用**2~4个**不同（或相近）的工具来完成
2. 优先使用**同一大类中的相近工具**（如: get_weather+get_forecast, read_file+copy_file, translate_text+paraphrase）
3. 也可跨大类组合（如: web_search+translate_text, calculator+unit_converter）
4. 输出必须按照用户请求中工具出现的顺序排列

## 多样性要求
- 用户可能一次性提出所有需求（"帮我查北京天气和明天预报"）
- 用户可能逐步补充需求（"查下北京天气...顺便帮我搜下故宫门票"）
- 用户可能描述一个工作流（"读取config.json，复制到backup.json，然后删掉tmp.log"）

## 输出格式
严格只输出一个JSON数组：
[{{"input": "用户输入", "output": [{{"tool": "...", "parameters": {{...}}}}, ...]}}]"""


def validate_multi_sample(sample: dict, tools: dict) -> bool:
    """校验多调用样本"""
    if not isinstance(sample, dict):
        return False
    if "input" not in sample or "output" not in sample:
        return False
    output = sample["output"]
    if not isinstance(output, list) or len(output) < 2:
        return False
    for call in output:
        if not isinstance(call, dict):
            return False
        tool_name = call.get("tool")
        if tool_name is None:
            return False
        if tool_name not in tools:
            return False
        params = call.get("parameters", {})
        if not isinstance(params, dict):
            return False
        tool_def = tools[tool_name]
        for pname, pinfo in tool_def["parameters"].items():
            if pinfo.get("required") and pname not in params:
                return False
    # 至少有两个不同的工具
    tool_names = [c["tool"] for c in output]
    if len(set(tool_names)) < 2:
        return False
    return True


def generate_multi_dataset(total: int) -> list:
    """生成多调用场景样本"""
    tools = load_tools()
    tools_by_cat = load_tools_by_category()
    system_prompt = load_system_prompt()
    samples = []
    round_idx = 0
    print(f"\n{'='*60}")
    print(f"🔗 多调用场景 → {total} 条")
    print(f"{'='*60}")
    while len(samples) < total and round_idx < MAX_RETRY_ROUNDS:
        remaining = total - len(samples)
        n = min(BATCH_SIZE, remaining)
        round_idx += 1
        print(f"  第{round_idx:2d}轮: 请求{n}条 (缺{remaining})...", end=" ", flush=True)
        prompt = build_multi_gen_prompt(tools_by_cat, system_prompt, n)
        raw = call_llm(prompt)
        if raw is None:
            print("❌")
            time.sleep(SLEEP_SEC)
            continue
        parsed = extract_json_array(raw)
        if parsed is None:
            print("❌ 解析失败")
            time.sleep(SLEEP_SEC)
            continue
        valid = 0
        for s in parsed:
            if len(samples) >= total:
                break
            if validate_multi_sample(s, tools):
                samples.append(s)
                valid += 1
        print(f"✅ {valid}/{n}")
        time.sleep(SLEEP_SEC)
    if len(samples) < total:
        print(f"  ⚠ 多调用: 仅生成 {len(samples)}/{total}", file=sys.stderr)
    print(f"  📊 多调用: {len(samples)} 条")
    return samples


# ── 负样本 ────────────────────────────────────────────

def generate_negative_samples(system_prompt: str, total: int) -> list:
    samples = []
    round_idx = 0
    print(f"\n  🚫 负样本 (no-tool) → {total} 条")
    while len(samples) < total and round_idx < MAX_RETRY_ROUNDS:
        remaining = total - len(samples)
        n = min(BATCH_SIZE, remaining)
        round_idx += 1
        print(f"  第{round_idx:2d}轮: 请求{n}条 (缺{remaining})...", end=" ", flush=True)
        prompt = f"""生成{n}条不需要调用工具的日常对话输入。模型应返回{{"tool": null, "parameters": {{}}}}。

## 系统提示词（供参考上下文）
{system_prompt}

## 要求
用户输入应为：闲聊、问候、感受表达、超出工具范围的请求等。

## 输出格式
[{{"input": "用户输入", "output": {{"tool": null, "parameters": {{}}}} }}]"""

        raw = call_llm(prompt)
        if raw is None:
            print("❌")
            time.sleep(SLEEP_SEC)
            continue
        parsed = extract_json_array(raw)
        if parsed is None:
            print("❌ 解析失败")
            time.sleep(SLEEP_SEC)
            continue
        valid = 0
        for s in parsed:
            if len(samples) >= total:
                break
            if isinstance(s, dict) and "input" in s:
                out = s.get("output", {})
                if isinstance(out, dict) and out.get("tool") is None:
                    samples.append(s)
                    valid += 1
        print(f"✅ {valid}/{n}")
        time.sleep(SLEEP_SEC)
    return samples


# ── 持久化 ────────────────────────────────────────────

def save_samples(name: str, samples: list):
    path = RAW_DIR / f"{name}_samples.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"  💾 已保存: {path} ({len(samples)} 条)")


def save_merged_dataset(all_samples: list, system_prompt: str):
    path = RAW_DIR / "all_training_data.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in all_samples:
            output_val = s["output"]
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": s["input"]},
                    {"role": "assistant", "content": json.dumps(output_val, ensure_ascii=False)},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\n💾 合并数据集: {path} ({len(all_samples)} 条)")


# ── 已存样本加载 ──────────────────────────────────────

def load_existing_samples(name: str) -> list:
    path = RAW_DIR / f"{name}_samples.jsonl"
    if not path.exists():
        return []
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return samples


# ── CLI ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Tool Calling 数据集生成器 v2")
    parser.add_argument("--tool", default="all", help="工具名 或 'all'")
    parser.add_argument("--samples", type=int, default=150, help="每工具条数")
    parser.add_argument("--multi-samples", type=int, default=0, help="多调用场景条数（0=自动 = 单工具总数）")
    parser.add_argument("--multi-only", action="store_true", help="只生成多调用场景")
    parser.add_argument("--dry-run", action="store_true", help="预览")
    args = parser.parse_args()

    tools = load_tools()
    system_prompt = load_system_prompt()
    multi_samples_target = args.multi_samples

    # ── 单工具生成 ──
    if args.multi_only:
        tool_samples = []
    elif args.dry_run:
        # 仅预览 prompt
        if args.tool != "all" and args.tool in tools:
            target_tools = {args.tool: tools[args.tool]}
        else:
            target_tools = tools
        for name, tdef in target_tools.items():
            prompt = build_single_gen_prompt(tdef, system_prompt, 5)
            print(f"\n{'='*60}")
            print(f"📝 DRY RUN: {name}")
            print(f"{'='*60}")
            print(prompt[:500] + "...")
        # 也预览多调用 prompt
        tools_by_cat = load_tools_by_category()
        multi_prompt = build_multi_gen_prompt(tools_by_cat, system_prompt, 5)
        print(f"\n{'='*60}")
        print(f"📝 DRY RUN: multi_call")
        print(f"{'='*60}")
        print(multi_prompt[:500] + "...")
        return
    else:
        target_tools = {args.tool: tools[args.tool]} if args.tool != "all" and args.tool in tools else tools
        tool_samples = []
        for name, tdef in target_tools.items():
            existing = load_existing_samples(name)
            current = len(existing)
            target = args.samples
            print(f"\n📁 {name}: 现有 {current}/{target}")
            if current >= target:
                final = existing[:target]
                print(f"  ✅ 已满足")
            else:
                need = target - current
                print(f"  ➕ 需补 {need} 条")
                new = generate_tool_dataset(name, tdef, system_prompt, need)
                final = existing + new
            save_samples(name, final)
            tool_samples.extend(final)

    # 自动计算多调用目标：50% 总量
    if multi_samples_target <= 0:
        if args.multi_only:
            # 先看看已有单工具总数
            single_total = sum(len(load_existing_samples(t)) for t in tools)
            multi_samples_target = single_total
        else:
            total_single = len(tool_samples)
            multi_samples_target = total_single  # 50/50

    # ── 多调用生成 ──
    existing_multi = load_existing_samples("_multi_call")
    current_multi = len(existing_multi)
    print(f"\n🔗 多调用: 现有 {current_multi}/{multi_samples_target}")
    if current_multi >= multi_samples_target:
        multi_samples = existing_multi[:multi_samples_target]
        print(f"  ✅ 已满足")
    else:
        need_multi = multi_samples_target - current_multi
        print(f"  ➕ 需补 {need_multi} 条")
        new_multi = generate_multi_dataset(need_multi)
        multi_samples = existing_multi + new_multi
    save_samples("_multi_call", multi_samples)

    # ── 负样本 ──
    neg_target = max(args.samples // 5, 60)
    existing_neg = load_existing_samples("_no_tool")
    neg_current = len(existing_neg)
    print(f"\n🚫 负样本: 现有 {neg_current}/{neg_target}")
    if neg_current >= neg_target:
        neg_samples = existing_neg[:neg_target]
        print(f"  ✅ 已满足")
    else:
        need_neg = neg_target - neg_current
        print(f"  ➕ 需补 {need_neg} 条")
        neg_samples = existing_neg + generate_negative_samples(system_prompt, need_neg)
    save_samples("_no_tool", neg_samples)

    # ── 合并 ──
    all_samples = tool_samples + multi_samples + neg_samples
    print(f"\n📊 总计: {len(all_samples)} 条")
    print(f"    单工具: {len(tool_samples)} ({len(tool_samples)/len(all_samples)*100:.0f}%)")
    print(f"    多调用: {len(multi_samples)} ({len(multi_samples)/len(all_samples)*100:.0f}%)")
    print(f"    负样本: {len(neg_samples)}")

    save_merged_dataset(all_samples, system_prompt)
    print("✅ 全部完成!")


if __name__ == "__main__":
    main()
