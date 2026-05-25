"""
评测指标 v2 — 支持单调用和多调用格式

单调用: {"tool": "...", "parameters": {...}}
多调用: [{"tool": "...", "parameters": {...}}, ...]

三层评估:
  严格: 所有调用完全匹配（工具名+参数）
  模糊: 工具名正确 + 参数语义等价
  召回: 必填参数覆盖率

v2.1: 可选参数 leniency — 可选参数缺失/超量不计入 param exact match 错误
"""

import json
import re
import math
from collections import Counter, defaultdict
from typing import Dict, Any, Optional, Tuple, Union, List, Set


# ── 格式解析 ──────────────────────────────────────────

def normalize_value(val: Any) -> str:
    s = str(val).strip().lower()
    try:
        num = float(s)
        if num == int(num):
            return str(int(num))
        return f"{num:.4f}"
    except ValueError:
        pass
    s = re.sub(r"\s+", " ", s)
    return s


def canonicalize_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): canonicalize_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, list):
        return [canonicalize_value(v) for v in val]
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        s = normalize_value(val)
        return s
    return normalize_value(val)


def expressions_equivalent(a: str, b: str) -> bool:
    try:
        return math.isclose(eval(a), eval(b), rel_tol=1e-9)
    except Exception:
        return normalize_value(a) == normalize_value(b)


def extract_json(raw: str) -> Tuple[Optional[Union[dict, list]], str]:
    raw = raw.strip()
    if not raw:
        return None, "empty"
    try:
        return json.loads(raw), "clean"
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if m:
        inner = m.group(1).strip()
        try:
            return json.loads(inner), "markdown"
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        obj_str = m.group(0)
        code = "extra_text" if obj_str != raw else "invalid_json"
        try:
            return json.loads(obj_str), code
        except json.JSONDecodeError:
            pass
    m = re.search(r"\[[\s\S]*\]", raw)
    if m:
        arr_str = m.group(0)
        code = "extra_text" if arr_str != raw else "invalid_json"
        try:
            return json.loads(arr_str), code
        except json.JSONDecodeError:
            pass
    return None, "invalid_json"


def normalize_calls(parsed: Union[dict, list]) -> list:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []


# ── 可选参数配置（从 tools.yaml 加载）──────────────────

def load_optional_params(tools_path: str = None) -> dict:
    """
    返回 {tool_name: {param_name}} 的可选参数字典。
    从 tools.yaml 读取所有工具的 optional parameters。
    """
    if tools_path is None:
        import os
        tools_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs", "tools.yaml")
    try:
        import yaml
        with open(tools_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        result = {}
        for t in data.get("tools", []):
            opt = {k for k, v in t["parameters"].items() if not v.get("required")}
            result[t["name"]] = opt
        return result
    except Exception:
        return {}


def load_tool_param_specs(tools_path: str = None) -> dict:
    """
    返回 {tool_name: {"required": set(...), "optional": set(...)}}
    """
    if tools_path is None:
        import os
        tools_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs", "tools.yaml")
    try:
        import yaml
        with open(tools_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        result = {}
        for t in data.get("tools", []):
            required = {k for k, v in t["parameters"].items() if v.get("required")}
            optional = {k for k, v in t["parameters"].items() if not v.get("required")}
            result[t["name"]] = {"required": required, "optional": optional}
        return result
    except Exception:
        return {}


# ── 参数比较（带可选参数 leniency）─────────────────────

def params_match_exact(
    pred_params: dict, gt_params: dict,
    optional_params: Set[str] = None
) -> bool:
    """
    参数精确匹配，但跳过仅一侧出现的可选参数。
    - 必填参数必须双方都有且值一致
    - 可选参数仅当双方都提供时才比较值
    - 一侧缺可选参数不视为错误
    """
    if optional_params is None:
        optional_params = set()

    all_keys = set(pred_params.keys()) | set(gt_params.keys())

    for key in all_keys:
        pv = pred_params.get(key)
        gv = gt_params.get(key)

        # 参数只出现在一侧的情况
        if pv is None:
            # GT 有值但 pred 无 → 如果这是可选参数，跳过
            if key in optional_params:
                continue
            # 否则是必填缺失 → 错误
            return False
        if gv is None:
            # Pred 有值但 GT 无 → 如果是可选参数，跳过
            if key in optional_params:
                continue
            # 否则是多余的必填 → 仍然当作错误（模型捏造了字段）
            return False

        # 双方都有，直接比较值
        if canonicalize_value(pv) != canonicalize_value(gv):
            return False

    return True


def params_match_semantic(
    pred_params: dict, gt_params: dict,
    tool_name: str = "",
    optional_params: Set[str] = None
) -> Tuple[bool, dict]:
    """
    参数语义匹配，跳过仅一侧出现的可选参数。
    支持 calculator 表达式等价比较。
    """
    if optional_params is None:
        optional_params = set()

    all_keys = set(pred_params.keys()) | set(gt_params.keys())
    matched = 0
    total = 0
    details = {}

    for key in all_keys:
        pv = pred_params.get(key)
        gv = gt_params.get(key)

        # 单侧出现可选参数：跳过
        if pv is None and key in optional_params:
            continue
        if gv is None and key in optional_params:
            continue

        total += 1

        if pv is None or gv is None:
            details[key] = "missing"
            continue

        if tool_name == "calculator" and key == "expression":
            if expressions_equivalent(str(pv), str(gv)):
                matched += 1
            else:
                details[key] = f"{pv} != {gv}"
        else:
            if canonicalize_value(pv) == canonicalize_value(gv):
                matched += 1
            else:
                details[key] = f"{pv} != {gv}"

    return matched == total, details


# ── 单调用比较（旧接口，保留兼容）─────────────────────

def single_call_exact(pred: dict, gt: dict, optional_params: Set[str] = None) -> bool:
    if pred.get("tool") != gt.get("tool"):
        return False
    return params_match_exact(
        pred.get("parameters", {}), gt.get("parameters", {}),
        optional_params
    )


def single_call_semantic(pred: dict, gt: dict, optional_params: Set[str] = None) -> Tuple[bool, dict]:
    if pred.get("tool") != gt.get("tool"):
        return False, {"error": "tool_mismatch"}
    return params_match_semantic(
        pred.get("parameters", {}), gt.get("parameters", {}),
        str(gt.get("tool", "")),
        optional_params
    )


def single_required_recall(pred: dict, gt: dict, required_keys: Set[str]) -> Tuple[int, int]:
    """必填参数 key 级别的召回（严格按 schema required 字段）"""
    pred_params = pred.get("parameters", {})
    required = set(required_keys)
    present = set(pred_params.keys())
    recalled = len(required & present)
    return recalled, len(required)


def _sample_kind(gt_calls: list) -> str:
    if len(gt_calls) > 1:
        return "multi_call"
    if len(gt_calls) == 1 and gt_calls[0].get("tool") is None:
        return "no_tool"
    return "single_call"


def _length_bucket(text: str) -> str:
    length = len(text)
    if length <= 32:
        return "len_0_32"
    if length <= 64:
        return "len_33_64"
    if length <= 128:
        return "len_65_128"
    return "len_129_plus"


def _init_group_stats() -> dict:
    return {
        "samples": 0,
        "tool_correct": 0,
        "param_exact": 0,
        "json_valid": 0,
        "format_clean": 0,
    }


# ── 综合评测 ──────────────────────────────────────────

def evaluate_samples(
    predictions: list[dict],
    ground_truths: list[Union[dict, list]],
    tool_optional_params: Optional[dict] = None,
) -> dict:
    """
    对一组预测结果计算所有指标。

    Args:
        predictions: [{"raw_output": "...", "input": "..."}, ...]
        ground_truths: [{"tool": "...", ...} | [{"tool": "...", ...}, ...], ...]
        tool_optional_params: {tool_name: {optional_param_names}}，自动加载 tools.yaml
    """
    if tool_optional_params is None:
        tool_optional_params = load_optional_params()
    tool_specs = load_tool_param_specs()

    n = len(predictions)
    n_calls_gt = 0
    n_calls_pred = 0

    correct_tool = 0
    correct_param_strict = 0
    correct_param_fuzzy = 0
    json_valid_count = 0
    format_clean_count = 0

    tool_correct_calls = 0
    total_calls = 0
    param_exact_calls = 0

    required_param_total = 0
    required_param_recalled = 0

    violation_counts = {}
    tool_confusion = {}
    error_cases = []

    multi_call_count = 0
    multi_tool_correct = 0
    partial_tool_correct = 0
    multi_pairs = []

    sample_type_breakdown = defaultdict(_init_group_stats)
    length_breakdown = defaultdict(_init_group_stats)

    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        raw = pred.get("raw_output", "")
        parsed, violation = extract_json(raw)
        sample_multi = isinstance(gt, list)

        gt_calls = normalize_calls(gt)
        pred_calls = normalize_calls(parsed) if parsed is not None else []
        kind = _sample_kind(gt_calls)
        bucket = _length_bucket(pred.get("input", ""))

        n_calls_gt += len(gt_calls)
        n_calls_pred += len(pred_calls)

        if parsed is not None:
            json_valid_count += 1
            sample_type_breakdown[kind]["json_valid"] += 1
            length_breakdown[bucket]["json_valid"] += 1
        violation_counts[violation] = violation_counts.get(violation, 0) + 1
        if violation == "clean":
            format_clean_count += 1
            sample_type_breakdown[kind]["format_clean"] += 1
            length_breakdown[bucket]["format_clean"] += 1

        max_calls = max(len(gt_calls), len(pred_calls))
        sample_all_tool_correct = True
        sample_all_strict = True

        for j in range(max_calls):
            gt_call = gt_calls[j] if j < len(gt_calls) else {"tool": None, "parameters": {}}
            pred_call = pred_calls[j] if j < len(pred_calls) else {"tool": None, "parameters": {}}

            total_calls += 1
            gt_tool = gt_call.get("tool")
            pred_tool = pred_call.get("tool")

            # 获取该工具的可选参数集
            opt_set = tool_optional_params.get(str(gt_tool) if gt_tool else "", set())

            # Tool 准确率
            tool_match = (pred_tool == gt_tool)
            if tool_match:
                tool_correct_calls += 1
            else:
                sample_all_tool_correct = False
                sample_all_strict = False

            # 混淆矩阵
            key = (str(gt_tool), str(pred_tool))
            tool_confusion[key] = tool_confusion.get(key, 0) + 1

            # 参数精确匹配（带可选参数 leniency）
            if pred_tool == gt_tool and pred_tool is not None:
                param_exact = params_match_exact(
                    pred_call.get("parameters", {}),
                    gt_call.get("parameters", {}),
                    opt_set
                )
            else:
                param_exact = False

            if param_exact:
                param_exact_calls += 1
            else:
                sample_all_strict = False

            # 语义匹配
            if pred_tool == gt_tool and pred_tool is not None:
                fuzzy_ok, _ = params_match_semantic(
                    pred_call.get("parameters", {}),
                    gt_call.get("parameters", {}),
                    str(gt_tool),
                    opt_set
                )
                if fuzzy_ok:
                    correct_param_fuzzy += 1

            # 必填参数召回
            if pred_tool == gt_tool and pred_tool is not None:
                required_keys = tool_specs.get(str(gt_tool), {}).get("required", set())
                recalled, required = single_required_recall(pred_call, gt_call, required_keys)
                required_param_recalled += recalled
                required_param_total += required

        # 样本级统计
        if sample_multi:
            multi_call_count += 1
            parsed_tool_names = [c.get("tool") for c in pred_calls if c.get("tool")]
            gt_tool_names = [c.get("tool") for c in gt_calls if c.get("tool")]
            if parsed_tool_names == gt_tool_names:
                multi_tool_correct += 1
            elif any(t in parsed_tool_names for t in gt_tool_names):
                partial_tool_correct += 1
            multi_pairs.append((gt_calls, pred_calls))

        if sample_multi:
            if sample_all_strict:
                correct_param_strict += 1
            if sample_all_tool_correct:
                correct_tool += 1
        else:
            if len(gt_calls) == 1 and len(pred_calls) == 1:
                gtc = gt_calls[0]
                pp = pred_calls[0]
                if gtc.get("tool") == pp.get("tool"):
                    correct_tool += 1
                opt_set = tool_optional_params.get(str(gtc.get("tool") if gtc.get("tool") else ""), set())
                if single_call_exact(pp, gtc, opt_set):
                    correct_param_strict += 1

        sample_type_breakdown[kind]["samples"] += 1
        length_breakdown[bucket]["samples"] += 1
        if sample_all_tool_correct:
            sample_type_breakdown[kind]["tool_correct"] += 1
            length_breakdown[bucket]["tool_correct"] += 1
        if sample_all_strict:
            sample_type_breakdown[kind]["param_exact"] += 1
            length_breakdown[bucket]["param_exact"] += 1

        # 错误收集
        if not sample_all_strict and not (
            len(gt_calls) == 1 and len(pred_calls) == 0 and gt_calls[0].get("tool") is None
        ):
            error_cases.append({
                "index": i,
                "input": pred.get("input", "?")[:80],
                "gt": gt_calls[:3],
                "pred": pred_calls[:3],
                "tool_correct": sample_all_tool_correct,
                "violation": violation,
            })

    multi_metrics = {}
    if multi_call_count > 0:
        multi_metrics = {
            "multi_call_samples": multi_call_count,
            "multi_all_correct": multi_tool_correct,
            "multi_partial_correct": partial_tool_correct,
            "multi_all_correct_rate": multi_tool_correct / multi_call_count if multi_call_count else 0,
            "multi_partial_rate": partial_tool_correct / multi_call_count if multi_call_count else 0,
        }

        # 额外的集合级统计，减少“仅因顺序不同就全错”的偏置
        set_precision_total = 0
        set_recall_total = 0
        set_f1_total = 0
        ordered_len_match = 0
        for gt_calls, pred_calls in multi_pairs:
            gt_counter = Counter(c.get("tool") for c in gt_calls if c.get("tool"))
            pred_counter = Counter(c.get("tool") for c in pred_calls if c.get("tool"))
            tp = sum(min(gt_counter[t], pred_counter.get(t, 0)) for t in gt_counter)
            pred_total = sum(pred_counter.values())
            gt_total = sum(gt_counter.values())
            precision = tp / pred_total if pred_total else 0
            recall = tp / gt_total if gt_total else 0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0
            set_precision_total += precision
            set_recall_total += recall
            set_f1_total += f1
            if len(pred_calls) == len(gt_calls):
                ordered_len_match += 1

        multi_metrics.update({
            "multi_tool_set_precision": set_precision_total / multi_call_count if multi_call_count else 0,
            "multi_tool_set_recall": set_recall_total / multi_call_count if multi_call_count else 0,
            "multi_tool_set_f1": set_f1_total / multi_call_count if multi_call_count else 0,
            "multi_call_length_match_rate": ordered_len_match / multi_call_count if multi_call_count else 0,
        })

    results = {
        "total_samples": n,
        "total_gt_calls": n_calls_gt,
        "total_pred_calls": n_calls_pred,

        "strict": {
            "tool_accuracy": correct_tool / n if n > 0 else 0,
            "param_exact_match": correct_param_strict / n if n > 0 else 0,
            "json_valid_rate": json_valid_count / n if n > 0 else 0,
            "format_clean_rate": format_clean_count / n if n > 0 else 0,
            "tool_correct_count": correct_tool,
            "param_exact_count": correct_param_strict,
        },

        "fuzzy": {
            "tool_accuracy_call_level": tool_correct_calls / total_calls if total_calls > 0 else 0,
            "param_exact_call_level": param_exact_calls / total_calls if total_calls > 0 else 0,
            "param_semantic_match": correct_param_fuzzy / tool_correct_calls if tool_correct_calls > 0 else 0,
            "required_param_recall": (
                required_param_recalled / required_param_total
                if required_param_total > 0 else 0
            ),
            "total_calls": total_calls,
        },

        "multi_call": multi_metrics,
        "breakdowns": {
            "sample_type": {
                k: {
                    "samples": v["samples"],
                    "tool_accuracy": v["tool_correct"] / v["samples"] if v["samples"] else 0,
                    "param_exact_match": v["param_exact"] / v["samples"] if v["samples"] else 0,
                    "json_valid_rate": v["json_valid"] / v["samples"] if v["samples"] else 0,
                    "format_clean_rate": v["format_clean"] / v["samples"] if v["samples"] else 0,
                }
                for k, v in sample_type_breakdown.items()
            },
            "length_bucket": {
                k: {
                    "samples": v["samples"],
                    "tool_accuracy": v["tool_correct"] / v["samples"] if v["samples"] else 0,
                    "param_exact_match": v["param_exact"] / v["samples"] if v["samples"] else 0,
                }
                for k, v in length_breakdown.items()
            },
        },

        "violations": violation_counts,
        "tool_confusion": {str(k): v for k, v in tool_confusion.items()},
        "error_cases": error_cases[:30],
        "total_errors": len(error_cases),
    }

    return results
