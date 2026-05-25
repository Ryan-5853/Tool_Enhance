"""
报告生成器 — 汇总四种方法的评测结果，输出对比报告

输出:
  - 控制台表格 + 分析文字
  - results/summary.json (结构化数据，方便后续画图)
  - results/{method}_eval.json (单方法详细结果)
"""

import json
from pathlib import Path
from typing import Dict, List


def generate_report(
    run_dir: Path,
    all_results: Dict[str, dict],
    method_order: List[str] = None,
):
    """
    生成对比报告。

    Args:
        run_dir: train/runs/{run_id}/
        all_results: {"bare": {...}, "full": {...}, "lora": {...}, "dora": {...}}
    """
    if method_order is None:
        method_order = ["bare", "full", "lora", "dora"]

    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── 保存单方法详情 ──
    for method, result in all_results.items():
        fpath = results_dir / f"{method}_eval.json"
        fpath.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    # ── 构建汇总 ──
    summary = build_summary(all_results, method_order)

    # 保存汇总
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # ── 打印报告 ──
    print_report(summary, all_results, method_order)

    print(f"\n📂 报告已保存: {results_dir}/")
    print(f"   summary.json          - 汇总对比")
    print(f"   bare/full/lora/dora_eval.json - 单方法详情")


def build_summary(all_results: dict, method_order: list) -> dict:
    """构建对比汇总"""
    summary = {"methods": {}, "comparison": {}}

    for method in method_order:
        r = all_results.get(method, {})
        s = r.get("strict", {})
        f = r.get("fuzzy", {})

        summary["methods"][method] = {
            "tool_accuracy": s.get("tool_accuracy", 0),
            "param_exact_match": s.get("param_exact_match", 0),
            "param_semantic_match": f.get("param_semantic_match", 0),
            "required_param_recall": f.get("required_param_recall", 0),
            "json_valid_rate": s.get("json_valid_rate", 0),
            "format_clean_rate": s.get("format_clean_rate", 0),
            "total_samples": r.get("total_samples", 0),
            "total_errors": r.get("total_errors", 0),
        }

    # 计算提升
    bare = summary["methods"].get("bare", {})
    bare_ta = bare.get("tool_accuracy", 0)
    for method in method_order:
        if method == "bare":
            continue
        m = summary["methods"][method]
        m["tool_accuracy_delta"] = m["tool_accuracy"] - bare_ta
        m["tool_accuracy_relative_gain"] = (
            (m["tool_accuracy"] - bare_ta) / bare_ta * 100 if bare_ta > 0 else 0
        )

    return summary


def print_report(summary: dict, all_results: dict, method_order: list):
    """打印格式化的对比报告"""

    # ── 表头 ──
    print("\n" + "=" * 85)
    print("                    📊 四种方法评测对比报告")
    print("=" * 85)

    # ── Level 1: 严格指标 ──
    print("\n── Level 1: 严格匹配 ──────────────────────────────────────")
    header = f"{'指标':<24s}"
    for m in method_order:
        header += f" {m:>12s}"
    print(header)
    print("-" * 85)

    metrics_l1 = [
        ("Tool 选择准确率", "tool_accuracy", "{:.1%}"),
        ("参数精确匹配率", "param_exact_match", "{:.1%}"),
        ("JSON 合法率", "json_valid_rate", "{:.1%}"),
        ("格式纯净率", "format_clean_rate", "{:.1%}"),
    ]

    for name, key, fmt in metrics_l1:
        row = f"  {name:<22s}"
        for method in method_order:
            val = summary["methods"][method][key]
            row += f" {fmt.format(val):>12s}"
        print(row)

    # ── Level 2: 模糊指标 ──
    print("\n── Level 2: 模糊匹配 ──────────────────────────────────────")
    header = f"{'指标':<24s}"
    for m in method_order:
        header += f" {m:>12s}"
    print(header)
    print("-" * 85)

    metrics_l2 = [
        ("参数语义匹配率", "param_semantic_match", "{:.1%}"),
        ("必填参数召回率", "required_param_recall", "{:.1%}"),
    ]

    for name, key, fmt in metrics_l2:
        row = f"  {name:<22s}"
        for method in method_order:
            val = summary["methods"][method][key]
            row += f" {fmt.format(val):>12s}"
        print(row)

    # ── 分组公平性 ──
    print("\n── 分组公平性 ───────────────────────────────────────────")
    for method in method_order:
        r = all_results.get(method, {})
        breakdowns = r.get("breakdowns", {})
        sample_types = breakdowns.get("sample_type", {})
        length_buckets = breakdowns.get("length_bucket", {})
        if not sample_types and not length_buckets:
            continue

        st_parts = []
        for key in ["single_call", "multi_call", "no_tool"]:
            item = sample_types.get(key)
            if item:
                st_parts.append(f"{key}={item.get('tool_accuracy', 0):.1%}")
        lb_parts = []
        for key in ["len_0_32", "len_33_64", "len_65_128", "len_129_plus"]:
            item = length_buckets.get(key)
            if item:
                lb_parts.append(f"{key}={item.get('tool_accuracy', 0):.1%}")
        print(f"  {method:6s}: " + " | ".join(st_parts + lb_parts))

    # ── 提升幅度 ──
    print("\n── 相对裸模型提升 ─────────────────────────────────────────")
    for method in ["full", "lora", "dora"]:
        m = summary["methods"][method]
        delta = m.get("tool_accuracy_delta", 0)
        gain = m.get("tool_accuracy_relative_gain", 0)
        ta = m.get("tool_accuracy", 0)
        print(f"  {method:6s}: Tool准确率 {ta:.1%} | 绝对提升 {delta:+.1%} | 相对提升 {gain:+.1f}%")

    # ── 格式违规分析 ──
    print("\n── 格式违规分布 ──────────────────────────────────────────")
    for method in method_order:
        r = all_results.get(method, {})
        violations = r.get("violations", {})
        total = r.get("total_samples", 0)
        if not violations:
            continue
        parts = [f"  {method:6s}: "]
        for vtype in ["clean", "markdown", "extra_text", "invalid_json", "empty"]:
            count = violations.get(vtype, 0)
            if count > 0:
                pct = count / total * 100 if total > 0 else 0
                parts.append(f"{vtype}={count}({pct:.0f}%) ")
        print("".join(parts))

    # ── 工具混淆矩阵 ──
    print("\n── 工具选择错误分析（Top-5 混淆对）────────────────────────")
    for method in method_order:
        r = all_results.get(method, {})
        confusion = r.get("tool_confusion", {})
        if not confusion:
            continue
        # 筛选出 gt!=pred 的
        errors = {k: v for k, v in confusion.items() if k.split("', '")[0] != k.split("', '")[1]}
        top = sorted(errors.items(), key=lambda x: -x[1])[:5]
        if not top:
            print(f"  {method:6s}: 无工具选择错误")
            continue
        print(f"  {method:6s}:")
        for pair, count in top:
            # pair = "('tool_a', 'tool_b')"
            parts = pair.strip("()").split(", ")
            gt = parts[0].strip("'")
            pred = parts[1].strip("'") if len(parts) > 1 else "?"
            print(f"          {gt} → {pred} ({count}次)")

    # ── 错误样例 ──
    print("\n── 错误样例（各方法最多 3 条）─────────────────────────────")
    for method in method_order:
        r = all_results.get(method, {})
        errors = r.get("error_cases", [])[:3]
        if not errors:
            continue
        print(f"\n  [{method}]")
        for e in errors:
            print(f"    输入: {e['input'][:60]}")
            print(f"    期望: {json.dumps(e['gt'], ensure_ascii=False)[:80]}")
            print(f"    预测: {json.dumps(e['pred'], ensure_ascii=False)[:80]}")
            print()
