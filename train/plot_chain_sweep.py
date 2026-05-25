#!/usr/bin/env python3
"""
为链式 sweep 绘制收敛曲线和评测指标趋势图。

默认适配 train/sweeps/sweep_20260512_2009 这类目录结构：
  - results.json: 每个 tag 的评测结果
  - 各 run 的 checkpoints/{method}/trainer_state.json: 本轮增量训练日志

输出:
  train/sweeps/<sweep_id>/plots/
    - convergence_lora_vs_dora.png
    - metrics/<metric>.png
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "train" / "runs"
SWEEPS_DIR = BASE_DIR / "train" / "sweeps"

METHODS = ("lora", "dora")
METHOD_COLORS = {
    "lora": "#1f77b4",
    "dora": "#d62728",
}
ROUND_PATTERN = re.compile(r"^(lora|dora)_r\d+_a\d+_e(\d+)$")

# 只绘制“成绩类”指标；跳过样本数量、原始明细和嵌套对象。
EXCLUDED_METRICS = {
    "total_samples",
    "total_calls",
    "multi_call_samples",
    "multi_all_correct",
    "multi_partial_correct",
    "violations",
}

METRIC_LABELS = {
    "tool_accuracy": "Tool Accuracy",
    "param_exact_match": "Param Exact Match",
    "format_clean_rate": "Format Clean Rate",
    "call_level_tool_acc": "Call-level Tool Accuracy",
    "call_level_param_em": "Call-level Param EM",
    "param_semantic_match": "Param Semantic Match",
    "required_param_recall": "Required Param Recall",
    "multi_all_correct_rate": "Multi-call All Correct Rate",
    "multi_partial_rate": "Multi-call Partial Rate",
    "multi_tool_set_precision": "Multi-tool Set Precision",
    "multi_tool_set_recall": "Multi-tool Set Recall",
    "multi_tool_set_f1": "Multi-tool Set F1",
    "multi_call_length_match_rate": "Multi-call Length Match Rate",
    "total_errors": "Total Errors",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot chain training sweep curves.")
    parser.add_argument(
        "--sweep-id",
        default="sweep_20260512_2009",
        help="Sweep directory name under train/sweeps.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional custom output directory. Defaults to <sweep>/plots.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def round_index(tag: str) -> int:
    match = ROUND_PATTERN.match(tag)
    if not match:
        raise ValueError(f"Unexpected tag format: {tag}")
    return int(match.group(2))


def collect_method_tags(results: dict, method: str) -> List[str]:
    tags = []
    for tag in results:
        match = ROUND_PATTERN.match(tag)
        if match and match.group(1) == method:
            tags.append(tag)
    return sorted(tags, key=round_index)


def extract_histories(log_history: Iterable[dict]) -> Tuple[List[dict], List[dict]]:
    train_points = []
    eval_points = []
    for item in log_history:
        if "loss" in item:
            train_points.append(item)
        if "eval_loss" in item:
            eval_points.append(item)
    return train_points, eval_points


def build_chain_series(results: dict, method: str) -> Tuple[List[dict], List[dict], List[Tuple[int, int]]]:
    """
    将每个 run 的“本轮增量日志”按真实执行顺序拼接成完整链式曲线。

    返回:
      train_series: [{"step": x, "loss": y, "round": r}, ...]
      eval_series:  [{"step": x, "eval_loss": y, "round": r}, ...]
      round_boundaries: [(round_idx, cumulative_last_step), ...]
    """
    train_series: List[dict] = []
    eval_series: List[dict] = []
    round_boundaries: List[Tuple[int, int]] = []
    cumulative_step = 0

    for tag in collect_method_tags(results, method):
        round_idx = round_index(tag)
        run_id = results[tag]["_meta"]["run_id"]
        state_path = RUNS_DIR / run_id / "checkpoints" / method / "trainer_state.json"
        trainer_state = load_json(state_path)
        train_points, eval_points = extract_histories(trainer_state.get("log_history", []))

        for item in train_points:
            train_series.append(
                {
                    "step": cumulative_step + int(item["step"]),
                    "loss": float(item["loss"]),
                    "round": round_idx,
                }
            )
        for item in eval_points:
            eval_series.append(
                {
                    "step": cumulative_step + int(item["step"]),
                    "eval_loss": float(item["eval_loss"]),
                    "round": round_idx,
                }
            )

        cumulative_step += int(trainer_state.get("global_step", 0))
        round_boundaries.append((round_idx, cumulative_step))

    return train_series, eval_series, round_boundaries


def slugify_metric(metric: str) -> str:
    return metric.lower().replace("/", "_")


def select_metrics(results: dict) -> List[str]:
    metrics = set()
    for method in METHODS:
        for tag in collect_method_tags(results, method):
            values = results[tag].get(method, {})
            for key, value in values.items():
                if key in EXCLUDED_METRICS:
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics.add(key)
    return sorted(metrics)


def is_rate_metric(metric: str, values: Iterable[float]) -> bool:
    if metric.endswith("_rate") or metric.endswith("_accuracy") or metric.endswith("_recall"):
        return True
    if metric.endswith("_precision") or metric.endswith("_f1") or metric.endswith("_match"):
        return True
    if metric in {
        "tool_accuracy",
        "param_exact_match",
        "format_clean_rate",
        "call_level_tool_acc",
        "call_level_param_em",
        "param_semantic_match",
        "required_param_recall",
    }:
        return True
    values = list(values)
    return bool(values) and all(0.0 <= v <= 1.0 for v in values)


def plot_convergence(results: dict, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 7))
    max_step = 0

    for method in METHODS:
        train_series, eval_series, boundaries = build_chain_series(results, method)
        color = METHOD_COLORS[method]

        train_x = [item["step"] for item in train_series]
        train_y = [item["loss"] for item in train_series]
        eval_x = [item["step"] for item in eval_series]
        eval_y = [item["eval_loss"] for item in eval_series]

        if train_x:
            ax.plot(train_x, train_y, color=color, linewidth=2.0, label=f"{method.upper()} train loss")
            max_step = max(max_step, train_x[-1])
        if eval_x:
            ax.plot(
                eval_x,
                eval_y,
                color=color,
                linewidth=2.0,
                linestyle="--",
                alpha=0.9,
                label=f"{method.upper()} eval loss",
            )
            max_step = max(max_step, eval_x[-1])

        for round_idx, boundary in boundaries[:-1]:
            ax.axvline(boundary, color=color, linestyle=":", linewidth=0.9, alpha=0.18)
            ax.text(
                boundary,
                ax.get_ylim()[1] if ax.lines else 0,
                f"{method.upper()} e{round_idx}",
                rotation=90,
                va="top",
                ha="right",
                fontsize=8,
                color=color,
                alpha=0.75,
            )

    ax.set_title("Chained Training Convergence: LoRA vs DoRA", fontsize=15)
    ax.set_xlabel("Cumulative Training Steps")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    ax.set_xlim(left=0, right=max_step * 1.01 if max_step else 1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def metric_series(results: dict, method: str, metric: str) -> Tuple[List[int], List[float]]:
    rounds = []
    values = []
    for tag in collect_method_tags(results, method):
        method_metrics = results[tag].get(method, {})
        if metric in method_metrics:
            rounds.append(round_index(tag))
            values.append(float(method_metrics[metric]))
    return rounds, values


def plot_metric_trends(results: dict, output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = select_metrics(results)
    generated = []

    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        all_values = []

        for method in METHODS:
            xs, ys = metric_series(results, method, metric)
            if not xs:
                continue
            all_values.extend(ys)
            ax.plot(
                xs,
                ys,
                marker="o",
                markersize=5,
                linewidth=2.0,
                color=METHOD_COLORS[method],
                label=method.upper(),
            )

        label = METRIC_LABELS.get(metric, metric)
        ax.set_title(f"{label} Across Training Rounds", fontsize=14)
        ax.set_xlabel("Training Round (target epoch)")
        ax.set_ylabel(label)
        ax.set_xticks(list(range(1, 11)))
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(frameon=False)

        if all_values and is_rate_metric(metric, all_values):
            ax.set_ylim(0.0, min(1.02, max(1.0, max(all_values) * 1.03)))
        elif all_values:
            y_min = min(all_values)
            y_max = max(all_values)
            if math.isclose(y_min, y_max):
                pad = max(0.05 * abs(y_max), 1.0)
            else:
                pad = (y_max - y_min) * 0.08
            ax.set_ylim(y_min - pad, y_max + pad)

        fig.tight_layout()
        output_path = output_dir / f"{slugify_metric(metric)}.png"
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated.append(output_path)

    return generated


def main() -> None:
    args = parse_args()
    sweep_dir = SWEEPS_DIR / args.sweep_id
    if not sweep_dir.exists():
        raise FileNotFoundError(f"Sweep directory not found: {sweep_dir}")

    results_path = sweep_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results.json: {results_path}")

    results = load_json(results_path)
    output_dir = Path(args.output_dir) if args.output_dir else sweep_dir / "plots"
    metrics_dir = output_dir / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    convergence_path = output_dir / "convergence_lora_vs_dora.png"
    plot_convergence(results, convergence_path)
    generated_metrics = plot_metric_trends(results, metrics_dir)

    print(f"Saved convergence plot: {convergence_path}")
    print(f"Saved {len(generated_metrics)} metric plots in: {metrics_dir}")


if __name__ == "__main__":
    main()
