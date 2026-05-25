#!/usr/bin/env python3
"""
为链式 subepoch sweep 生成 SVG 可视化，不依赖 matplotlib。

输出:
  <run_root>/plots/
    - best_eval_loss.svg
    - final_losses.svg
    - throughput.svg
    - gpu_memory.svg
    - gpu_utilization.svg
    - train_loss_segments.svg
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


METHODS = ("lora", "dora")
COLORS = {
    "lora": "#1f77b4",
    "dora": "#d62728",
}

METRIC_SPECS = {
    "best_eval_loss": ("Best Validation Loss Across Chained Subepoch Training", "Best Eval Loss", ".4f"),
    "final_train_loss": ("Final Train Loss Across Chained Subepoch Training", "Final Train Loss", ".4f"),
    "final_eval_loss": ("Final Eval Loss Across Chained Subepoch Training", "Final Eval Loss", ".4f"),
    "epoch": ("Epoch Reached Per Shard", "Epoch", ".2f"),
    "global_step": ("Global Steps Per Shard", "Steps", ".0f"),
    "train_runtime_sec": ("Training Runtime Per Shard", "Runtime (s)", ".1f"),
    "train_samples_per_sec": ("Training Throughput", "Samples / Second", ".2f"),
    "train_steps_per_sec": ("Training Step Throughput", "Steps / Second", ".3f"),
    "eval_runtime": ("Evaluation Runtime Per Shard", "Eval Runtime (s)", ".1f"),
    "eval_samples_per_second": ("Evaluation Throughput", "Eval Samples / Second", ".2f"),
    "eval_steps_per_second": ("Evaluation Step Throughput", "Eval Steps / Second", ".2f"),
    "gpu_peak_mem_mb": ("Peak GPU Memory", "Peak Memory (MB)", ".0f"),
    "gpu_avg_mem_mb": ("Average GPU Memory", "Average Memory (MB)", ".0f"),
    "gpu_peak_util_percent": ("Peak GPU Utilization", "GPU Utilization (%)", ".1f"),
    "gpu_avg_util_percent": ("Average GPU Utilization", "GPU Utilization (%)", ".1f"),
    "gpu_avg_mem_util_percent": ("Average GPU Memory Utilization", "Memory Utilization (%)", ".1f"),
    "gpu_sample_count": ("GPU Sample Count Per Shard", "Sample Count", ".0f"),
    "logged_train_points": ("Logged Train Points Per Shard", "Train Log Points", ".0f"),
    "logged_eval_points": ("Logged Eval Points Per Shard", "Eval Log Points", ".0f"),
    "metrics_jsonl_points": ("Metrics JSONL Points Per Shard", "JSONL Points", ".0f"),
    "train_samples": ("Train Samples Per Shard", "Samples", ".0f"),
    "validation_samples": ("Validation Samples", "Samples", ".0f"),
    "shard_size": ("Shard Size", "Samples", ".0f"),
    "shard_fraction": ("Shard Fraction", "Fraction", ".3f"),
    "cumulative_fraction": ("Cumulative Training Fraction", "Fraction", ".3f"),
}

EVAL_METRIC_SPECS = {
    "tool_accuracy": ("Test Tool Accuracy", "Accuracy", ".4f"),
    "param_exact_match": ("Test Param Exact Match", "Exact Match", ".4f"),
    "format_clean_rate": ("Test Format Clean Rate", "Clean Rate", ".4f"),
    "call_level_tool_acc": ("Test Call-level Tool Accuracy", "Accuracy", ".4f"),
    "call_level_param_em": ("Test Call-level Param EM", "Exact Match", ".4f"),
    "param_semantic_match": ("Test Param Semantic Match", "Semantic Match", ".4f"),
    "required_param_recall": ("Test Required Param Recall", "Recall", ".4f"),
    "multi_all_correct_rate": ("Test Multi-call All Correct Rate", "Rate", ".4f"),
    "multi_partial_rate": ("Test Multi-call Partial Rate", "Rate", ".4f"),
    "multi_tool_set_precision": ("Test Multi-tool Set Precision", "Precision", ".4f"),
    "multi_tool_set_recall": ("Test Multi-tool Set Recall", "Recall", ".4f"),
    "multi_tool_set_f1": ("Test Multi-tool Set F1", "F1", ".4f"),
    "multi_call_length_match_rate": ("Test Multi-call Length Match Rate", "Rate", ".4f"),
    "total_errors": ("Test Total Errors", "Errors", ".0f"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot chained subepoch results as SVG.")
    parser.add_argument(
        "--run-root",
        default="/home/ryan/Tool_Enhance/train/subepoch_runs/2026-05-23_144224_subepoch_chain_r1_a2",
        help="Root directory of one subepoch run family.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def escape_xml(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def discover_run_data(run_root: Path) -> Dict[str, List[dict]]:
    results = {method: [] for method in METHODS}
    runs_dir = run_root / "runs"
    for result_path in sorted(runs_dir.glob("*/results/subepoch_summary.json")):
        summary = load_json(result_path)
        results[summary["method"]].append(summary)

    for method in METHODS:
        results[method].sort(key=lambda item: item["cumulative_fraction"])
    return results


def discover_eval_data(run_root: Path) -> Dict[str, List[dict]]:
    eval_runs_path = run_root / "eval_runs.json"
    if not eval_runs_path.exists():
        return {method: [] for method in METHODS}

    payload = load_json(eval_runs_path)
    eval_results = {method: [] for method in METHODS}
    for run_id, methods in payload.items():
        for method in METHODS:
            if method not in methods:
                continue
            results_path = run_root / "runs" / run_id / "results" / "subepoch_summary.json"
            if not results_path.exists():
                continue
            summary = load_json(results_path)
            merged = {
                "run_id": run_id,
                "cumulative_fraction": summary["cumulative_fraction"],
                "shard_index": summary["shard_index"],
                **methods[method],
            }
            eval_results[method].append(merged)

    for method in METHODS:
        eval_results[method].sort(key=lambda item: item["cumulative_fraction"])
    return eval_results


def gather_train_loss_segments(run_root: Path) -> Dict[str, List[dict]]:
    segments = {method: [] for method in METHODS}
    runs_dir = run_root / "runs"
    for method in METHODS:
        method_runs = []
        for result_path in sorted(runs_dir.glob(f"*_{method}_p*/results/subepoch_summary.json")):
            summary = load_json(result_path)
            trainer_state_path = result_path.parent.parent / "checkpoints" / method / "trainer_state.json"
            trainer_state = load_json(trainer_state_path)
            losses = [
                {
                    "step": item["step"],
                    "loss": item["loss"],
                }
                for item in trainer_state.get("log_history", [])
                if "loss" in item
            ]
            method_runs.append(
                {
                    "run_id": summary["run_id"],
                    "cumulative_fraction": summary["cumulative_fraction"],
                    "global_step": summary["global_step"],
                    "losses": losses,
                }
            )
        segments[method] = sorted(method_runs, key=lambda item: item["cumulative_fraction"])
    return segments


def line_chart_svg(
    title: str,
    x_label: str,
    y_label: str,
    series: Dict[str, List[Tuple[float, float]]],
    output_path: Path,
    y_format: str = ".4f",
    width: int = 980,
    height: int = 620,
) -> None:
    margin_left = 90
    margin_right = 40
    margin_top = 70
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    all_points = [pt for pts in series.values() for pt in pts]
    if not all_points:
        return

    xs = [pt[0] for pt in all_points]
    ys = [pt[1] for pt in all_points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if math.isclose(x_min, x_max):
        x_max = x_min + 1.0
    if math.isclose(y_min, y_max):
        y_max = y_min + max(abs(y_min) * 0.05, 1.0)
    y_pad = (y_max - y_min) * 0.08
    y_min -= y_pad
    y_max += y_pad

    def sx(x: float) -> float:
        return margin_left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return margin_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    svg.append('<rect width="100%" height="100%" fill="#fffdf8"/>')
    svg.append(f'<text x="{width/2}" y="34" text-anchor="middle" font-size="24" font-family="Arial" fill="#1f2937">{escape_xml(title)}</text>')

    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5
        py = sy(yv)
        svg.append(f'<line x1="{margin_left}" y1="{py:.2f}" x2="{width-margin_right}" y2="{py:.2f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{margin_left-10}" y="{py+4:.2f}" text-anchor="end" font-size="12" font-family="Arial" fill="#6b7280">{format(yv, y_format)}</text>')

    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5
        px = sx(xv)
        svg.append(f'<line x1="{px:.2f}" y1="{margin_top}" x2="{px:.2f}" y2="{height-margin_bottom}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{px:.2f}" y="{height-margin_bottom+24}" text-anchor="middle" font-size="12" font-family="Arial" fill="#6b7280">{xv:.2f}</text>')

    svg.append(f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}" stroke="#374151" stroke-width="1.5"/>')
    svg.append(f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#374151" stroke-width="1.5"/>')

    legend_x = width - margin_right - 160
    legend_y = margin_top + 8
    for idx, method in enumerate(METHODS):
        color = COLORS[method]
        y = legend_y + idx * 22
        svg.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x+28}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{legend_x+36}" y="{y+4}" font-size="13" font-family="Arial" fill="#374151">{method.upper()}</text>')

    for method, pts in series.items():
        if not pts:
            continue
        color = COLORS[method]
        path = " ".join(
            [("M" if i == 0 else "L") + f" {sx(x):.2f} {sy(y):.2f}" for i, (x, y) in enumerate(pts)]
        )
        svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in pts:
            px = sx(x)
            py = sy(y)
            svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4.5" fill="{color}"/>')

    svg.append(f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-size="15" font-family="Arial" fill="#374151">{escape_xml(x_label)}</text>')
    svg.append(f'<text x="26" y="{height/2}" text-anchor="middle" font-size="15" font-family="Arial" fill="#374151" transform="rotate(-90 26 {height/2})">{escape_xml(y_label)}</text>')
    svg.append('</svg>')
    output_path.write_text("\n".join(svg), encoding="utf-8")


def segmented_loss_svg(
    title: str,
    segments: Dict[str, List[dict]],
    output_path: Path,
    width: int = 1180,
    height: int = 680,
) -> None:
    margin_left = 90
    margin_right = 40
    margin_top = 70
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    all_points = []
    flattened = {method: [] for method in METHODS}
    for method, runs in segments.items():
        step_offset = 0
        for run in runs:
            losses = run["losses"]
            for item in losses:
                point = (step_offset + item["step"], item["loss"], run["cumulative_fraction"])
                flattened[method].append(point)
                all_points.append(point)
            step_offset += run["global_step"]

    if not all_points:
        return

    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if math.isclose(y_min, y_max):
        y_max = y_min + 0.1
    y_pad = (y_max - y_min) * 0.08
    y_min -= y_pad
    y_max += y_pad

    def sx(x: float) -> float:
        return margin_left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return margin_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    svg.append('<rect width="100%" height="100%" fill="#fffdf8"/>')
    svg.append(f'<text x="{width/2}" y="34" text-anchor="middle" font-size="24" font-family="Arial" fill="#1f2937">{escape_xml(title)}</text>')

    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5
        py = sy(yv)
        svg.append(f'<line x1="{margin_left}" y1="{py:.2f}" x2="{width-margin_right}" y2="{py:.2f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{margin_left-10}" y="{py+4:.2f}" text-anchor="end" font-size="12" font-family="Arial" fill="#6b7280">{yv:.4f}</text>')

    for method, pts in flattened.items():
        if not pts:
            continue
        path = " ".join(
            [("M" if i == 0 else "L") + f" {sx(x):.2f} {sy(y):.2f}" for i, (x, y, _) in enumerate(pts)]
        )
        svg.append(f'<path d="{path}" fill="none" stroke="{COLORS[method]}" stroke-width="2.8"/>')
        for x, y, frac in pts:
            svg.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="2.8" fill="{COLORS[method]}" opacity="0.9"/>')

    for method, runs in segments.items():
        step_offset = 0
        for run in runs[:-1]:
            step_offset += run["global_step"]
            px = sx(step_offset)
            svg.append(f'<line x1="{px:.2f}" y1="{margin_top}" x2="{px:.2f}" y2="{height-margin_bottom}" stroke="{COLORS[method]}" stroke-width="1" stroke-dasharray="3 4" opacity="0.25"/>')

    legend_x = width - margin_right - 160
    legend_y = margin_top + 8
    for idx, method in enumerate(METHODS):
        color = COLORS[method]
        y = legend_y + idx * 22
        svg.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x+28}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{legend_x+36}" y="{y+4}" font-size="13" font-family="Arial" fill="#374151">{method.upper()}</text>')

    svg.append(f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-size="15" font-family="Arial" fill="#374151">Cumulative Training Steps Across Shards</text>')
    svg.append(f'<text x="26" y="{height/2}" text-anchor="middle" font-size="15" font-family="Arial" fill="#374151" transform="rotate(-90 26 {height/2})">Train Loss</text>')
    svg.append('</svg>')
    output_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    plots_dir = run_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    results = discover_run_data(run_root)
    eval_results = discover_eval_data(run_root)
    loss_segments = gather_train_loss_segments(run_root)

    generated_metric_files = []
    for metric, (title, y_label, y_format) in METRIC_SPECS.items():
        series = {
            method: [
                (item["cumulative_fraction"], item[metric])
                for item in results[method]
                if metric in item and isinstance(item[metric], (int, float))
            ]
            for method in METHODS
        }
        if not any(series.values()):
            continue
        out_name = f"{metric}.svg"
        line_chart_svg(
            title,
            "Cumulative Training Fraction",
            y_label,
            series,
            plots_dir / out_name,
            y_format=y_format,
        )
        generated_metric_files.append(out_name)

    generated_eval_metric_files = []
    for metric, (title, y_label, y_format) in EVAL_METRIC_SPECS.items():
        series = {
            method: [
                (item["cumulative_fraction"], item[metric])
                for item in eval_results[method]
                if metric in item and isinstance(item[metric], (int, float))
            ]
            for method in METHODS
        }
        if not any(series.values()):
            continue
        out_name = f"test_{metric}.svg"
        line_chart_svg(
            title,
            "Cumulative Training Fraction",
            y_label,
            series,
            plots_dir / out_name,
            y_format=y_format,
        )
        generated_eval_metric_files.append(out_name)

    segmented_loss_svg(
        "Train Loss Segments Across Chained Shards",
        loss_segments,
        plots_dir / "train_loss_segments.svg",
    )

    index_lines = ["# Subepoch Plots", ""]
    for name in generated_metric_files:
        index_lines.append(f"- [{name}]({name})")
    for name in generated_eval_metric_files:
        index_lines.append(f"- [{name}]({name})")
    index_lines.append("- [train_loss_segments.svg](train_loss_segments.svg)")
    index_lines.append("")
    (plots_dir / "README.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"Saved SVG plots to: {plots_dir}")


if __name__ == "__main__":
    main()
