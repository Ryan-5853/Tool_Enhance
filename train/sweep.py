#!/usr/bin/env python3
"""
Sweep 执行器 — 任意参数组合的批量训练任务

设计:
  - sweep.yaml 的 tasks 列表定义实验组合
  - 每个 task 独立训练，训练后自动评测
  - 所有结果汇总到 sweep 目录下的 results.json + eval.json

用法:
  python3 train/sweep.py                          # 跑全量
  python3 train/sweep.py --tasks lora_r8          # 按名称过滤
  python3 train/sweep.py --dry-run                # 预览
  python3 train/sweep.py --status                 # 进度
  python3 train/sweep.py --resume                 # 续接
  python3 train/sweep.py --results                # 显示结果
"""

import argparse
import copy
import csv
import json
import os
import re
import subprocess
import sys
import time
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


BASE_DIR = Path(__file__).resolve().parent.parent
SWEEP_DIR = BASE_DIR / "train" / "sweeps"
SWEEP_CONFIG = BASE_DIR / "train" / "configs" / "sweep.yaml"


# ══════════════════════════════════════════════════════
# 任务加载
# ══════════════════════════════════════════════════════

def load_tasks(sweep_cfg: dict, filter_str: Optional[str] = None) -> List[dict]:
    tasks = sweep_cfg.get("tasks", [])
    if not tasks:
        print("⚠  sweep.yaml 中没有 tasks")
        return []

    if filter_str:
        filters = [f.strip().lower() for f in filter_str.split(",")]
        tasks = [t for t in tasks if any(f in t["tag"].lower() for f in filters)]
        print(f"🔍 过滤后: {len(tasks)} 个任务")

    return tasks


def apply_overrides(base_cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for key_path, value in overrides.items():
        parts = key_path.split(".")
        node = cfg
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return cfg


# ══════════════════════════════════════════════════════
# 状态管理
# ══════════════════════════════════════════════════════

def now() -> str:
    return datetime.now().isoformat()


class SweepState:
    def __init__(self, sweep_id: str):
        self.sweep_dir = SWEEP_DIR / sweep_id
        self.sweep_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.sweep_dir / "sweep_state.json"
        self.results_path = self.sweep_dir / "results.json"
        self.eval_path = self.sweep_dir / "eval.json"

        if self.state_path.exists():
            self.data = json.loads(self.state_path.read_text())
        else:
            self.data = {
                "sweep_id": sweep_id,
                "status": "in_progress",
                "created_at": now(),
                "updated_at": now(),
                "tasks": {},
            }
            self._save()

        # 初始化结果文件
        if not self.results_path.exists():
            self.results_path.write_text("{}\n")
        if not self.eval_path.exists():
            self.eval_path.write_text("{}\n")

    def _save(self):
        self.data["updated_at"] = now()
        self.state_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")

    def init_tasks(self, tasks: List[dict]):
        max_attempts = tasks[0].get("max_attempts", 3) if tasks else 3
        for t in tasks:
            if t["tag"] not in self.data["tasks"]:
                self.data["tasks"][t["tag"]] = {
                    "status": "pending",
                    "method": t["method"],
                    "params": t.get("params", {}),
                    "attempts": 0,
                    "max_attempts": max_attempts,
                    "started_at": None,
                    "finished_at": None,
                    "error": None,
                    "run_id": None,
                }
        self._save()

    def task_start(self, tag: str):
        t = self.data["tasks"][tag]
        t["status"] = "running"
        t["attempts"] += 1
        t["started_at"] = now()
        t["error"] = None
        self._save()

    def task_done(self, tag: str, run_id: str):
        t = self.data["tasks"][tag]
        t["status"] = "done"
        t["run_id"] = run_id
        t["finished_at"] = now()
        self._save()

    def task_failed(self, tag: str, error: str):
        t = self.data["tasks"][tag]
        t["status"] = "failed"
        t["error"] = str(error)[:500]
        t["finished_at"] = now()
        self._save()

    def save_result(self, method: str, tag: str, metrics: dict):
        """保存单个任务的训练/评测结果到 results.json"""
        results = json.loads(self.results_path.read_text())
        if tag not in results:
            results[tag] = {}
        results[tag][method] = metrics
        results[tag]["_meta"] = {
            "method": self.data["tasks"][tag]["method"] if tag in self.data["tasks"] else None,
            "run_id": self.data["tasks"][tag].get("run_id") if tag in self.data["tasks"] else None,
            "params": self.data["tasks"][tag].get("params") if tag in self.data["tasks"] else None,
        }
        self.results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    def save_eval(self, eval_data: dict):
        """保存评测汇总到 eval.json"""
        self.eval_path.write_text(json.dumps(eval_data, indent=2, ensure_ascii=False) + "\n")

    def all_done(self) -> bool:
        return all(
            t["status"] in ("done", "failed", "skipped")
            for t in self.data["tasks"].values()
        )

    def pending_tasks(self) -> List[str]:
        pending = []
        for tag, t in self.data["tasks"].items():
            if t["status"] in ("pending", "failed") and t["attempts"] < t["max_attempts"]:
                pending.append(tag)
            elif t["status"] == "running" and not t.get("run_id"):
                t["status"] = "pending"
                pending.append(tag)
        if pending:
            self._save()
        return pending

    def reconcile_done_tasks(self):
        """修正历史误标 done/running、但底层训练未完成的任务，便于 --resume 重试。"""
        changed = False
        for tag, t in self.data["tasks"].items():
            if t.get("status") not in ("done", "running"):
                continue
            run_id = t.get("run_id")
            method = t.get("method")
            if not run_id or not method or run_id == "?":
                t["status"] = "failed"
                t["error"] = f"missing run_id for {t.get('status')} task"
                changed = True
                continue
            ok, reason = train_method_completed(run_id, method)
            if not ok:
                t["status"] = "failed"
                t["error"] = reason
                if t.get("attempts", 0) >= t.get("max_attempts", 3):
                    t["attempts"] = 0
                changed = True
        if changed:
            self._save()

    def reset_failed_attempts(self):
        """显式允许重新尝试已失败且耗尽次数的任务。"""
        changed = False
        for t in self.data["tasks"].values():
            if t.get("status") == "failed":
                t["attempts"] = 0
                changed = True
        if changed:
            self._save()

    def print_status(self):
        tasks = self.data["tasks"]
        done = sum(1 for t in tasks.values() if t["status"] == "done")
        running = sum(1 for t in tasks.values() if t["status"] == "running")
        failed = sum(1 for t in tasks.values() if t["status"] == "failed")
        pending = sum(1 for t in tasks.values() if t["status"] == "pending")
        print(f"\n📋 Sweep: {self.data['sweep_id']}")
        print(f"   进度: {done}/{len(tasks)} done | {running} running | {failed} failed | {pending} pending")
        for tag in sorted(tasks.keys()):
            t = tasks[tag]
            icon = {"done": "✅", "running": "🔄", "failed": "❌", "pending": "⏳"}.get(t["status"], "?")
            extra = f" → {t['run_id']}" if t.get("run_id") else ""
            err = f" | {t['error'][:60]}" if t.get("error") else ""
            print(f"   {icon} {tag:20s} [{t['status']:8s}] att={t['attempts']}{extra}{err}")

    def print_results(self):
        """从 results.json + eval.json 显示汇总"""
        if self.results_path.exists() and self.results_path.stat().st_size > 2:
            results = json.loads(self.results_path.read_text())
            eval_data = {}
            if self.eval_path.exists() and self.eval_path.stat().st_size > 2:
                eval_data = json.loads(self.eval_path.read_text())

            print(f"\n{'=' * 120}")
            print(f"📊 Sweep Results: {self.data['sweep_id']}")
            print(f"{'=' * 120}")
            print(f"{'Tag':22s} {'Method':6s} {'Tool Acc':>10} {'Param EM':>9} {'Param Sem':>10} {'Req Rec':>8} {'Clean':>6} {'Errors':>7} {'Run ID':>30s}")
            print(f"{'-' * 120}")

            for tag in sorted(results.keys()):
                meta = results[tag].get("_meta", {})
                method = meta.get("method", "?")
                run_id = meta.get("run_id", "?")[-25:] if meta.get("run_id") else "?"
                for m_name in ("bare", "lora", "dora"):
                    m = results[tag].get(m_name)
                    if m:
                        ta = f"{m['tool_accuracy']*100:.1f}%" if 'tool_accuracy' in m else "?"
                        pe = f"{m['param_exact_match']*100:.1f}%" if 'param_exact_match' in m else "?"
                        ps = f"{m.get('param_semantic_match',0)*100:.1f}%" if m.get('param_semantic_match') is not None else "?"
                        rr = f"{m.get('required_param_recall',0)*100:.1f}%" if m.get('required_param_recall') is not None else "?"
                        cl = f"{m.get('format_clean_rate',0)*100:.0f}%" if m.get('format_clean_rate') is not None else "?"
                        err = m.get('total_errors', "?")
                        print(f"{tag + '/' + m_name:22s} {method:6s} {ta:>10} {pe:>9} {ps:>10} {rr:>8} {cl:>6} {str(err):>7} {run_id:>30s}")

            print(f"{'=' * 120}")
        else:
            self.print_status()


# ══════════════════════════════════════════════════════
# 训练执行
# ══════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════
# 链式续接
# ══════════════════════════════════════════════════════

def task_config_fingerprint(task: dict) -> str:
    """
    生成任务的配置指纹（排除 epochs），用于判断是否可链式续接。
    相同 method + 相同非 epoch 参数 = 可链式续接。
    """
    params = task.get("params", {})
    # 排除 epoch 相关 key
    non_epoch = {k: v for k, v in params.items() if "epoch" not in k.lower()}
    return f"{task['method']}:{json.dumps(non_epoch, sort_keys=True)}"


def task_epochs(params: dict) -> int:
    """提取任务 epoch 数；没有 epoch 参数时按 0 处理。"""
    epochs = 0
    for k, v in params.items():
        if "epoch" in k.lower():
            epochs = max(epochs, int(v) if isinstance(v, (int, float)) else 0)
    return epochs


def method_checkpoint_dir(run_id: str, method: str) -> Path:
    return BASE_DIR / "train" / "runs" / run_id / "checkpoints" / method


def latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    if not ckpt_dir.exists():
        return None
    def checkpoint_step(path: Path) -> int:
        match = re.search(r"checkpoint-(\d+)$", path.name)
        return int(match.group(1)) if match else -1

    checkpoints = sorted(ckpt_dir.glob("checkpoint-*"), key=checkpoint_step)
    return checkpoints[-1] if checkpoints else None


def train_method_completed(run_id: str, method: str) -> tuple[bool, str]:
    """确认 train.py 里的 method 真的完成，避免子进程吞异常后 sweep 误判成功。"""
    run_dir = BASE_DIR / "train" / "runs" / run_id
    state_path = run_dir / "state.json"
    if not state_path.exists():
        return False, f"missing train state: {state_path}"

    try:
        train_state = json.loads(state_path.read_text())
    except json.JSONDecodeError as e:
        return False, f"invalid train state: {e}"

    method_state = train_state.get("methods", {}).get(method, {})
    if method_state.get("status") != "completed":
        err = method_state.get("error") or "method did not complete"
        return False, str(err)[:500]

    ckpt_dir = method_checkpoint_dir(run_id, method)
    if not ckpt_dir.exists():
        return False, f"missing checkpoint dir: {ckpt_dir}"
    final_model_files = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "model.safetensors",
        "pytorch_model.bin",
    )
    has_final_model = any((ckpt_dir / name).exists() for name in final_model_files)
    if latest_checkpoint(ckpt_dir) is None and not has_final_model:
        return False, f"no checkpoint/model found in {ckpt_dir}"

    return True, ""


def find_chained_checkpoint(method: str, this_tag: str, task_params: dict,
                            all_tasks: list, state: SweepState) -> Optional[Path]:
    """
    从当前 sweep 已完成任务中找同配置、更少 epoch 的 checkpoint。

    只允许 method + 非 epoch 参数完全一致的任务链式续接，避免从历史 runs
    中误捡 rank/alpha 不兼容的 checkpoint（会触发 LoRA/DoRA shape mismatch）。
    """
    this_epochs = task_epochs(task_params)
    if this_epochs <= 1:
        return None  # 1 epoch 没有前置

    this_task = {"tag": this_tag, "method": method, "params": task_params}
    this_fp = task_config_fingerprint(this_task)
    chain_candidates = []

    task_by_tag = {t["tag"]: t for t in all_tasks}
    for other_tag, task_state in state.data.get("tasks", {}).items():
        other_task = task_by_tag.get(other_tag)
        if not other_task or other_tag == this_tag:
            continue
        if task_state.get("status") != "done":
            continue
        if task_config_fingerprint(other_task) != this_fp:
            continue

        other_epochs = task_epochs(other_task.get("params", {}))
        if other_epochs >= this_epochs or other_epochs < 1:
            continue

        run_id = task_state.get("run_id")
        if not run_id or run_id == "?":
            continue

        ok, reason = train_method_completed(run_id, method)
        if not ok:
            print(f"  ⚠ 跳过不可用链式前置 {other_tag}: {reason}")
            continue

        ckpt = method_checkpoint_dir(run_id, method)
        last_ckpt = latest_checkpoint(ckpt)
        if last_ckpt is None:
            continue

        chain_candidates.append((other_epochs, last_ckpt.stat().st_mtime, run_id, ckpt))

    if not chain_candidates:
        return None

    # 找 epoch 最大的前置（最接近当前 epoch 的 checkpoint）
    chain_candidates.sort(reverse=True)
    src_epochs, _, src_run_id, ckpt = chain_candidates[0]
    last_ckpt = latest_checkpoint(ckpt)
    print(f"  🔗 链式续接: {src_run_id} (e{src_epochs}) → {this_tag} (e{this_epochs})")
    print(f"     checkpoint: {last_ckpt.name if last_ckpt else 'none'}")
    return ckpt


def run_task(train_py: str, task: dict, base_cfg: dict, sweep_dir: Path,
             state: SweepState, retry_cfg: dict, run_eval: bool = True,
             all_tasks: list = None) -> bool:
    tag = task["tag"]
    method = task["method"]
    max_attempts = retry_cfg.get("max_attempts", 3)
    retry_delay = retry_cfg.get("retry_delay", 30)
    state.data["tasks"][tag]["max_attempts"] = max_attempts
    state._save()

    for attempt in range(1, max_attempts + 1):
        state.task_start(tag)

        # 写临时 config
        tmp_config = sweep_dir / f"config_{tag}.yaml"
        overridden = apply_overrides(base_cfg, task.get("params", {}))
        with open(tmp_config, "w", encoding="utf-8") as f:
            yaml.dump(overridden, f, allow_unicode=True, default_flow_style=False)

        cmd = [
            sys.executable, train_py,
            "--method", method,
            "--config", str(tmp_config),
            "--tag", tag,
        ]
        data_file = base_cfg.get("data", {}).get("train_file", "dataset/raw/all_training_data.jsonl")
        if Path(BASE_DIR / data_file).exists():
            cmd.extend(["--data", str(BASE_DIR / data_file)])

        # 链式续接：找磁盘上同 method 的相邻 epoch checkpoint
        chained_ckpt = find_chained_checkpoint(method, tag, task.get("params", {}),
                                                all_tasks or [], state)
        if chained_ckpt:
            cmd.extend(["--resume-from", str(chained_ckpt)])
        if attempt > 1 and not chained_ckpt:
            cmd.append("--no-resume")

        print(f"\n{'─' * 60}")
        print(f"🚀 [{tag}] Attempt {attempt}/{max_attempts}")
        print(f"   {' '.join(cmd)}")
        print(f"{'─' * 60}")

        try:
            result = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=False, text=True, timeout=72000)
            if result.returncode != 0:
                raise RuntimeError(f"exit={result.returncode}")

            run_id = find_run_id(tag)
            if not run_id:
                raise RuntimeError("training finished but no run directory was found")
            ok, reason = train_method_completed(run_id, method)
            if not ok:
                raise RuntimeError(reason)

            state.task_done(tag, run_id or "?")
            print(f"✅ [{tag}] → run_id={run_id}")

            # 自动评测
            if run_eval and run_id:
                run_post_eval(tag, run_id, method, state)

            return True

        except subprocess.TimeoutExpired:
            state.task_failed(tag, "timeout")
            print(f"⏰ [{tag}] 超时 (2h)")
        except Exception as e:
            state.task_failed(tag, str(e)[:300])
            print(f"❌ [{tag}] 失败: {e}")

        if attempt < max_attempts:
            print(f"   ⏳ {retry_delay}s 后重试...")
            time.sleep(retry_delay)

    print(f"💀 [{tag}] 全部 {max_attempts} 次尝试均失败")
    return False


def run_post_eval(tag: str, run_id: str, method: str, state: SweepState):
    """用 correct_eval.py 做修正评测，结果写回 sweep 的 results.json"""
    eval_py = str(BASE_DIR / "eval" / "correct_eval.py")
    if not Path(eval_py).exists():
        return

    print(f"   📊 正在评测 {tag}...", flush=True)
    try:
        result = subprocess.run(
            [sys.executable, eval_py, "--run", run_id, "--save-to", str(state.sweep_dir)],
            cwd=str(BASE_DIR), capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0:
            # 读取 correct_eval 写回的结果
            eval_runs_path = state.sweep_dir / "eval_runs.json"
            if eval_runs_path.exists():
                eval_data = json.loads(eval_runs_path.read_text())
                for m_name, metrics in eval_data.get(run_id, {}).items():
                    state.save_result(m_name, tag, metrics)
                # 更新 sweep 级 eval.json
                all_evals = {}
                if state.eval_path.exists() and state.eval_path.stat().st_size > 2:
                    all_evals = json.loads(state.eval_path.read_text())
                all_evals.update(eval_data)
                state.save_eval(all_evals)
                eval_runs_path.unlink(missing_ok=True)
                print(f"   ✅ {tag} 评测结果已写入 results.json")
            else:
                # 可能评测脚本正常结束但没写 eval_runs（比如没有可评测的 checkpoint）
                pass
        else:
            print(f"   ⚠ 评测输出:\n{result.stderr[-300:]}")
    except Exception as e:
        print(f"   ⚠ 评测失败: {e}")


def find_run_id(tag: str) -> Optional[str]:
    runs_dir = BASE_DIR / "train" / "runs"
    if not runs_dir.exists():
        return None
    matches = sorted(
        [d for d in runs_dir.iterdir() if tag in d.name],
        key=lambda d: d.stat().st_mtime, reverse=True,
    )
    return matches[0].name if matches else None


# ══════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════

def find_sweeps() -> List[Path]:
    return sorted(
        [d for d in SWEEP_DIR.iterdir() if d.is_dir() and d.name.startswith("sweep_")],
        reverse=True,
    )


def resolve_sweep_id(sweep: str) -> str:
    """支持传 sweep_XXXX 或完整 sweep 目录路径。"""
    path = Path(sweep)
    sweep_id = path.name if path.exists() or "/" in sweep else sweep
    sweep_dir = SWEEP_DIR / sweep_id
    if not sweep_dir.exists():
        raise FileNotFoundError(f"sweep not found: {sweep}")
    return sweep_id


def main():
    parser = argparse.ArgumentParser(
        description="Sweep 执行器 — 任意参数批量训练，结果独立成档",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tasks", default=None, help="按名称过滤（逗号分隔，子串匹配）")
    parser.add_argument("--dry-run", action="store_true", help="预览")
    parser.add_argument("--status", action="store_true", help="进度")
    parser.add_argument("--resume", action="store_true", help="续接")
    parser.add_argument("--sweep", default=None, help="指定要续接/查看的 sweep_id 或 sweep 目录路径")
    parser.add_argument("--retry-failed", action="store_true", help="重试已失败且耗尽次数的任务")
    parser.add_argument("--results", action="store_true", help="显示当前 sweep 结果")
    parser.add_argument("--config", default=str(SWEEP_CONFIG), help="sweep.yaml 路径")
    parser.add_argument("--no-eval", action="store_true", help="训练后不自动评测")
    args = parser.parse_args()

    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        sweep_cfg = yaml.safe_load(f)

    base_config_path = str(BASE_DIR / sweep_cfg.get("base_config", "train/configs/default.yaml"))
    with open(base_config_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    tasks = load_tasks(sweep_cfg, args.tasks)
    retry_cfg = sweep_cfg.get("retry", {})

    # ── dry-run ──
    if args.dry_run:
        print(f"\n📋 共 {len(tasks)} 个任务:\n")
        for t in tasks:
            print(f"  {t['tag']:25s}  method={t['method']:5s}  params={t.get('params', {})}")
        return

    # ── status ──
    if args.status:
        sweeps = [SWEEP_DIR / resolve_sweep_id(args.sweep)] if args.sweep else find_sweeps()
        if not sweeps:
            print("📭 暂无 sweep 记录")
            return
        for sd in sweeps[:3]:
            SweepState(sd.name).print_status()
        return

    # ── results ──
    if args.results:
        sweeps = [SWEEP_DIR / resolve_sweep_id(args.sweep)] if args.sweep else find_sweeps()
        if sweeps:
            SweepState(sweeps[0].name).print_results()
        else:
            print("📭 暂无 sweep 记录")
        return

    # ── 创建 / 续接 sweep ──
    if args.sweep:
        sweep_id = resolve_sweep_id(args.sweep)
        state = SweepState(sweep_id)
        print(f"🔄 指定 sweep: {sweep_id}")
    elif args.resume:
        state = None
        sweep_id = None
        sweeps = find_sweeps()
        for sd in sweeps:
            st = SweepState(sd.name)
            if not st.all_done():
                state = st
                sweep_id = sd.name
                print(f"🔄 续接: {sweep_id}")
                break
        else:
            print("📭 无未完成 sweep，创建新")
            sweep_id = f"sweep_{datetime.now().strftime('%Y%m%d_%H%M')}"
            state = SweepState(sweep_id)
    else:
        sweep_id = f"sweep_{datetime.now().strftime('%Y%m%d_%H%M')}"
        state = SweepState(sweep_id)

    state.init_tasks(tasks)
    for t in state.data["tasks"].values():
        t["max_attempts"] = retry_cfg.get("max_attempts", t.get("max_attempts", 3))
    state._save()

    if args.resume or args.sweep:
        state.reconcile_done_tasks()
    if args.retry_failed:
        state.reset_failed_attempts()

    pending = state.pending_tasks()
    if not pending:
        print("✅ 所有任务已完成!")
        state.print_results()
        return

    print(f"\n{'=' * 70}")
    print(f"🧹 Sweep: {sweep_id} → {state.sweep_dir}")
    print(f"   共 {len(tasks)} 个任务，{len(pending)} 个待执行")
    print(f"{'=' * 70}")

    train_py = str(BASE_DIR / "train" / "train.py")
    success = failed = 0

    # 按配置指纹分组，同组内按 epoch 升序排列（确保链式续接顺序正确）
    def sort_key(t):
        fp = task_config_fingerprint(t)
        return (fp, task_epochs(t.get("params", {})))
    tasks.sort(key=sort_key)

    for t in tasks:
        if t["tag"] not in pending:
            task_state = state.data["tasks"].get(t["tag"], {})
            status = task_state.get("status", "?")
            if status == "done":
                print(f"\n⏭  跳过 {t['tag']}（已完成）")
                success += 1
            else:
                attempts = task_state.get("attempts", "?")
                max_attempts = task_state.get("max_attempts", "?")
                err = task_state.get("error")
                suffix = f" | {str(err)[:120]}" if err else ""
                print(f"\n⏭  跳过 {t['tag']}（status={status}, attempts={attempts}/{max_attempts}）{suffix}")
            continue

        ok = run_task(train_py, t, base_cfg, state.sweep_dir, state, retry_cfg,
                      not args.no_eval, all_tasks=tasks)
        if ok:
            success += 1
        else:
            failed += 1
        time.sleep(5)

    print(f"\n{'=' * 70}")
    print(f"🏁 Sweep: {sweep_id}")
    print(f"   ✅ {success}  ❌ {failed}")
    print(f"   结果 → {state.results_path}")
    print(f"   评测 → {state.eval_path}")
    print(f"{'=' * 70}")
    state.print_status()
    state.print_results()


if __name__ == "__main__":
    main()
