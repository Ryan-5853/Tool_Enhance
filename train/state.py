"""
训练状态管理器 — 持久化每轮运行、每个方法的状态

状态文件位置: train/runs/{run_id}/state.json

状态机:
  not_started → in_progress → completed
                            → failed (错误后可 retry → in_progress)
"""

import json
import os
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional


class TrainState:
    def __init__(self, run_dir: Path, methods: list[str], config_snapshot: dict):
        self.run_dir = Path(run_dir)
        self.state_path = self.run_dir / "state.json"
        self.methods = methods

        if self.state_path.exists():
            self.data = json.loads(self.state_path.read_text())
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            config_json = json.dumps(config_snapshot, sort_keys=True, ensure_ascii=False)
            self.data = {
                "run_id": self.run_dir.name,
                "status": "not_started",
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "config_hash": hashlib.md5(config_json.encode()).hexdigest()[:8],
                "methods": {},
            }
            for m in methods:
                self.data["methods"][m] = self._empty_method_state()
            self._save()

    def _empty_method_state(self) -> dict:
        return {
            "status": "not_started",
            "started_at": None,
            "finished_at": None,
            "current_epoch": None,
            "current_step": None,
            "total_steps": None,
            "last_checkpoint": None,
            "best_checkpoint": None,
            "best_metric": None,
            "best_metric_name": None,
            "trainable_params": None,
            "total_params": None,
            "error": None,
        }

    def _save(self):
        self.data["updated_at"] = now_iso()
        self.state_path.write_text(
            json.dumps(self.data, indent=2, ensure_ascii=False) + "\n"
        )

    # ── 写入方法 ──
    def method_start(self, method: str):
        self.data["methods"][method]["status"] = "in_progress"
        self.data["methods"][method]["started_at"] = now_iso()
        self.data["methods"][method]["error"] = None
        self._save()

    def method_progress(self, method: str, epoch: float, step: int, total_steps: int):
        m = self.data["methods"][method]
        m["current_epoch"] = round(epoch, 2)
        m["current_step"] = step
        m["total_steps"] = total_steps
        self._save()

    def method_checkpoint(self, method: str, checkpoint_path: str, metric: Optional[float] = None, metric_name: str = "eval_loss"):
        m = self.data["methods"][method]
        m["last_checkpoint"] = checkpoint_path
        if metric is not None:
            if m["best_metric"] is None or (
                (metric_name == "eval_loss" and metric < m["best_metric"])
                or (metric_name != "eval_loss" and metric > m["best_metric"])
            ):
                m["best_metric"] = metric
                m["best_metric_name"] = metric_name
                m["best_checkpoint"] = checkpoint_path
        self._save()

    def method_complete(self, method: str):
        m = self.data["methods"][method]
        m["status"] = "completed"
        m["finished_at"] = now_iso()
        m["error"] = None
        # 更新总体状态
        if all(self.data["methods"][m]["status"] == "completed" for m in self.methods):
            self.data["status"] = "completed"
        self._save()

    def method_failed(self, method: str, error: str):
        m = self.data["methods"][method]
        m["status"] = "failed"
        m["finished_at"] = now_iso()
        m["error"] = error
        self.data["status"] = "partial_failed"
        self._save()

    def method_set_params(self, method: str, trainable: int, total: int):
        self.data["methods"][method]["trainable_params"] = trainable
        self.data["methods"][method]["total_params"] = total
        self._save()

    # ── 读取方法 ──
    def can_resume(self, method: str) -> bool:
        """检查 method 是否处于可恢复状态"""
        m = self.data["methods"].get(method, {})
        if m.get("status") in ("in_progress", "failed"):
            ckpt = m.get("last_checkpoint")
            if ckpt and Path(ckpt).exists():
                return True
        return False

    def needs_run(self, method: str) -> bool:
        """方法是否需要运行（未开始/失败/bare永远可跑）"""
        m = self.data["methods"].get(method, {})
        return m.get("status") in ("not_started", "failed") or method == "bare"

    # ── 展示 ──
    def print_summary(self):
        print(f"\n📋 运行状态: {self.data['run_id']}")
        print(f"   总状态: {self.data['status']}")
        for m in self.methods:
            d = self.data["methods"].get(m, {})
            icon = {"completed": "✅", "in_progress": "🔄", "failed": "❌"}.get(d.get("status", ""), "⏳")
            extra = ""
            if d.get("current_step") is not None:
                extra = f"  step {d['current_step']}/{d.get('total_steps','?')}"
            if d.get("best_metric") is not None:
                extra += f"  best_{d.get('best_metric_name','loss')}={d['best_metric']:.4f}"
            print(f"   {icon} {m:6s}  [{d.get('status','?')}] {extra}")


def now_iso() -> str:
    return datetime.now().isoformat()
