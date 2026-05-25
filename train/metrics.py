"""
Metrics Logger — 实时记录训练指标到 JSONL，方便后续写报告/画图

用法:
  from train.metrics import MetricsLoggerCallback
  trainer.add_callback(MetricsLoggerCallback(metrics_path, state, method))

输出: train/runs/{run_id}/metrics/{method}_metrics.jsonl
每行: {"step": 10, "epoch": 0.5, "loss": 2.345, "learning_rate": 5e-4, ...}
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from transformers import TrainerCallback, TrainerState, TrainerControl


class MetricsLoggerCallback(TrainerCallback):
    """
    在每个 logging step 将指标写入 JSONL 文件。

    同时可选地通知 TrainState 更新进度。
    """

    def __init__(
        self,
        metrics_path: Path,
        state_manager: Optional["TrainState"] = None,
        method_name: str = "",
    ):
        self.metrics_path = Path(metrics_path)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_manager = state_manager
        self.method_name = method_name
        self._fh = None

    def _get_fh(self):
        if self._fh is None:
            self._fh = open(self.metrics_path, "a", encoding="utf-8")
        return self._fh

    def on_log(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """记录 metrics 到 JSONL"""
        if not state.log_history:
            return

        latest = state.log_history[-1]
        # 只记录有 loss 的 step（过滤掉纯 eval 的）
        if "loss" not in latest:
            return

        record = {
            "step": latest.get("step", state.global_step),
            "epoch": round(latest.get("epoch", 0), 4),
            "loss": latest.get("loss"),
            "learning_rate": latest.get("learning_rate"),
            "grad_norm": latest.get("grad_norm"),
            "timestamp": datetime.now().isoformat(),
        }
        # 去除 None
        record = {k: v for k, v in record.items() if v is not None}

        fh = self._get_fh()
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()

        # 更新 state
        if self.state_manager and self.method_name:
            total = state.max_steps if state.max_steps > 0 else None
            if total:
                self.state_manager.method_progress(
                    self.method_name,
                    latest.get("epoch", 0),
                    state.global_step,
                    total,
                )

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """记录 checkpoint"""
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if self.state_manager and self.method_name:
            # 取最好的 metric
            best_metric = state.best_metric if state.best_metric is not None else None
            best_name = args.metric_for_best_model or "eval_loss"
            self.state_manager.method_checkpoint(
                self.method_name, checkpoint_dir, best_metric, best_name
            )

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None
