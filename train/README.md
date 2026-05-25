# 模型训练 — 操作手册

## 前置条件

```bash
cd /home/ryan/Tool_Enhance
pip install -r requirements.txt
python3 -c "import torch; print(torch.cuda.get_device_name(0))"
```

数据集需先存在于 `dataset/raw/all_training_data.jsonl`。

---

## 启动命令

### 全量对比（推荐）

```bash
python3 train/train.py --method all
```

按 bare → full → lora → dora 顺序执行，中间出错自动跳过继续下一个。

### 单方法

```bash
python3 train/train.py --method lora
```

### 多轮对比（不同超参）

```bash
# 1. 编辑 train/configs/default.yaml 改超参
# 2. 打标签区分运行
python3 train/train.py --method all --tag higher_lr
python3 train/train.py --method all --tag r8_alpha16
```

### 断点续训

```bash
# 默认开启，中断后直接重跑相同命令即可恢复
python3 train/train.py --method all

# 强制从头开始
python3 train/train.py --method all --no-resume
```

### 查看历史

```bash
python3 train/train.py --status
```

---

## 运行目录结构

```
train/runs/2026-05-09_0227_default/     ← 一次运行的根目录
├── state.json                           # 训练状态（断点续训依据）
├── config.yaml                          # 本次使用的配置快照
├── checkpoints/
│   ├── bare/model_info.json             # 裸模型元信息
│   ├── full/                            # 全参权重 + tokenizer
│   │   ├── checkpoint-100/              # 中间 checkpoint
│   │   ├── checkpoint-200/
│   │   ├── trainer_state.json           # optimizer/scheduler 状态
│   │   └── model.safetensors
│   ├── lora/                            # LoRA adapter
│   │   ├── checkpoint-100/
│   │   ├── adapter_model.safetensors
│   │   └── adapter_config.json
│   └── dora/                            # DoRA adapter
├── metrics/
│   ├── full_metrics.jsonl               # 逐 step 指标（loss/lr/grad_norm）
│   ├── lora_metrics.jsonl
│   └── dora_metrics.jsonl
├── logs/
│   ├── full/                            # TensorBoard 日志
│   ├── lora/
│   └── dora/
└── results/                             # 预留评测产出
```

---

## state.json 结构

每次训练自动维护，断点续训的核心：

```json
{
  "run_id": "2026-05-09_0227_default",
  "status": "partial_failed",
  "config_hash": "a1b2c3d4",
  "methods": {
    "bare":    {"status": "completed", ...},
    "full":    {"status": "completed", ...},
    "lora":    {"status": "failed",
                "last_checkpoint": "runs/.../checkpoints/lora/checkpoint-100",
                "error": "CUDA out of memory"},
    "dora":    {"status": "not_started", ...}
  }
}
```

- `failed` + `last_checkpoint` 存在 → 重跑自动恢复
- `completed` → 跳过不重跑（除非加 `--no-resume`）
- `not_started` → 正常开始

---

## metrics JSONL 格式

每行一个 step，直接用 pandas/matplotlib 分析：

```jsonl
{"step":10,"epoch":0.05,"loss":2.34,"learning_rate":4.8e-06,"grad_norm":1.2,"timestamp":"..."}
{"step":20,"epoch":0.10,"loss":1.98,"learning_rate":1.2e-05,"grad_norm":0.9,"timestamp":"..."}
```

画图示例：

```python
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_json("train/runs/{run}/metrics/full_metrics.jsonl", lines=True)
plt.plot(df["step"], df["loss"])
plt.savefig("loss_curve.png")
```

---

## 超参调整

编辑 `train/configs/default.yaml`，四种方法各有独立配置块。修改后加 `--tag` 重新训练即可保留所有历史：

```
train/runs/
├── 2026-05-09_0227_default/     # 默认配置
├── 2026-05-09_0300_higher_lr/   # 提高学习率
└── 2026-05-09_0400_r8_alpha16/  # LoRA rank=8 alpha=16
```

---

## 网格搜索 (Sweep)

一键跑 LoRA/DoRA 在 rank×epoch 组合下的对比实验，带自动重试，适合通宵运行。

### 配置网格

编辑 `train/configs/sweep.yaml`:

```yaml
grid:
  method:     [lora, dora]
  lora_r:     [4, 8, 16]
  lora_alpha: [8, 16, 32]     # alpha = 2×r
  epochs:     [5, 3, 3]        # rank 越小 epoch 越多

retry:
  max_attempts: 3
  retry_delay: 30
```

### 启动

```bash
# 预览任务列表
python3 train/sweep.py --dry-run

# 启动 sweep（通宵跑）
python3 train/sweep.py

# 中断后继续
python3 train/sweep.py --resume

# 查看进度
python3 train/sweep.py --status
```

### 输出

```
train/sweeps/sweep_20260509_0300/
├── sweep_state.json         # 进度追踪
├── config_lora_r4_e5.yaml   # 各任务临时 config
├── config_lora_r8_e3.yaml
...
```

每次任务调用 train.py，产物落在 `train/runs/{timestamp}_{tag}/`，与手动训练完全一致。

---

## 故障排查

| 症状 | 解决 |
|------|------|
| CUDA OOM | 减小 `per_device_train_batch_size`，增大 `gradient_accumulation_steps` |
| 训练中断 | 直接重跑相同命令，自动从 checkpoint 恢复 |
| 强制重跑某方法 | `--no-resume` 跳过恢复逻辑 |
| HF 下载失败 | `export HF_ENDPOINT=https://hf-mirror.com` |
| 查看训练进度 | `python3 train/train.py --status` |
