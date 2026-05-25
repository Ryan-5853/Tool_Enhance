# 模型评测 — 操作手册

## 前置条件

训练必须先完成，产生 `train/runs/{run_id}/checkpoints/` 下的模型文件。

---

## 启动命令

### 评测最近一次训练

```bash
python3 eval/evaluate.py
```

自动找到最新 run，加载四种方法（bare/full/lora/dora），跑完整对比。

### 评测指定运行

```bash
python3 eval/evaluate.py --run 2026-05-09_0227_default
```

### 评测指定方法

```bash
python3 eval/evaluate.py --method lora
python3 eval/evaluate.py --run 2026-05-09_0227_default --method full
```

### 评测所有历史运行

```bash
python3 eval/evaluate.py --run all
```

---

## 评测维度

### Level 1: 严格匹配

| 指标 | 含义 |
|------|------|
| Tool 选择准确率 | `tool` 字段是否完全一致 |
| 参数精确匹配率 | 所有参数 key + value 完全一致 |
| JSON 合法率 | 输出是否能被 `json.loads` 解析 |
| 格式纯净率 | 是否纯 JSON（无 markdown 包裹/多余文字） |

### Level 2: 模糊匹配

| 指标 | 含义 | 例子 |
|------|------|------|
| 参数语义匹配率 | 规范化后比较 | `"北京 "` ≈ `"北京"`；`2+3*4` ≡ `3*4+2` |
| 必填参数召回率 | 按 `configs/tools.yaml` 的 required schema 计算 | 只统计真正必填字段 |

### 额外分解

新的评测结果还会输出：

| 分解维度 | 说明 |
|----------|------|
| `breakdowns.sample_type` | 单调用 / 多调用 / no-tool 的分组指标 |
| `breakdowns.length_bucket` | 按用户输入长度分桶的指标 |
| `multi_call.multi_tool_set_f1` | 多调用工具集合的无序 F1 |
| `multi_call.multi_call_length_match_rate` | 多调用预测长度是否与 GT 一致 |

---

## 输出

### 控制台

```
==================== 四种方法评测对比报告 ====================

── Level 1: 严格匹配 ─────────────────────────────────────
指标                    bare         full         lora         dora
  Tool 选择准确率        45.2%        92.1%        88.3%        90.5%
  参数精确匹配率         22.3%        79.5%        73.2%        76.8%
  JSON 合法率            61.0%        98.5%        96.0%        97.5%
  格式纯净率             35.0%        95.0%        91.0%        93.0%

── Level 2: 模糊匹配 ─────────────────────────────────────
  参数语义匹配率          58.0%        88.0%        85.0%        87.0%
  必填参数召回率          72.0%        96.0%        92.0%        94.0%

── 相对裸模型提升 ─────────────────────────────────────────
  full: 绝对提升 +46.9% | 相对提升 +103.8%
  lora: 绝对提升 +43.1%
  dora: 绝对提升 +45.3%

── 格式违规分布 ─────────────────────────────────────────
  bare: markdown=45 invalid_json=18
  lora: markdown=12 extra_text=5

── 工具混淆矩阵 ──────────────────────────────────────────
  lora: read_file → get_definition (3次)
        web_search → get_definition (2次)
```

### 文件输出

```
train/runs/{run_id}/results/
├── summary.json                      # 汇总对比（结构化，可画图）
├── bare_eval.json                    # 裸模型详细结果
├── full_eval.json                    # 全参微调详细结果
├── lora_eval.json                    # LoRA 详细结果
└── dora_eval.json                    # DoRA 详细结果
```

`summary.json` 可直接用于报告画图：

```python
import json, matplotlib.pyplot as plt
data = json.load(open("train/runs/xxx/results/summary.json"))
methods = list(data["methods"].keys())
scores = [data["methods"][m]["tool_accuracy"] for m in methods]
plt.bar(methods, scores)
```
