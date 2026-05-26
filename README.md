# Tool_Enhance — LLM 微调测试工程（v2）

> 目标：微调 **0.5B 模型**，使其具备 **30 种工具的精准调用能力**，并支持 **多工具串联调用**。

## 快速起步

```bash
cd /home/ryan/Tool_Enhance
cp .env.example .env   # 编辑 .env 填入推理后端配置

# 生成全部数据集（30 工具 × 150 条 + 4500 条多调用 + 负样本 = ~9300 条）
.venv/bin/python3 dataset/generation/generate.py

# 发起 sweep 对比验证
.venv/bin/python3 train/sweep.py --dry-run    # 预览任务
.venv/bin/python3 train/sweep.py               # 全量执行
.venv/bin/python3 train/sweep.py --results     # 查看结果
```

详细说明 → [dataset/README.md](dataset/README.md)

---

## 工程结构

```
Tool_Enhance/
├── configs/                 # 配置中心
│   ├── tools.yaml           #   30 个工具定义 (schema)
│   └── system_prompt.yaml   #   系统提示词（含多调用格式）
├── dataset/                 # 数据集
│   ├── generation/          #   数据集生成 (generate.py)
│   │   ├── generate.py      #     v2: 单工具 + 多调用 + 负样本
│   │   └── README.md        #     数据集操作手册
│   └── raw/                 #   原始数据输出
│       ├── {tool}_samples.jsonl  # 各工具独立样本
│       ├── _multi_call_samples.jsonl  # 多调用场景
│       ├── _no_tool_samples.jsonl     # 负样本
│       └── all_training_data.jsonl    # 合并训练数据
├── train/                   # 模型训练
│   ├── train.py             #   训练入口
│   ├── sweep.py             #   批量实验执行器
│   ├── configs/
│   │   ├── default.yaml     #   默认训练参数
│   │   └── sweep.yaml       #   sweep 任务定义
│   └── runs/                #   每次运行独立目录
├── eval/                    # 评测
│   ├── correct_eval.py      #   修正评测（HF held-out）
│   ├── inference.py         #   推理管线
│   └── metrics.py           #   评测指标 v2（含调用级）
├── .env.example             # 推理后端配置模板
└── README.md
```

---

## 已敲定的规格

| 项目 | v2 决定 |
|------|---------|
| 任务 | Tool Calling — 用户输入 → JSON 工具调用（单次/多次） |
| 工具数 | **30 个**（9 大类，同类有易混淆边界） |
| 基座模型 | `/home/ryan/Tool_Enhance/Qwen2.5-0.5B-Instruct` |
| 训练数据 | ~**9300 条**（30 工具 × 150 + 4500 多调用 + 300 负样本） |
| 输出格式 | 单次 `{"tool":"...","params":{...}}` / 多次 `[{...}, ...]` |
| 训练格式 | ChatML (system + user + assistant) |
| 测评指标 | 样本级 + **调用级** tool accuracy / param exact match |

## 30 个工具清单

| # | 工具 | 参数 | 类别 |
|:-:|------|------|:----:|
| 1 | `get_weather` | city(必) | 天气 |
| 2 | `get_forecast` | city(必), days(可) | 天气 |
| 3 | `get_air_quality` | city(必) | 天气 |
| 4 | `web_search` | query(必) | 检索 |
| 5 | `news_search` | query(必), source(可) | 检索 |
| 6 | `image_search` | query(必), count(可) | 检索 |
| 7 | `calculator` | expression(必) | 运算 |
| 8 | `unit_converter` | value(必), from_unit(必), to_unit(必) | 运算 |
| 9 | `currency_converter` | amount(必), from_currency(必), to_currency(必) | 运算 |
| 10 | `send_email` | to(必), subject(必), body(必) | 通信 |
| 11 | `send_message` | to(必), message(必) | 通信 |
| 12 | `schedule_meeting` | title(必), time(必), attendees(可) | 通信 |
| 13 | `translate_text` | text(必), target_lang(必) | 文本 |
| 14 | `summarize` | text(必), max_length(可) | 文本 |
| 15 | `check_grammar` | text(必) | 文本 |
| 16 | `paraphrase` | text(必), style(可) | 文本 |
| 17 | `read_file` | path(必) | 文件 |
| 18 | `write_file` | path(必), content(必) | 文件 |
| 19 | `copy_file` | source(必), destination(必) | 文件 |
| 20 | `delete_file` | path(必) | 文件 |
| 21 | `list_directory` | path(必) | 文件 |
| 22 | `search_in_file` | path(必), keyword(必) | 文件 |
| 23 | `get_time` | timezone(可) | 日程 |
| 24 | `create_reminder` | message(必), time(必) | 日程 |
| 25 | `list_reminders` | (无) | 日程 |
| 26 | `delete_reminder` | reminder_id(必) | 日程 |
| 27 | `generate_code` | language(必), description(必) | 代码 |
| 28 | `explain_code` | code(必), language(可) | 代码 |
| 29 | `debug_code` | code(必), language(可), error_message(可) | 代码 |
| 30 | `get_definition` | word(必) | 知识 |

## 多调用场景

50% 的训练数据为多工具调用场景，示例：

| 用户输入 | 模型输出 |
|----------|----------|
| "帮我查北京天气和明天预报" | `[{"tool":"get_weather","params":{"city":"北京"}}, {"tool":"get_forecast","params":{"city":"北京","days":1}}]` |
| "读取config.json，复制到backup" | `[{"tool":"read_file","params":{"path":"config.json"}}, {"tool":"copy_file","params":{"source":"config.json","destination":"backup.json"}}]` |
| "把这段话翻译成英文再润色一下" | `[{"tool":"translate_text","params":{"text":"...","target_lang":"English"}}, {"tool":"paraphrase","params":{"text":"..."}}]` |

## Sweep 批量实验

```bash
# 预览任务
.venv/bin/python3 train/sweep.py --dry-run

# 跑全量
.venv/bin/python3 train/sweep.py

# 只跑指定任务
.venv/bin/python3 train/sweep.py --tasks lora_r8

# 查看进度/结果
.venv/bin/python3 train/sweep.py --status
.venv/bin/python3 train/sweep.py --results

# 续接
.venv/bin/python3 train/sweep.py --resume
```

结果存储在 `train/sweeps/sweep_YYYYMMDD_HHMM/`，包含：
- `sweep_state.json` — 进度追踪
- `results.json` — 训练/评测汇总
- `eval.json` — 完整评测数据

## 修正评测

> ⚠ 建议统一使用修正后的评测链路。当前 `eval/evaluate.py` 和 `eval/correct_eval.py` 都走同一套分层 held-out 切分，但历史产物里的旧 `summary.json` 仍不可直接比较：

```bash
# 评测整个 sweep
.venv/bin/python3 eval/correct_eval.py --sweep train/sweeps/sweep_XXXX

# 评测单个 run
.venv/bin/python3 eval/correct_eval.py --run 2026-05-09_XXXX_lora_r8_e1

# 评测所有
.venv/bin/python3 eval/correct_eval.py --run all
```

输出调用级指标（call-level），并额外提供单调用 / 多调用 / no-tool / 长度分桶的分解统计，更适合检查公平性偏差。

## 已知的评估问题

- `train/data.py` 和两个评测入口都使用同一套确定性分层切分逻辑，按样本类型和输入长度分桶保持大致平衡
- 评测默认 `max_length=4096`，与训练配置对齐；如果改小，需要同时看长样本分桶结果
- 所有历史原始 `summary.json` 结果都不应和新的 `correct_summary.json` 直接对比

## 行为对照 WebUI

仓库内置一个轻量 WebUI，用来直观对比微调前后模型的输出行为。它会把同一个 `system prompt` 和同一个 `user prompt` 同时发送给两个 llama.cpp / OpenAI 兼容后端，并自动标记 JSON 是否合法、输出是否纯净、格式/结构问题数量，以及左右 JSON 的关键差异。

```bash
# 先分别启动两个 OpenAI 兼容推理后端，例如 llama.cpp server:
#   http://127.0.0.1:8000/v1
#   http://127.0.0.1:8001/v1

cd /home/ryan/Tool_Enhance
.venv/bin/python3 webui/app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

可选环境变量：

```bash
export LLMUI_LEFT_NAME=Base
export LLMUI_LEFT_BASE_URL=http://127.0.0.1:8000/v1
export LLMUI_LEFT_MODEL=base

export LLMUI_RIGHT_NAME=Finetuned
export LLMUI_RIGHT_BASE_URL=http://127.0.0.1:8001/v1
export LLMUI_RIGHT_MODEL=finetuned
```

更多说明见 [webui/README.md](webui/README.md)。
