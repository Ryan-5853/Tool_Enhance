# LLM 行为对照 WebUI

这个 WebUI 用于直观对比微调前后 LLM 的工具调用行为：

- 左右两个聊天框使用同一个 `system prompt` 和同一个 `user prompt`
- 左右分别连接两个独立的 llama.cpp / OpenAI 兼容推理后端
- 两个后端并行推理
- 自动判断输出是否为纯净 JSON、JSON 是否合法、存在几处格式/结构问题
- 自动高亮 JSON 字段、参数值，以及左右输出中不一致的关键路径

实现是纯标准库 Python，不需要额外安装前端或后端框架。

## 启动

先分别启动两个 llama.cpp server，确保它们提供 OpenAI 兼容接口，例如：

```bash
# 端口和模型路径按你的机器调整
llama-server -m /path/to/base.gguf --port 8000
llama-server -m /path/to/finetuned.gguf --port 8001
```

然后启动 WebUI：

```bash
cd /home/ryan/Tool_Enhance
.venv/bin/python3 webui/app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

## 环境变量

可以通过 `.env` 或启动前的环境变量预填两个后端：

```bash
export LLMUI_LEFT_NAME=Base
export LLMUI_LEFT_BASE_URL=http://127.0.0.1:8000/v1
export LLMUI_LEFT_API_KEY=sk-local
export LLMUI_LEFT_MODEL=base

export LLMUI_RIGHT_NAME=Finetuned
export LLMUI_RIGHT_BASE_URL=http://127.0.0.1:8001/v1
export LLMUI_RIGHT_API_KEY=sk-local
export LLMUI_RIGHT_MODEL=finetuned

export WEBUI_HOST=127.0.0.1
export WEBUI_PORT=7860
```

如果没有设置 `LLMUI_*`，WebUI 会回退使用已有的 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`GENERATOR_MODEL`。

## 判断项

当前页面会给每侧输出打出这些辅助判断：

| 项 | 含义 |
|----|------|
| `clean` / `dirty` | 是否是无前后缀、无 Markdown 包裹、结构检查通过的纯 JSON |
| `json valid` / `json invalid` | `json.loads` 是否可以解析 |
| `issues` | 发现的问题数量 |
| 字段高亮 | JSON key、字符串、数字、null 等基础语法高亮 |
| 差异高亮 | 左右输出 JSON 可解析时，高亮左右不一致的路径 |

结构检查默认面向本项目训练格式：

```json
{"tool": "工具名", "parameters": {}}
```

多工具调用时支持数组：

```json
[{"tool": "工具名", "parameters": {}}]
```

