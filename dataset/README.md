# 数据集生成 — 操作手册

## 前置条件

```bash
cd /home/ryan/Tool_Enhance

# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置推理后端
cp .env.example .env
# 编辑 .env 填入你的 OPENAI_BASE_URL / API_KEY / GENERATOR_MODEL
```

---

## 启动生成

### 单工具测试（先跑一个验证链路）

```bash
python3 dataset/generation/generate.py --tool get_weather --samples 20
```

成功后再跑全量。

### 全量生成

```bash
python3 dataset/generation/generate.py --tool all --samples 200
```

预计耗时：~5-10 分钟（取决于推理后端速度）

### Dry Run（查看 prompt 不调 API）

```bash
python3 dataset/generation/generate.py --tool get_weather --samples 5 --dry-run
```

---

## 输出文件

```
dataset/raw/
├── get_weather_samples.jsonl    # 200 条
├── web_search_samples.jsonl     # 200 条
├── calculator_samples.jsonl     # 200 条
├── get_time_samples.jsonl       # 200 条
├── send_email_samples.jsonl     # 200 条
├── translate_samples.jsonl      # 200 条
├── read_file_samples.jsonl      # 200 条
├── create_reminder_samples.jsonl# 200 条
├── get_definition_samples.jsonl # 200 条
├── generate_code_samples.jsonl  # 200 条
├── _no_tool_samples.jsonl       # 200 条 负样本
└── all_training_data.jsonl      # 2200 条 ChatML 合并（直接喂训练）
```

单条样本格式（raw）:
```json
{"input": "北京今天天气怎么样", "output": {"tool": "get_weather", "parameters": {"city": "北京"}}}
```

训练用 ChatML 格式（all_training_data.jsonl）:
```json
{"messages": [{"role": "system", "content": "你是一个工具调用助手..."}, {"role": "user", "content": "北京今天天气怎么样"}, {"role": "assistant", "content": "{\"tool\": \"get_weather\", \"parameters\": {\"city\": \"北京\"}}"}]}
```

---

## 生成后校验

```bash
python3 dataset/validation/validate.py
```

检查项：JSON 合法性、必填参数完整性、各工具数量分布。

---

## 人工抽查命令

```bash
# 抽看 get_weather 前 5 条
head -5 dataset/raw/get_weather_samples.jsonl | python3 -m json.tool

# 统计各工具数量
wc -l dataset/raw/*_samples.jsonl

# 查看合并数据集总条数
wc -l dataset/raw/all_training_data.jsonl
```
