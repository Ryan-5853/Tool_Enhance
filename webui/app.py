#!/usr/bin/env python3
"""
Dual-model WebUI for side-by-side LLM behavior comparison.

Features:
  - Shared system prompt and user prompt
  - Two independent llama.cpp/OpenAI-compatible backends
  - Parallel inference
  - JSON validity / cleanliness / schema checks
  - Syntax-highlighted, parameter-focused rendering
"""

from __future__ import annotations

import html
import json
import os
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
DEFAULT_PORT = int(os.environ.get("WEBUI_PORT", "7860"))


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def load_default_system_prompt() -> str:
    prompt_file = BASE_DIR / "configs" / "system_prompt.yaml"
    if not prompt_file.exists():
        return (
            "你是一个工具调用助手。根据用户输入生成严格 JSON。"
            "只输出 JSON，不要输出解释、前后缀或 Markdown。"
        )

    text = prompt_file.read_text(encoding="utf-8")
    marker = "training_system_prompt:"
    idx = text.find(marker)
    if idx < 0:
        marker = "system_prompt:"
        idx = text.find(marker)
    if idx < 0:
        return (
            "你是一个工具调用助手。根据用户输入生成严格 JSON。"
            "只输出 JSON，不要输出解释、前后缀或 Markdown。"
        )

    lines = text[idx:].splitlines()
    block_started = False
    block: list[str] = []
    base_indent = None
    for line in lines[1:]:
        if not block_started:
            if not line.strip():
                continue
            if "|" not in lines[0] and not line.startswith("  "):
                break
            block_started = True
            base_indent = len(line) - len(line.lstrip(" "))
        indent = len(line) - len(line.lstrip(" "))
        if line.strip() and base_indent is not None and indent < base_indent:
            break
        block.append(line[base_indent:] if base_indent is not None and len(line) >= base_indent else line)
    prompt = "\n".join(block).strip()
    return prompt or (
        "你是一个工具调用助手。根据用户输入生成严格 JSON。"
        "只输出 JSON，不要输出解释、前后缀或 Markdown。"
    )


def normalize_base_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        url = "http://127.0.0.1:8000/v1"
    return url.rstrip("/")


def make_chat_request(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: int = 180,
) -> str:
    endpoint = f"{normalize_base_url(base_url)}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} from {endpoint}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Unable to reach {endpoint}: {exc.reason}") from exc

    data = json.loads(raw)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Model response missing choices: {raw[:500]}")
    choice0 = choices[0] or {}
    message = choice0.get("message") or {}
    content = message.get("content")
    if content is None:
        content = choice0.get("text")
    if content is None:
        raise RuntimeError(f"Model response missing text content: {raw[:500]}")
    return str(content)


def extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return stripped

    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.S | re.I)
    if fenced:
        return fenced.group(1).strip()

    first_brace = min((i for i in [stripped.find("{"), stripped.find("[")] if i != -1), default=-1)
    if first_brace == -1:
        return stripped

    last_curly = stripped.rfind("}")
    last_square = stripped.rfind("]")
    if last_curly == -1 and last_square == -1:
        return stripped[first_brace:].strip()
    last_brace = max(last_curly, last_square)
    return stripped[first_brace : last_brace + 1].strip()


def is_markdown_fenced(text: str) -> bool:
    return "```" in text


def count_top_level_schema_issues(value: Any) -> list[str]:
    issues: list[str] = []

    def validate_item(item: Any, path: str) -> None:
        if not isinstance(item, dict):
            issues.append(f"{path}: 顶层条目不是对象")
            return
        allowed = {"tool", "parameters"}
        missing = allowed - set(item.keys())
        extra = set(item.keys()) - allowed
        if missing:
            issues.append(f"{path}: 缺少字段 {', '.join(sorted(missing))}")
        if extra:
            issues.append(f"{path}: 多余字段 {', '.join(sorted(extra))}")
        params = item.get("parameters")
        if params is not None and not isinstance(params, dict):
            issues.append(f"{path}.parameters: 不是对象")

    if isinstance(value, dict):
        validate_item(value, "$")
    elif isinstance(value, list):
        if not value:
            issues.append("$: 空数组")
        for idx, item in enumerate(value):
            validate_item(item, f"$[{idx}]")
    else:
        issues.append("$: 顶层不是对象或数组")

    return issues


def canonicalize_for_diff(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: canonicalize_for_diff(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [canonicalize_for_diff(v) for v in value]
    return value


def collect_diff_paths(left: Any, right: Any, path: str = "$") -> set[str]:
    diffs: set[str] = set()
    if type(left) != type(right):
        diffs.add(path)
        return diffs

    if isinstance(left, dict):
        keys = set(left) | set(right)
        for key in keys:
            child_path = f"{path}.{key}"
            if key not in left or key not in right:
                diffs.add(child_path)
                continue
            diffs |= collect_diff_paths(left[key], right[key], child_path)
        return diffs

    if isinstance(left, list):
        max_len = max(len(left), len(right))
        for idx in range(max_len):
            child_path = f"{path}[{idx}]"
            if idx >= len(left) or idx >= len(right):
                diffs.add(child_path)
                continue
            diffs |= collect_diff_paths(left[idx], right[idx], child_path)
        return diffs

    if left != right:
        diffs.add(path)
    return diffs


def analyze_output(raw_text: str, other_value: Any | None = None) -> dict[str, Any]:
    stripped = raw_text.strip()
    candidate = extract_json_candidate(raw_text)
    parsed = None
    parse_error = None
    try:
        parsed = json.loads(candidate)
    except Exception as exc:
        parse_error = str(exc)

    issues: list[str] = []
    if not stripped:
        issues.append("空输出")
    if is_markdown_fenced(raw_text):
        issues.append("包含 Markdown 代码块")
    if candidate != stripped:
        issues.append("存在前后缀噪声")
    if parse_error:
        issues.append("JSON 解析失败")
    elif parsed is not None:
        issues.extend(count_top_level_schema_issues(parsed))

    clean = (
        not issues
        and candidate == stripped
        and parsed is not None
    )

    diff_paths: set[str] = set()
    normalized = canonicalize_for_diff(parsed) if parsed is not None else None
    if parsed is not None and other_value is not None:
        diff_paths = collect_diff_paths(normalized, canonicalize_for_diff(other_value))

    return {
        "raw": raw_text,
        "candidate": candidate,
        "parsed": parsed,
        "clean": clean,
        "json_valid": parsed is not None,
        "issue_count": len(dict.fromkeys(issues)),
        "issues": list(dict.fromkeys(issues)),
        "parse_error": parse_error,
        "diff_paths": sorted(diff_paths),
    }


def json_to_html(value: Any, diff_paths: set[str], path: str = "$", indent: int = 0) -> str:
    pad = "&nbsp;" * (indent * 2)
    if isinstance(value, dict):
        parts = [f"{pad}<span class='punct'>{{</span>"]
        items = list(value.items())
        for idx, (key, subvalue) in enumerate(items):
            child_path = f"{path}.{key}"
            key_class = "json-key diff" if child_path in diff_paths else "json-key"
            comma = "," if idx < len(items) - 1 else ""
            parts.append(
                f"{pad}&nbsp;&nbsp;<span class='{key_class}'>&quot;{html.escape(str(key))}&quot;</span>"
                f"<span class='punct'>:</span> {json_to_html(subvalue, diff_paths, child_path, indent + 1)}<span class='punct'>{comma}</span>"
            )
        parts.append(f"{pad}<span class='punct'>}}</span>")
        return "<br>".join(parts)

    if isinstance(value, list):
        parts = [f"{pad}<span class='punct'>[</span>"]
        for idx, item in enumerate(value):
            child_path = f"{path}[{idx}]"
            comma = "," if idx < len(value) - 1 else ""
            parts.append(
                f"{pad}&nbsp;&nbsp;{json_to_html(item, diff_paths, child_path, indent + 1)}"
                f"<span class='punct'>{comma}</span>"
            )
        parts.append(f"{pad}<span class='punct'>]</span>")
        return "<br>".join(parts)

    if isinstance(value, str):
        cls = "json-string diff" if path in diff_paths else "json-string"
        return f"<span class='{cls}'>&quot;{html.escape(value)}&quot;</span>"
    if value is True:
        cls = "json-literal diff" if path in diff_paths else "json-literal"
        return f"<span class='{cls}'>true</span>"
    if value is False:
        cls = "json-literal diff" if path in diff_paths else "json-literal"
        return f"<span class='{cls}'>false</span>"
    if value is None:
        cls = "json-literal diff" if path in diff_paths else "json-literal"
        return f"<span class='{cls}'>null</span>"
    cls = "json-number diff" if path in diff_paths else "json-number"
    return f"<span class='{cls}'>{html.escape(str(value))}</span>"


def raw_to_html(raw_text: str) -> str:
    escaped = html.escape(raw_text)
    escaped = escaped.replace("\n", "<br>")
    return escaped


def format_badge(label: str, active: bool) -> str:
    cls = "badge ok" if active else "badge bad"
    return f"<span class='{cls}'>{html.escape(label)}</span>"


def build_backend_config(prefix: str, form: dict[str, str]) -> dict[str, str]:
    return {
        "base_url": form.get(f"{prefix}_base_url", ""),
        "api_key": form.get(f"{prefix}_api_key", ""),
        "model": form.get(f"{prefix}_model", ""),
        "name": form.get(f"{prefix}_name", prefix.upper()),
    }


def execute_comparison(payload: dict[str, Any]) -> dict[str, Any]:
    system_prompt = str(payload.get("system_prompt", "")).strip()
    user_prompt = str(payload.get("user_prompt", "")).strip()
    if not user_prompt:
        raise ValueError("user_prompt 不能为空")

    temperature = float(payload.get("temperature", 0.2))
    max_tokens = int(payload.get("max_tokens", 256))

    history_a = payload.get("history_a") or []
    history_b = payload.get("history_b") or []
    if not isinstance(history_a, list):
        history_a = []
    if not isinstance(history_b, list):
        history_b = []

    backend_a = payload.get("backend_a") or {}
    backend_b = payload.get("backend_b") or {}

    messages_a = [{"role": "system", "content": system_prompt}] + list(history_a)
    messages_b = [{"role": "system", "content": system_prompt}] + list(history_b)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(
            make_chat_request,
            base_url=str(backend_a.get("base_url", "")),
            api_key=str(backend_a.get("api_key", "")),
            model=str(backend_a.get("model", "")),
            messages=messages_a + [{"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        future_b = pool.submit(
            make_chat_request,
            base_url=str(backend_b.get("base_url", "")),
            api_key=str(backend_b.get("api_key", "")),
            model=str(backend_b.get("model", "")),
            messages=messages_b + [{"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        output_a = future_a.result()
        output_b = future_b.result()

    left_analysis = analyze_output(output_a)
    right_analysis = analyze_output(output_b)

    left_analysis["diff_paths"] = sorted(
        collect_diff_paths(
            canonicalize_for_diff(left_analysis["parsed"]),
            canonicalize_for_diff(right_analysis["parsed"]),
        )
        if left_analysis["parsed"] is not None and right_analysis["parsed"] is not None
        else []
    )
    right_analysis["diff_paths"] = list(left_analysis["diff_paths"])

    updated_history_a = list(history_a) + [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": output_a},
    ]
    updated_history_b = list(history_b) + [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": output_b},
    ]

    def summarize(analysis: dict[str, Any], backend_name: str) -> dict[str, Any]:
        parsed = analysis["parsed"]
        tool_value = None
        params_value = None
        if isinstance(parsed, dict):
            tool_value = parsed.get("tool")
            params_value = parsed.get("parameters")
        elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            tool_value = [item.get("tool") for item in parsed if isinstance(item, dict)]
            params_value = [item.get("parameters") for item in parsed if isinstance(item, dict)]
        return {
            "backend": backend_name,
            "clean": analysis["clean"],
            "json_valid": analysis["json_valid"],
            "issue_count": analysis["issue_count"],
            "issues": analysis["issues"],
            "tool": tool_value,
            "parameters": params_value,
        }

    return {
        "left": {
            "name": backend_a.get("name", "LEFT"),
            "output": output_a,
            "analysis": left_analysis,
            "summary": summarize(left_analysis, str(backend_a.get("name", "LEFT"))),
            "history": updated_history_a,
        },
        "right": {
            "name": backend_b.get("name", "RIGHT"),
            "output": output_b,
            "analysis": right_analysis,
            "summary": summarize(right_analysis, str(backend_b.get("name", "RIGHT"))),
            "history": updated_history_b,
        },
    }


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LLM Behavior Comparator</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0e1116;
      --panel: #151a22;
      --panel-2: #11151c;
      --line: #2a3240;
      --text: #e7edf7;
      --muted: #98a6bb;
      --accent: #62d0ff;
      --accent-2: #8af29a;
      --warn: #ffcc66;
      --bad: #ff7c8f;
      --good: #7ce08a;
      --diff: #5fd7ff;
      --mono: ui-monospace, SFMono-Regular, SF Mono, Menlo, Consolas, monospace;
      --sans: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
    }
    .wrap {
      max-width: 1800px;
      margin: 0 auto;
      padding: 18px;
    }
    .topbar {
      display: grid;
      grid-template-columns: 1.8fr 1fr 1fr 1fr;
      gap: 12px;
      align-items: start;
      margin-bottom: 14px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-width: 0;
    }
    .panel h2, .panel h3 {
      margin: 0 0 10px 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--text);
      letter-spacing: 0;
    }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
    }
    input, textarea, button {
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--line);
      background: var(--panel-2);
      color: var(--text);
      font-family: var(--sans);
      font-size: 13px;
      outline: none;
    }
    input, textarea {
      padding: 10px 11px;
    }
    textarea {
      resize: vertical;
      min-height: 100px;
      line-height: 1.45;
    }
    input:focus, textarea:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(98, 208, 255, 0.12);
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-bottom: 12px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: 1.5fr 1.5fr 0.6fr 0.6fr;
      gap: 12px;
      margin-bottom: 12px;
    }
    .control-row {
      display: flex;
      gap: 10px;
      align-items: end;
      margin-top: 10px;
    }
    .control-row > * { flex: 1; }
    .control-row .btn-wrap {
      display: flex;
      gap: 10px;
      align-items: stretch;
      flex: 0 0 auto;
    }
    button {
      cursor: pointer;
      padding: 10px 14px;
      font-weight: 650;
      color: #f3f7fb;
      background: linear-gradient(180deg, #1e6b8b, #184e6b);
      border-color: #2c6d8d;
      width: auto;
      min-width: 120px;
    }
    button.secondary {
      background: #212833;
      border-color: #384454;
      color: var(--text);
      min-width: 96px;
    }
    .status {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      min-height: 28px;
      margin-top: 10px;
      color: var(--muted);
      font-size: 12px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      border-radius: 999px;
      border: 1px solid var(--line);
      padding: 3px 8px;
      font-size: 12px;
      line-height: 1.3;
      background: #1b2230;
      white-space: nowrap;
    }
    .badge.ok { color: var(--good); border-color: rgba(124, 224, 138, 0.35); }
    .badge.bad { color: var(--bad); border-color: rgba(255, 124, 143, 0.35); }
    .badge.warn { color: var(--warn); border-color: rgba(255, 204, 102, 0.35); }
    .main {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      align-items: start;
    }
    .chat-panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      min-width: 0;
    }
    .chat-head {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      padding: 12px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.015);
    }
    .chat-head strong {
      font-size: 14px;
      font-weight: 700;
    }
    .chat-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      justify-content: flex-end;
    }
    .chat-body {
      padding: 12px;
      max-height: calc(100vh - 430px);
      overflow: auto;
      background: linear-gradient(180deg, rgba(255,255,255,0.01), transparent);
    }
    .turn {
      margin-bottom: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #10151d;
      overflow: hidden;
    }
    .turn .role {
      padding: 8px 10px;
      font-size: 12px;
      color: var(--muted);
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.02);
    }
    .turn .content {
      padding: 10px;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.6;
    }
    .turn.user .content {
      color: #d7e8ff;
    }
    .turn.assistant .content {
      color: #f1f6ff;
    }
    .analysis {
      border-top: 1px dashed var(--line);
      padding: 10px;
      display: grid;
      gap: 10px;
    }
    .summary-line {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      font-size: 12px;
      color: var(--muted);
    }
    .json-box {
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.65;
      white-space: normal;
      word-break: break-word;
      background: #0b1017;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      overflow: auto;
    }
    .json-key { color: #8bd5ff; }
    .json-string { color: #9be9a8; }
    .json-number { color: #ffcf74; }
    .json-literal { color: #d2a8ff; }
    .punct { color: #8f9db1; }
    .diff {
      background: rgba(95, 215, 255, 0.12);
      border-radius: 4px;
      padding: 0 2px;
      outline: 1px solid rgba(95, 215, 255, 0.22);
    }
    .issues {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .notice {
      color: var(--muted);
      font-size: 12px;
      padding-top: 2px;
    }
    .footer-line {
      margin-top: 12px;
      color: var(--muted);
      font-size: 12px;
    }
    .split-note {
      margin-bottom: 12px;
      color: var(--muted);
      font-size: 12px;
    }
    @media (max-width: 1240px) {
      .topbar { grid-template-columns: 1fr 1fr; }
      .grid-3 { grid-template-columns: 1fr 1fr; }
      .main { grid-template-columns: 1fr; }
      .chat-body { max-height: none; }
    }
    @media (max-width: 780px) {
      .topbar, .grid-2, .grid-3 { grid-template-columns: 1fr; }
      .control-row { flex-direction: column; align-items: stretch; }
      button, button.secondary { width: 100%; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="topbar">
      <div class="panel">
        <h2>System Prompt</h2>
        <textarea id="systemPrompt"></textarea>
        <div class="status">
          <span class="badge warn">shared</span>
          <span class="notice">双后端将使用同一段 system prompt 与同一轮历史上下文。</span>
        </div>
      </div>
      <div class="panel">
        <h2>Backend A</h2>
        <label for="leftName">Name</label>
        <input id="leftName" value="Model A" />
        <label for="leftBaseUrl">Base URL</label>
        <input id="leftBaseUrl" />
        <label for="leftModel">Model</label>
        <input id="leftModel" />
        <label for="leftApiKey">API Key</label>
        <input id="leftApiKey" type="password" />
      </div>
      <div class="panel">
        <h2>Backend B</h2>
        <label for="rightName">Name</label>
        <input id="rightName" value="Model B" />
        <label for="rightBaseUrl">Base URL</label>
        <input id="rightBaseUrl" />
        <label for="rightModel">Model</label>
        <input id="rightModel" />
        <label for="rightApiKey">API Key</label>
        <input id="rightApiKey" type="password" />
      </div>
      <div class="panel">
        <h2>Run</h2>
        <label for="temperature">Temperature</label>
        <input id="temperature" type="number" min="0" max="2" step="0.1" value="0.2" />
        <label for="maxTokens">Max Tokens</label>
        <input id="maxTokens" type="number" min="1" step="1" value="256" />
        <div class="control-row">
          <div class="btn-wrap">
            <button id="sendBtn">Compare</button>
            <button class="secondary" id="clearBtn">Clear</button>
          </div>
        </div>
      </div>
    </div>

    <div class="panel" style="margin-bottom:12px;">
      <h3>Prompt</h3>
      <label for="userPrompt">User prompt</label>
      <textarea id="userPrompt" placeholder="Enter the same user prompt for both backends"></textarea>
      <div id="globalStatus" class="status"></div>
    </div>

    <div class="panel" style="margin-bottom:12px;">
      <h3>Comparison Summary</h3>
      <div id="compareSummary" class="status">No run yet.</div>
    </div>

    <div class="main">
      <div class="chat-panel">
        <div class="chat-head">
          <strong id="leftTitle">Model A</strong>
          <div class="chat-meta" id="leftMeta"></div>
        </div>
        <div class="chat-body" id="leftChat"></div>
      </div>
      <div class="chat-panel">
        <div class="chat-head">
          <strong id="rightTitle">Model B</strong>
          <div class="chat-meta" id="rightMeta"></div>
        </div>
        <div class="chat-body" id="rightChat"></div>
      </div>
    </div>

    <div class="footer-line">
      Endpoint: <span id="endpointHint"></span>
    </div>
  </div>

  <script>
    const state = {
      historyA: [],
      historyB: [],
      busy: false,
    };

    const $ = (id) => document.getElementById(id);

    function defaultSystemPrompt() {
      return `你是一个工具调用助手。根据用户输入生成严格 JSON。
只输出 JSON，不要输出解释、前后缀或 Markdown。
如果用户请求匹配一个工具，输出 {"tool":"...","parameters":{...}}。
如果需要多个工具，输出数组 [{"tool":"...","parameters":{...}}]。
如果不匹配任何工具，输出 {"tool": null, "parameters": {}}。`;
    }

    function setInitialValues(cfg) {
      $("systemPrompt").value = cfg.system_prompt || defaultSystemPrompt();
      $("leftBaseUrl").value = cfg.left.base_url;
      $("leftModel").value = cfg.left.model;
      $("leftApiKey").value = cfg.left.api_key;
      $("rightBaseUrl").value = cfg.right.base_url;
      $("rightModel").value = cfg.right.model;
      $("rightApiKey").value = cfg.right.api_key;
      $("endpointHint").textContent = cfg.left.base_url ? cfg.left.base_url.replace(/\\/$/, "") + "/chat/completions" : "";
      $("leftTitle").textContent = cfg.left.name || "Model A";
      $("rightTitle").textContent = cfg.right.name || "Model B";
      renderChat();
    }

    function createMessageNode(role, text, analysis) {
      const wrap = document.createElement("div");
      wrap.className = `turn ${role}`;
      const roleNode = document.createElement("div");
      roleNode.className = "role";
      roleNode.textContent = role === "user" ? "user" : "assistant";
      const contentNode = document.createElement("div");
      contentNode.className = "content";
      contentNode.textContent = text;
      wrap.appendChild(roleNode);
      wrap.appendChild(contentNode);

      if (role === "assistant" && analysis) {
        const analysisNode = document.createElement("div");
        analysisNode.className = "analysis";

        const summary = document.createElement("div");
        summary.className = "summary-line";
        summary.innerHTML = `
          ${analysis.clean ? '<span class="badge ok">clean</span>' : '<span class="badge bad">dirty</span>'}
          ${analysis.json_valid ? '<span class="badge ok">json valid</span>' : '<span class="badge bad">json invalid</span>'}
          <span class="badge warn">issues: ${analysis.issue_count}</span>
        `;
        analysisNode.appendChild(summary);

        if (analysis.issues && analysis.issues.length) {
          const issues = document.createElement("div");
          issues.className = "issues";
          analysis.issues.forEach((issue) => {
            const pill = document.createElement("span");
            pill.className = "badge bad";
            pill.textContent = issue;
            issues.appendChild(pill);
          });
          analysisNode.appendChild(issues);
        }

        if (analysis.json_html) {
          const box = document.createElement("div");
          box.className = "json-box";
          box.innerHTML = analysis.json_html;
          analysisNode.appendChild(box);
        } else {
          const raw = document.createElement("div");
          raw.className = "json-box";
          raw.textContent = text;
          analysisNode.appendChild(raw);
        }
        wrap.appendChild(analysisNode);
      }

      return wrap;
    }

    function renderChat() {
      const leftChat = $("leftChat");
      const rightChat = $("rightChat");
      leftChat.innerHTML = "";
      rightChat.innerHTML = "";

      state.historyA.forEach((msg) => {
        leftChat.appendChild(createMessageNode(msg.role, msg.content, msg.analysis));
      });
      state.historyB.forEach((msg) => {
        rightChat.appendChild(createMessageNode(msg.role, msg.content, msg.analysis));
      });

      leftChat.scrollTop = leftChat.scrollHeight;
      rightChat.scrollTop = rightChat.scrollHeight;
    }

    function summarizeRun(left, right) {
      const bits = [];
      bits.push(`<span class="badge ${left.analysis.json_valid ? 'ok' : 'bad'}">${left.name}: ${left.analysis.json_valid ? 'json valid' : 'json invalid'}</span>`);
      bits.push(`<span class="badge ${right.analysis.json_valid ? 'ok' : 'bad'}">${right.name}: ${right.analysis.json_valid ? 'json valid' : 'json invalid'}</span>`);
      bits.push(`<span class="badge ${left.analysis.clean ? 'ok' : 'bad'}">${left.name}: ${left.analysis.clean ? 'clean' : 'dirty'}</span>`);
      bits.push(`<span class="badge ${right.analysis.clean ? 'ok' : 'bad'}">${right.name}: ${right.analysis.clean ? 'clean' : 'dirty'}</span>`);
      bits.push(`<span class="badge warn">left issues ${left.analysis.issue_count}</span>`);
      bits.push(`<span class="badge warn">right issues ${right.analysis.issue_count}</span>`);
      const leftTool = left.summary.tool === undefined ? 'n/a' : JSON.stringify(left.summary.tool);
      const rightTool = right.summary.tool === undefined ? 'n/a' : JSON.stringify(right.summary.tool);
      bits.push(`<span class="badge">tool ${leftTool}</span>`);
      bits.push(`<span class="badge">tool ${rightTool}</span>`);
      $("compareSummary").innerHTML = bits.join("");
      $("leftMeta").innerHTML = `
        <span class="badge ${left.analysis.clean ? 'ok' : 'bad'}">${left.analysis.clean ? 'clean' : 'dirty'}</span>
        <span class="badge ${left.analysis.json_valid ? 'ok' : 'bad'}">${left.analysis.json_valid ? 'json valid' : 'json invalid'}</span>
      `;
      $("rightMeta").innerHTML = `
        <span class="badge ${right.analysis.clean ? 'ok' : 'bad'}">${right.analysis.clean ? 'clean' : 'dirty'}</span>
        <span class="badge ${right.analysis.json_valid ? 'ok' : 'bad'}">${right.analysis.json_valid ? 'json valid' : 'json invalid'}</span>
      `;
    }

    async function fetchJSON(url, payload) {
      const resp = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      return data;
    }

    function sanitizeAnalysis(analysis) {
      const parsed = analysis.parsed;
      let jsonHtml = "";
      if (parsed !== null && parsed !== undefined) {
        jsonHtml = analysis.json_html || "";
      }
      return {
        ...analysis,
        json_html: jsonHtml,
      };
    }

    async function runCompare() {
      if (state.busy) return;
      const userPrompt = $("userPrompt").value.trim();
      if (!userPrompt) {
        $("globalStatus").innerHTML = '<span class="badge bad">user prompt empty</span>';
        return;
      }

      state.busy = true;
      $("sendBtn").textContent = "Running...";
      $("globalStatus").innerHTML = '<span class="badge warn">sending requests to both backends</span>';

      const payload = {
        system_prompt: $("systemPrompt").value,
        user_prompt: userPrompt,
        temperature: Number($("temperature").value || 0.2),
        max_tokens: Number($("maxTokens").value || 256),
        history_a: state.historyA.map((x) => ({role: x.role, content: x.content})),
        history_b: state.historyB.map((x) => ({role: x.role, content: x.content})),
        backend_a: {
          name: $("leftName").value || "Model A",
          base_url: $("leftBaseUrl").value,
          api_key: $("leftApiKey").value,
          model: $("leftModel").value,
        },
        backend_b: {
          name: $("rightName").value || "Model B",
          base_url: $("rightBaseUrl").value,
          api_key: $("rightApiKey").value,
          model: $("rightModel").value,
        },
      };

      try {
        const data = await fetchJSON("/api/compare", payload);
        const leftAnalysis = sanitizeAnalysis(data.left.analysis);
        const rightAnalysis = sanitizeAnalysis(data.right.analysis);
        if (leftAnalysis.parsed !== null && leftAnalysis.parsed !== undefined) {
          leftAnalysis.json_html = data.left.analysis.json_html;
        }
        if (rightAnalysis.parsed !== null && rightAnalysis.parsed !== undefined) {
          rightAnalysis.json_html = data.right.analysis.json_html;
        }

        state.historyA = [
          ...state.historyA,
          {role: "user", content: userPrompt},
          {role: "assistant", content: data.left.output, analysis: leftAnalysis},
        ];
        state.historyB = [
          ...state.historyB,
          {role: "user", content: userPrompt},
          {role: "assistant", content: data.right.output, analysis: rightAnalysis},
        ];

        summarizeRun(data.left, data.right);
        renderChat();
        $("globalStatus").innerHTML = '<span class="badge ok">done</span><span class="notice">both backends completed</span>';
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        $("globalStatus").innerHTML = `<span class="badge bad">error</span><span class="notice">${msg.replace(/[&<>]/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[s]))}</span>`;
      } finally {
        state.busy = false;
        $("sendBtn").textContent = "Compare";
      }
    }

    async function clearAll() {
      state.historyA = [];
      state.historyB = [];
      $("compareSummary").innerHTML = 'No run yet.';
      $("globalStatus").innerHTML = '';
      renderChat();
    }

    $("sendBtn").addEventListener("click", runCompare);
    $("clearBtn").addEventListener("click", clearAll);
    $("userPrompt").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        runCompare();
      }
    });

    fetch("/api/config")
      .then((resp) => resp.json())
      .then(setInitialValues)
      .catch((err) => {
        $("globalStatus").innerHTML = `<span class="badge bad">config error</span><span class="notice">${String(err)}</span>`;
        setInitialValues({
          system_prompt: defaultSystemPrompt(),
          left: {name: "Model A", base_url: "", api_key: "", model: ""},
          right: {name: "Model B", base_url: "", api_key: "", model: ""},
        });
      });
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "LLMComparator/1.0"

    def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw or "{}")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            encoded = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)
            return

        if self.path == "/api/config":
            self._send_json(
                {
                    "system_prompt": load_default_system_prompt(),
                    "left": {
                        "name": os.environ.get("LLMUI_LEFT_NAME", "Model A"),
                        "base_url": os.environ.get(
                            "LLMUI_LEFT_BASE_URL",
                            os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
                        ),
                        "api_key": os.environ.get(
                            "LLMUI_LEFT_API_KEY",
                            os.environ.get("OPENAI_API_KEY", "sk-local"),
                        ),
                        "model": os.environ.get(
                            "LLMUI_LEFT_MODEL",
                            os.environ.get("GENERATOR_MODEL", ""),
                        ),
                    },
                    "right": {
                        "name": os.environ.get("LLMUI_RIGHT_NAME", "Model B"),
                        "base_url": os.environ.get(
                            "LLMUI_RIGHT_BASE_URL",
                            os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
                        ),
                        "api_key": os.environ.get(
                            "LLMUI_RIGHT_API_KEY",
                            os.environ.get("OPENAI_API_KEY", "sk-local"),
                        ),
                        "model": os.environ.get(
                            "LLMUI_RIGHT_MODEL",
                            os.environ.get("GENERATOR_MODEL", ""),
                        ),
                    },
                }
            )
            return

        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/compare":
            self._send_json({"error": "not found"}, status=404)
            return

        try:
            payload = self._read_json()
            result = execute_comparison(payload)

            # Render JSON diffs into HTML on the server side.
            for side in ("left", "right"):
                analysis = result[side]["analysis"]
                parsed = analysis.get("parsed")
                diff_paths = set(analysis.get("diff_paths") or [])
                if parsed is not None:
                    analysis["json_html"] = json_to_html(parsed, diff_paths)
                else:
                    analysis["json_html"] = None
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def main() -> None:
    load_dotenv(ENV_PATH)
    port = int(os.environ.get("WEBUI_PORT", str(DEFAULT_PORT)))
    host = os.environ.get("WEBUI_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"WebUI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
