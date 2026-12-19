# 最小可用 Tool Calling Agent

这是一个从零实现的最小 Tool Calling Agent。它不依赖 Agent 框架，核心循环只有四步：

1. 把任务和工具定义交给模型。
2. 模型决定是否调用工具，以及调用哪个工具。
3. Agent 执行工具，把结构化结果放回对话。
4. 模型读取结果，决定继续调用工具还是给出最终答案。

项目内置一个安全的算术计算器。运行：

```powershell
python -m tool_agent "帮我计算 128 * 37"
```

如果环境里没有 `OPENAI_API_KEY`，命令会自动使用离线演示模型，输出类似：

```text
提示: 未使用真实 LLM，当前为离线演示模型。
[1] 调用工具 calculator {'expression': '128 * 37'}
[1] 工具结果 {'ok': True, 'tool': 'calculator', 'result': {'expression': '128 * 37', 'normalized_expression': '128 * 37', 'value': 4736}}

最终回答:
128 * 37 = 4736
```

离线演示模型是脚本化的，只用于在没有 API Key 时验证完整循环，不是真正的语言模型。

## 接入真实模型

### 使用本机 Ollama

项目使用 Ollama 原生 `/api/chat` 接口，支持 Ollama 的 tool calling。先确认 Ollama 正在运行，并已安装支持工具调用的模型：

```powershell
ollama serve
ollama list
ollama pull qwen3
```

然后运行：

```powershell
python -m tool_agent --provider ollama --model qwen3 "帮我计算 128 * 37"
```

也可以通过环境变量配置：

```powershell
$env:OLLAMA_MODEL = "qwen3"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
python -m tool_agent "帮我计算 128 * 37"
```

`OLLAMA_BASE_URL` 也可以使用 `OLLAMA_HOST`，例如 `127.0.0.1:11434`，程序会自动补全 `http://`。`--provider auto` 在检测到 `OLLAMA_MODEL`、`OLLAMA_BASE_URL` 或 `OLLAMA_HOST` 时会选择 Ollama。

建议使用支持工具调用的模型，例如 `qwen3`、`qwen2.5` 或 `llama3.1`。如果模型不支持 tools，Ollama 可能只返回普通文本，不会产生工具调用。

### 使用 OpenAI-compatible API

项目也支持 OpenAI-compatible Chat Completions 接口，只需要标准库，不需要安装 SDK：

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
python -m tool_agent "帮我计算 128 * 37"
```

也可以连接兼容 OpenAI 协议的服务：

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_BASE_URL = "https://your-endpoint.example/v1"
$env:OPENAI_MODEL = "your-model"
python -m tool_agent --provider openai "帮我计算 128 * 37"
```

常用参数：

```text
--provider auto|ollama|openai|demo
--model MODEL
--base-url URL
--max-steps N
```

## 代码结构

- `tool_agent/agent.py`: Agent 主循环、工具调度、错误回传、事件记录。
- `tool_agent/types.py`: 模型、工具、工具调用的数据协议。
- `tool_agent/calculator.py`: 基于 AST 白名单的安全计算器，不使用 `eval`。
- `tool_agent/ollama_model.py`: Ollama 原生 `/api/chat` 工具调用适配器。
- `tool_agent/openai_model.py`: OpenAI-compatible 模型适配器。
- `tool_agent/demo_model.py`: 无 API Key 时的脚本化演示模型。
- `tests/`: 计算器、Agent 循环和演示模型测试。

## 运行测试

```powershell
python -m pytest -q
```

## 设计边界

这是教学和原型用的最小实现，重点是把 Agent 循环跑通。生产环境通常还需要补充：

- 多轮会话持久化、流式输出和取消机制。
- 工具权限控制、超时、沙箱和审计日志。
- 并行工具调用、重试、限流和成本统计。
- 更严格的 JSON Schema 校验与参数修复。
- 真实模型下的提示词评测和回归测试。

