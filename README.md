# OmniResearch：最小 Tool Calling Agent

这个项目的目标不是做一个“大而全”的 Agent 框架，而是用尽可能少的代码把一个 Agent 的核心闭环讲清楚：

```text
理解任务 -> 选择工具 -> 校验参数 -> 执行工具 -> 读取结果 -> 决定下一步
```

它适合用来学习 Agent Loop、做本地原型、验证工具调用协议，或者作为一个可读的起点继续扩展。它不是生产级 Agent 平台，当前边界在文末集中列出。

## 1. 为什么这样设计

### 1.1 用显式循环，而不是隐藏编排

Agent 的主循环直接写在 `agent/loop.py` 里：

```python
for step in range(1, max_steps + 1):
    turn = model.complete(messages, registry.specs())
    messages.append(assistant_message(turn))

    if not turn.tool_calls:
        return final_answer

    for call in turn.tool_calls:
        result = registry.execute(call.name, call.arguments)
        messages.append(tool_result_message(call, result))
```

这样做的好处是：

- 每一步都能打断点、打日志、写测试，不需要理解框架内部状态机。
- “模型决策”和“工具执行”边界清晰，出问题时容易判断是模型选错工具，还是工具本身失败。
- 后续要加审批、权限、重试、流式输出时，有明确的插入点。

代价是编排逻辑要自己维护。项目目前没有计划器、子 Agent、记忆、RAG、工作流 DSL，也没有复杂的状态持久化。

### 1.2 模型只负责决策，运行时负责执行

模型输出 `tool_calls`，但真正查找工具、校验参数、执行工具的是本地运行时。这样设计是因为：

- 模型不应该直接获得文件、网络或系统命令的执行权。
- 同一个工具无论被哪个模型调用，都应该走同一套参数校验和错误处理。
- 工具执行结果必须能被记录、测试和替换，而不是藏在模型内部。

代价是模型能力仍然决定上限。小模型可能选错工具、参数格式错误，或者根本不返回 `tool_calls`。运行时只能拒绝错误调用并把错误交还给模型，不能保证模型一定改对。

### 1.3 工具契约、注册和执行分离

项目把工具相关职责拆成三层：

- `models/base.py` 定义 `ToolSpec`、`ToolCall` 等协议。
- `tools/registry.py` 负责注册、查找、去重和统一执行。
- `tools/validation.py` 负责参数校验。

这样做的原因是：Agent Loop 不需要知道每个工具的 schema 细节，也不需要知道工具是计算器还是搜索。它只面对注册表。未来要加权限检查、调用审计、超时控制，可以集中在 `ToolRegistry.execute()` 这一处做。

代价是当前注册表仍然是进程内的简单对象，没有持久化、租户隔离、动态插件加载或工具版本管理。

### 1.4 工具失败不直接终止 Agent

工具返回的错误会被包装成结构化结果，例如：

```json
{
  "ok": false,
  "tool": "calculator",
  "error": "CalculatorError: division by zero"
}
```

这个结果会作为 `role=tool` 消息写回对话，让模型有机会修正参数或换一种做法。这样设计是因为 Agent 的价值之一就是根据反馈调整行动；如果第一次工具失败就抛异常退出，很多可恢复场景会被直接中断。

代价是错误恢复仍然依赖模型判断。工具层的重试和备用链只覆盖“同一工具瞬时失败”这类情况；如果模型反复选择同一个必然失败的工具，循环仍只能靠 `max_steps` 终止。

### 1.5 用标准库实现模型适配器

`models/ollama.py` 和 `models/openai.py` 都使用 Python 标准库 `urllib`，没有引入 SDK。原因是：

- 这个项目的重点是把协议和循环讲清楚，而不是封装厂商 SDK。
- 依赖越少，越容易在不同环境里运行和阅读。
- Ollama 原生 `/api/chat` 和 OpenAI-compatible Chat Completions 的消息格式可以直接对照代码理解。

代价是很多生产能力要自己补：流式响应、重试与退避、连接池、代理、取消、限流、成本统计、结构化日志等。当前实现只覆盖非流式请求和基本 HTTP 错误处理。

### 1.6 用 `src` 布局

代码放在 `src/omniresearch/`，而不是仓库根目录。这样可以避免“当前目录恰好能 import”的假象，让包边界更清楚，也更接近正常 Python 项目的安装方式。

代价是直接运行时需要设置 `PYTHONPATH=src`，或者先把项目安装为可编辑包。当前 README 的命令都显式设置了 `PYTHONPATH`。

## 2. Agent Loop 工作原理

以“帮我计算 128 * 37”为例：

```text
step 1
  user:      帮我计算 128 * 37
  model:     返回 tool_call: calculator({"expression": "128 * 37"})
  agent:     在 Tool Registry 中查找 calculator
  validator: 检查 expression 是否存在、是否为字符串
  tool:      返回 {"value": 4736}
  agent:     把工具结果作为 role=tool 消息写回对话

step 2
  model:     读取 {"value": 4736}
  model:     不再返回 tool_calls，输出最终答案
  agent:     tool_calls 为空，结束循环并返回 answer
```

### 2.1 结束条件

当前有三个结束路径：

- 模型返回普通文本且没有 `tool_calls`：正常结束。
- 达到 `max_steps`：抛出 `AgentError`，防止无限循环。
- 模型既没有文本也没有工具调用：抛出 `AgentError`，避免静默失败。

`max_steps` 默认是 8，按“模型轮次”计数，不是按工具调用次数计数。同一轮模型返回多个 `tool_calls` 时，这些工具会按列表顺序依次执行。

### 2.2 连续调用工具

连续调用不是特殊逻辑，而是循环的自然结果：

1. 第一轮模型调用工具 A。
2. Agent 执行 A，把结果写回消息。
3. 第二轮模型看到 A 的结果，决定调用工具 B。
4. Agent 执行 B，把结果写回消息。
5. 第三轮模型给出最终答案。

### 2.3 同一轮多个工具调用

如果模型在一条 assistant 消息里返回多个 `tool_calls`，Agent 会逐个执行，并逐个写回 `role=tool` 消息。当前是串行执行，不是并行执行。

这样做的原因是：

- 串行行为更容易推理和测试。
- 某些工具可能有顺序依赖，并行执行会引入额外的一致性问题。
- 最小实现不需要引入并发控制。

代价是多个独立工具调用不能利用并发，延迟会叠加。

## 3. Tool Registry

`ToolRegistry` 负责：

- 注册工具。
- 拒绝重名工具。
- 按名称查找工具。
- 导出工具 schema 给模型。
- 统一执行工具并包装错误。

为什么不让 Agent 直接持有工具字典？因为注册表是更合适的“收口点”：

- 参数校验必须在执行前发生。
- 未知工具、参数错误、工具异常需要统一返回格式。
- 权限、审计、超时、限流等横切能力也可以集中在这里，而不是散落到 Agent Loop。

### 3.1 执行治理层

每个工具可以绑定一个 `ToolPolicy`，把执行策略从 Agent Loop 和工具实现中抽出来：

| 能力 | 配置项 | 行为 |
| --- | --- | --- |
| 最大重试次数 | `max_retries` / `RetryPolicy` | `max_retries=2` 表示最多 3 次尝试 |
| 异常处理 | `retry_on` | 只重试指定异常类型，其余异常立即失败 |
| 指数退避 | `base_delay`、`backoff_factor`、`max_delay` | 第 n 次重试等待 `base_delay * factor^(n-1)`，受 `max_delay` 截断 |
| 结果格式验证 | `result_schema` | 用同一套 JSON Schema 子集校验工具返回值 |
| 语义正确性验证 | `semantic_validator` | 自定义函数 `(arguments, result) -> bool / str / None`，字符串表示失败原因 |
| 备用工具链 | `fallbacks` | 主工具失败后按顺序尝试备用工具，备用工具可以继续配置备用 |
| 熔断器 | `circuit_breaker` | 连续失败达到阈值后打开，`reset_timeout` 后进入半开状态试探 |

单个工具的执行顺序是：参数校验 → 熔断检查 → 执行（含重试/退避）→ 结果校验 → 备用链。备用工具会重新做参数校验，因此它的 schema 必须能接受同一份参数。

重试和备用链共用一个 `trail`，最终返回结构里会带上 `attempts`、`chain_errors`、`fallback_from`，方便模型和日志判断到底发生了什么，而不是只看到一个笼统的失败。

当前限制：

- 注册表是进程内对象，不支持跨进程共享或持久化。
- 只检查工具名非空和是否重名，没有在注册时完整校验 `ToolSpec` 本身。
- 没有工具版本、权限标签、所有者或调用配额。
- `execute()` 会捕获所有工具异常并转成错误结果（重试耗尽后也一样）。这能保证循环继续，但也可能把真正的程序缺陷隐藏成普通工具错误。
- 熔断器状态保存在进程内存中，重启即丢失，多进程/多实例之间不共享；失败按“调用”计数，而不是按单次尝试计数。
- 备用链是深度优先、顺序尝试，没有并行 hedging；`visited` 去重会把菱形依赖当作环直接跳过。
- 重试没有抖动（jitter），高并发下多个调用可能同步重试。
- 语义验证器是普通 Python 函数，没有沙箱；不要在其中执行不可信代码。

## 4. 参数校验与调用

校验发生在 `ToolRegistry.execute()`，顺序是：

```text
查找工具 -> 校验 JSON 参数 -> 调用 tool.execute() -> 包装结果
```

当前支持 JSON Schema 的一个常用子集：

- `type`
- `properties`
- `required`
- `additionalProperties`
- `items`
- `enum`
- `minimum` / `maximum`
- `minLength` / `maxLength`

它不是完整 JSON Schema 实现，故意保持小而可读。当前不支持：

- `oneOf` / `anyOf` / `allOf`
- `$ref`
- `pattern`
- `format`
- 复杂条件校验
- 自动填充 `default`
- 类型强制转换
- 自动修复模型生成的错误 JSON

因此工具自身仍然需要做领域校验。例如计算器除了 schema 校验，还会检查表达式长度、AST 节点数、指数大小、结果位数和除零。

参数错误不会让进程崩溃，而是返回：

```json
{
  "ok": false,
  "tool": "calculator",
  "error": "invalid tool arguments: $.expression: is required"
}
```

未知工具、JSON 解析失败、缺少必填参数、多余字段、类型错误都会走这条路径。模型需要根据错误信息自行修正；运行时不会替模型“猜”参数。

### 4.1 结果格式验证与语义校验

参数校验只保证“输入像样”，不能保证“输出可信”，所以工具策略还支持两层结果校验：

```python
from omniresearch import CalculatorTool, ToolPolicy, ToolRegistry

def positive_result(arguments, result):
    if result["value"] <= 0:
        return "value must be positive"
    return True

registry = ToolRegistry([CalculatorTool()], policies={
    "calculator": ToolPolicy(
        max_retries=1,
        result_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
        },
        semantic_validator=positive_result,
    ),
})
```

- 格式验证回答“结构对不对”：字段是否存在、类型是否正确、数值是否越界。
- 语义验证回答“业务上合不合理”：例如结果必须为正、列表不能为空、计数必须等于输入条数。
- 校验失败默认参与重试，可通过 `retry_on_invalid_result`、`retry_on_semantic_error` 关闭。

限制是语义规则必须手写，运行时无法自动理解业务含义；校验器抛异常时会被包装成 `semantic validator raised ...`，不会让进程崩溃。

## 5. 模型适配

### 5.1 Ollama

`OllamaModel` 使用 Ollama 原生 `/api/chat` 接口，而不是 OpenAI-compatible 层。原因是原生接口直接暴露 Ollama 的 `tool_calls` 和 `tool` 消息格式，少一层协议转换。

使用前需要：

```powershell
ollama serve
ollama pull qwen3
```

然后：

```powershell
$env:PYTHONPATH = "src"
python -m omniresearch --provider ollama --model qwen3 "帮我计算 128 * 37"
```

限制：

- 模型必须支持 tool calling；不支持时可能只返回普通文本。
- 当前是非流式请求。
- 模型请求本身没有自动重试和退避；工具层重试不会覆盖模型调用失败。
- 默认超时 120 秒，但没有任务级取消。
- 不同模型的 tool call 质量差异很大，参数错误需要模型自己恢复。

### 5.2 OpenAI-compatible API

`OpenAICompatibleModel` 面向兼容 Chat Completions 的服务：

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
$env:PYTHONPATH = "src"
python -m omniresearch "帮我计算 128 * 37"
```

也可以指定自定义地址：

```powershell
$env:OPENAI_BASE_URL = "https://your-endpoint.example/v1"
python -m omniresearch --provider openai --model your-model "帮我计算 128 * 37"
```

限制：

- 只实现非流式 Chat Completions。
- 依赖服务正确支持 `tools` 和 `tool_calls`。
- 没有重试、限流、代理、成本统计和 token 统计。

### 5.3 Demo Model

`DemoModel` 是脚本化模型，只用于没有 API Key 时验证完整闭环。它会从任务中提取算术表达式，然后发起一次 `calculator` 调用。

它不是真正的语言模型，不能做通用推理、搜索规划或多步任务分解。它的价值是让测试和演示不依赖网络和 API Key。

### 5.4 provider 选择顺序

`--provider auto` 的优先级是：

1. 设置了 `OPENAI_API_KEY`：选择 OpenAI-compatible。
2. 设置了 `OLLAMA_MODEL`、`OLLAMA_BASE_URL` 或 `OLLAMA_HOST`：选择 Ollama。
3. 否则：选择 Demo Model。

如果同时配置了 OpenAI 和 Ollama，auto 会优先选 OpenAI。需要明确使用本地模型时，建议显式传 `--provider ollama`。

## 6. 工具实现

### 6.1 Calculator

计算器使用 Python `ast` 白名单求值，不使用 `eval`。原因是 `eval` 会直接执行任意 Python 表达式，无法安全地暴露给模型。

当前只允许：

- 数字常量
- 一元正负号
- `+`、`-`、`*`、`/`、`//`、`%`、`**`
- 括号

并限制：

- 表达式长度 500
- AST 节点数 200
- 指数绝对值 1000
- 整数结果位数 8192
- 结果必须是有限数值

限制：

- 只支持算术，不支持变量、函数、单位、符号计算或高精度小数。
- 不是完整的数学表达式语言。
- 复杂表达式虽然被节点数限制，但仍可能消耗可观 CPU。

### 6.2 Search

`SearchTool` 是一个“可配置 JSON 搜索端点”的适配器，不内置搜索引擎，也不内置爬虫。原因是：

- 不同环境的搜索服务、鉴权方式和返回格式差异很大。
- 项目不应该强制绑定某个厂商 API。
- 把网络访问集中到一个可替换的工具里，更容易测试和审计。

启用方式：

```powershell
$env:SEARCH_URL = "https://your-search-endpoint.example/search"
$env:PYTHONPATH = "src"
python -m omniresearch --provider ollama --model qwen3 "搜索 OmniResearch 的最新进展"
```

端点约定：

```text
GET {SEARCH_URL}?q={query}&limit={limit}
Authorization: Bearer {SEARCH_API_KEY}   # 可选
```

返回 JSON：

```json
{
  "results": [
    {
      "title": "Result title",
      "url": "https://example.com",
      "snippet": "Short summary"
    }
  ]
}
```

限制：

- 只读取搜索端点返回的 `title`、`url`、`snippet`，不会抓取网页正文。
- 不做结果排序、去重、可信度评估或引用生成。
- 不保证模型在最终答案里引用来源。
- 搜索结果属于不可信外部内容，存在提示词注入风险；当前没有内容清洗或隔离。
- 搜索端点是操作者配置的；如果允许终端用户任意指定 URL，会引入 SSRF 风险。
- 搜索工具自身不重试、不缓存、不限流；可以在注册表上通过 `ToolPolicy` 统一加重试与结果校验。

## 7. 测试策略

当前测试套件覆盖 77 个用例，重点是确定性验证：

- `test_agent.py`：正常调用、连续调用、同一轮多调用、工具失败后恢复、参数错误、未知工具、死循环保护、直接回答。
- `test_registry.py`：注册、重名拒绝、查找、参数校验、未知工具、原始 JSON 参数解析。
- `test_tool_policy.py`：重试与指数退避、重试耗尽、不可重试异常、结果格式校验、语义校验、单级/多级备用链、备用环检测、熔断器打开与半开恢复、策略参数校验、Agent 读取重试元数据。
- `test_tool_result.py`：`ToolResult` 的成功/失败字段、错误阶段、可重试标记、备用工具标记、返回给模型的载荷，以及 Agent 把 `ToolResult` 写入 `role=tool` 消息和事件。
- `test_calculator.py`：正常运算、符号归一化、非法表达式、除零、超大指数。
- `test_search.py`：搜索端点调用、结果归一化、Registry 参数校验、非法响应。
- `test_ollama_model.py`：请求格式、工具调用解析、字符串参数、API 错误、纯文本响应。
- `test_ollama_integration.py`：本地假 Ollama 服务的完整两轮工具调用闭环。

为什么用脚本化模型和假 HTTP 服务，而不是在测试里调用真实 LLM：

- 真实模型输出不确定，断言会不稳定。
- 测试不应依赖 API Key、网络和模型下载。
- 协议解析和循环逻辑可以用固定输入精确验证。

当前没有覆盖：

- 真实模型下的工具选择准确率。
- 真实搜索服务的质量和延迟。
- 并发、压力、长时间运行和资源泄漏。
- 恶意搜索内容导致的提示词注入。
- 多用户隔离、权限和审计。
- 多进程/多实例共享的熔断状态和全局重试预算。
- 真实网络抖动下退避抖动（jitter）的实际效果。
- Windows/Linux 多平台 CI。

## 8. 当前限制

| 方面         | 当前实现                   | 影响                                          |
| ------------ | -------------------------- | --------------------------------------------- |
| 任务范围     | 单次任务、单轮会话         | 不支持多轮对话、记忆、用户偏好和长期状态      |
| 持久化       | 无                         | 进程退出后消息、事件和工具结果全部丢失        |
| 流式输出     | 不支持                     | 用户必须等待完整响应                          |
| 取消         | 无任务级取消               | 长请求只能等待超时或终止进程                  |
| 工具并发     | 串行执行                   | 多个独立工具调用会增加总延迟                  |
| 重试         | 按工具可配重试 + 指数退避  | 无抖动、无全局重试预算；默认不重试            |
| 备用工具     | 按工具配置多级备用链       | 备用工具必须接受同一份参数 schema             |
| 熔断         | 进程内 closed/open/half-open | 单机内存状态，不跨进程或多实例共享          |
| 结果校验     | JSON Schema 子集 + 自定义语义函数 | 语义规则需手写，无法自动理解业务含义    |
| 权限         | 无审批、无沙箱             | 注册的工具会被立即执行，危险工具不应直接接入  |
| 工具超时     | 仅部分网络工具有 HTTP 超时 | 自定义工具可能无限阻塞                        |
| 参数校验     | JSON Schema 子集           | 不支持复杂 schema、默认值、类型转换和自动修复 |
| 错误模型     | 字符串错误                 | 没有错误码、分类和结构化重试策略              |
| 可观测性     | 内存事件 + CLI 打印        | 没有持久化日志、追踪、指标和成本统计          |
| 搜索可信度   | 依赖外部端点               | 没有来源评估、引用强制和内容清洗              |
| 提示词注入   | 无专门防护                 | 搜索内容可能诱导模型执行非预期动作            |
| 模型兼容性   | Ollama / OpenAI-compatible | 其他协议需要新增适配器                        |
| 真实模型测试 | 无                         | 测试通过不代表真实模型一定正确调用工具        |
| 打包发布     | 仅本地 `src` 布局        | 没有发布流程和版本兼容承诺                    |

## 9. 适用与不适用

适合：

- 学习 Agent Loop 和 tool calling 协议。
- 本地验证 Ollama 模型的工具调用能力。
- 做一个小型、可读、可测试的原型。
- 作为后续加权限、搜索、RAG 或工作流的起点。

不适合：

- 直接暴露给公网多用户使用。
- 执行高风险工具，例如文件删除、Shell、数据库写入。
- 需要严格 SLA、审计、成本控制或高并发的生产场景。
- 需要复杂规划、多 Agent 协作或长期记忆的任务。

## 10. 运行

### 10.1 离线演示

不需要 API Key，使用脚本化 Demo Model：

```powershell
$env:PYTHONPATH = "src"
python -m omniresearch "帮我计算 128 * 37"
```

输出：

```text
提示: 未使用真实 LLM，当前为离线演示模型。
[1] 调用工具 calculator {'expression': '128 * 37'}
[1] 工具结果 {'ok': True, 'tool': 'calculator', 'result': {'expression': '128 * 37', 'normalized_expression': '128 * 37', 'value': 4736}}

最终回答:
128 * 37 = 4736
```

### 10.2 本机 Ollama

```powershell
ollama serve
ollama pull qwen3

$env:PYTHONPATH = "src"
python -m omniresearch --provider ollama --model qwen3 "帮我计算 128 * 37"
```

也可以使用环境变量：

```powershell
$env:OLLAMA_MODEL = "qwen3"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:PYTHONPATH = "src"
python -m omniresearch "帮我计算 128 * 37"
```

### 10.3 OpenAI-compatible

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
$env:PYTHONPATH = "src"
python -m omniresearch "帮我计算 128 * 37"
```

### 10.4 常用参数

```text
--provider auto|ollama|openai|demo
--model MODEL
--base-url URL
--max-steps N
--search-url URL
--tool-retries N
```

### 10.5 运行测试

```powershell
python -m pytest -q
```

## 11. 作为库使用

```python
from omniresearch import CalculatorTool, OllamaModel, ToolCallingAgent

agent = ToolCallingAgent(
    model=OllamaModel("qwen3"),
    tools=[CalculatorTool()],
)

result = agent.run("帮我计算 128 * 37")
print(result.answer)
```

注册搜索工具：

```python
from omniresearch import CalculatorTool, SearchTool, ToolCallingAgent

agent = ToolCallingAgent(
    model=model,
    tools=[
        CalculatorTool(),
        SearchTool("https://your-search-endpoint.example/search"),
    ],
)
```

给工具配置重试、备用和结果校验：

```python
from omniresearch import CalculatorTool, RetryPolicy, ToolPolicy, ToolRegistry

registry = ToolRegistry([CalculatorTool()])
registry.set_policy(
    "calculator",
    ToolPolicy(
        retry=RetryPolicy(max_retries=2, base_delay=0.5, max_delay=4.0),
        result_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
        },
    ),
)

agent = ToolCallingAgent(model=model, tools=registry)
```

## 12. 代码结构

```text
OmniResearch/
├── src/
│   └── omniresearch/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── agent/
│       │   ├── __init__.py
│       │   └── loop.py
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── registry.py
│       │   ├── result.py
│       │   ├── policy.py
│       │   ├── validation.py
│       │   ├── calculator.py
│       │   └── search.py
│       └── models/
│           ├── __init__.py
│           ├── base.py
│           ├── demo.py
│           ├── ollama.py
│           └── openai.py
├── tests/
├── README.md
├── pyproject.toml
└── .gitignore
```

| 路径                    | 职责                       | 为什么放在这里                    |
| ----------------------- | -------------------------- | --------------------------------- |
| `agent/loop.py`       | 主循环、结束条件、事件记录 | 编排逻辑集中，便于调试和测试      |
| `tools/registry.py`   | 注册、查找、去重、统一执行 | 工具调用的唯一收口点              |
| `tools/result.py`     | `ToolResult` 统一结果对象 | 让调用方不依赖临时字典结构        |
| `tools/policy.py`     | 重试、退避、熔断、备用链、结果校验的策略定义 | 与执行流程解耦，便于单测和按工具覆盖 |
| `tools/validation.py` | JSON Schema 子集校验       | 与工具契约绑定，不污染 Agent Loop |
| `tools/calculator.py` | 安全算术工具               | 确定性强，适合作为示例工具        |
| `tools/search.py`     | 外部搜索适配器             | 网络访问与核心循环解耦            |
| `models/base.py`      | 模型和工具协议             | 避免 provider 之间互相依赖        |
| `models/ollama.py`    | Ollama 原生协议            | 直接支持本地 tool calling         |
| `models/openai.py`    | OpenAI-compatible 协议     | 兼容常见云端和自建服务            |
| `models/demo.py`      | 脚本化演示模型             | 无网络、无 Key 时验证闭环         |
| `cli.py`              | 命令行入口和 provider 选择 | 把环境变量和参数解析隔离在入口层  |

## 13. 扩展新工具

建议按以下顺序扩展：

1. 定义 `ToolSpec`，写清楚参数 schema 和工具用途。
2. 实现 `execute(arguments)`，只做领域逻辑，不自己处理模型协议。
3. 在 CLI 或库调用中注册工具。
4. 为正常参数、缺失参数、类型错误和工具异常补测试。
5. 如果工具涉及网络、文件或系统操作，先补权限、超时和审计，再接入 Agent。

## 14. 五项要求对照

| 要求                   | 实现                                                                | 设计理由 / 边界                                       |
| ---------------------- | ------------------------------------------------------------------- | ----------------------------------------------------- |
| Agent Loop 工作原理    | `src/omniresearch/agent/loop.py`                                  | 显式循环，便于调试；不做复杂规划                      |
| Tool Registry          | `src/omniresearch/tools/registry.py`                              | 统一注册和执行；目前是进程内注册表                    |
| 工具参数校验和调用     | `src/omniresearch/tools/validation.py` + `ToolRegistry.execute` | 执行前校验；只支持 JSON Schema 子集                   |
| 连续调用工具和结束条件 | `agent/loop.py` 的 `for step in range(...)`                     | 支持多轮和同轮多调用；串行执行，靠 `max_steps` 兜底 |
| 正常流程和异常流程测试 | `tests/test_agent.py`、`tests/test_registry.py` 等              | 使用确定性假模型和假 HTTP；不覆盖真实模型质量         |

## 15. 工具执行治理对照

| 能力 | 实现位置 | 设计理由 / 边界 |
| --- | --- | --- |
| 工具最大重试次数 | `RetryPolicy.max_retries` / `ToolPolicy.max_retries` | `max_retries` 表示额外重试次数，总尝试次数为 `max_retries + 1`；默认 0，避免把非幂等工具重复执行 |
| 工具执行异常处理 | `ToolRegistry._run_with_retries` | 只捕获 `Exception` 并转成结构化错误；`retry_on` 控制哪些异常可重试，其余立即失败 |
| 工具备用关系配置 | `ToolPolicy.fallbacks` | 按名称声明备用工具，顺序尝试；备用工具重新做参数校验 |
| 结果格式验证 | `ToolPolicy.result_schema` + `validate_value` | 复用参数校验的 JSON Schema 子集；只支持结构级约束 |
| 语义正确性验证 | `ToolPolicy.semantic_validator` | 业务规则必须手写；返回字符串作为失败原因回传模型 |
| 多级备用工具链 | `ToolRegistry._try_chain` | 深度优先、带深度上限和环检测；菱形依赖会被当作环跳过 |
| 指数退避、熔断器 | `RetryPolicy.delay_for` + `CircuitBreaker` | 退避受 `max_delay` 截断，无 jitter；熔断状态仅进程内，不支持多实例共享 |

## 16. ToolResult 设计

`ToolResult` 是工具执行的唯一结果对象，定义在 `src/omniresearch/tools/result.py`。它不是“又一个返回字典”，而是把“执行事实”和“给模型看的内容”分开：

```python
@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    tool_call_id: str | None = None
    result: Any = None
    error: str | None = None
    error_stage: str | None = None
    retryable: bool = False
    attempts: int = 0
    executed_tool: str | None = None
    fallback_from: str | None = None
    errors: tuple[dict[str, Any], ...] = ()
    available_tools: tuple[str, ...] = ()
```

字段与问题的对应关系：

| 问题 | 字段 | 说明 |
| --- | --- | --- |
| 哪个工具调用产生的 | `tool`、`tool_call_id` | `tool` 是模型请求的工具名；`tool_call_id` 对应 assistant 消息里的调用 id |
| 是否成功 | `ok` | 唯一的成功判据，不靠 `error is None` 推断 |
| 失败原因 | `error`、`error_stage`、`errors` | `error` 是给模型看的摘要；`error_stage` 区分 `lookup`、`arguments`、`execute`、`format`、`semantic`、`circuit_breaker`、`fallback`；`errors` 保留每次尝试的明细 |
| 是否可重试 | `retryable` | 由 `retry_on`、`retry_on_invalid_result`、`retry_on_semantic_error` 决定；参数错误和熔断打开默认不可重试 |
| 是否用了备用工具 | `fallback_from`、`executed_tool` | `effective_tool` 返回实际执行的工具；`used_fallback` 是便捷属性 |
| 返回给模型的内容 | `to_model_content()` | 成功时保持紧凑；失败时带 `error_stage`、`retryable` 和 `errors`，让模型能自行修正 |

设计取舍：

- `ToolResult` 只描述事实，不负责重试决策。重试发生在 Registry，`retryable` 只是把“这次失败的类型是否值得再试”告诉上层。
- `to_model_content()` 是唯一的协议边界。Agent Loop 只通过它生成 `role=tool` 消息，避免内部字段（如 `available_tools`）无条件暴露给模型。
- `execute()` 保留字典返回值，内部委托 `execute_result()`，所以已有调用方不需要迁移；新代码可以按需使用强类型对象。
- `errors` 使用元组，保证结果对象不可变，也避免调用方意外修改历史尝试记录。

当前限制：

- `ToolResult` 不包含耗时、token、成本等观测字段；这些应由外部 tracing 补充。
- 错误仍是字符串摘要，没有稳定错误码；跨语言或跨服务消费时需要额外映射。
- `retryable` 只表达“按当前策略是否可重试”，不代表一次新的调用一定会成功。
