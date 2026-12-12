中文 | [English](https://github.com/Haozhe-py/deepclaw/blob/main/README.md)

# 🦞 DeepClaw

**无限上下文，从一个分支开始。**

DeepClaw 是一个以**树状上下文管理器**为核心的长上下文智能体框架。它不再把越来
越长的对话记录反复塞进提示词，而是把信息按主题存成节点，每轮只取当前真正需要
的分支；需要更多细节时，模型还可以主动调用检索工具。

![与 DeepSeek Harness 共创](https://img.shields.io/badge/%E4%B8%8E%20DeepSeek%20Harness-%E5%85%B1%E5%88%9B-5B4BFF?style=for-the-badge)

> ### 🌱 与 DeepSeek Harness 共创
>
> DeepClaw 由 **DeepSeek Harness** 协作设计、实现并撰写文档。DeepSeek Harness
> 是一个面向长时间软件任务的智能体运行时。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-alpha-orange.svg)](#项目状态)

---

## 目录

- [为什么需要 DeepClaw](#为什么需要-deepclaw)
- [设计原则](#设计原则)
- [整体架构](#整体架构)
- [安装](#安装)
- [快速开始](#快速开始)
- [记忆如何组织](#记忆如何组织)
- [上下文管理器用法](#上下文管理器用法)
- [Agent 如何管理上下文](#agent-如何管理上下文)
- [配置](#配置)
- [扩展 DeepClaw](#扩展-deepclaw)
- [API 速查](#api-速查)
- [项目结构](#项目结构)
- [项目状态](#项目状态)
- [许可证](#许可证)

---

## 为什么需要 DeepClaw

模型回答当前问题时，通常并不需要之前出现过的每一个 token。但多数对话系统仍会
在每一轮重发完整历史：提示词随对话变长，成本随提示词增长，而其中大部分文本与
当前这一步无关。

传统的 RAG 能缩减提示词，却会丢失信息之间的结构。一个定义、一段证明、一个应用
例子被切成互不相干的片段，除非有东西保留它们的层级关系，否则看起来同样遥远。

DeepClaw 保留这种结构：

| 层次 | 存什么 | 用途 |
| --- | --- | --- |
| **标题** | 简短、可检索的主题名 | 找到正确的分支 |
| **摘要** | 一两句话 | 为次要匹配提供低成本的背景 |
| **全文** | 仅属于该节点的完整文本 | 按需加载，用于精确回答 |
| **子节点** | 子主题目录 | 不加载全部内容也能继续深入 |

上下文管理器刻意不依赖模型：它只负责存取。加载什么由 Agent 决定，真正的模型
调用由模型层完成。

## 设计原则

1. **上下文是树，不是流水账。** 一段对话会沉淀为主题层级，而不是扁平的
   消息列表。
2. **按主题检索，而不是按向量检索。** 标题经过确定性的归一化与排序后匹配。
   没有向量数据库、没有嵌入服务、没有隐式的相似度模型，检索结果可预测、
   可调试。
3. **按需加载，但不操之过急。** 记忆很短时，完整加载比先规划再检索更便宜。
   只有存储上下文超过字符阈值后，DeepClaw 才切换到按需加载。
4. **最佳分支读全文，其余分支读摘要。** 每个检索词只有最匹配的节点会加载
   有限长度的正文；其余匹配只提供摘要和子节点目录。
5. **模型提供方可替换。** `Model` 是极小的抽象；`OpenAIModel` 支持任何
   Chat Completions 兼容端点，`DeepSeekModel` 固定 DeepSeek 端点并处理思考
   模式参数。
6. **记忆由模型归档，管理器不会凭空生成。** 摘要、主题路径和回答都由模型
   写出，管理器只负责保存。

## 整体架构

```text
                          用户消息
                             │
                             ▼
               ┌───────────────────────────┐
               │           Agent           │
               │                           │
               │  ┌─────────────────────┐  │
               │  │  Model              │  │
               │  │  DeepSeek / OpenAI  │  │
               │  └─────────────────────┘  │
               │                           │
               │  ┌─────────────────────┐  │
               │  │  ContextManager     │  │
               │  │                     │  │
               │  │  root               │  │
               │  │  ├── 分类           │  │
               │  │  │   ├── 主题      │  │
               │  │  │   │   ├── 小节  │  │
               │  │  │   │   └── ...   │  │
               │  │  │   └── ...       │  │
               │  │  └── ...           │  │
               │  └─────────────────────┘  │
               └───────────────────────────┘
                             │
                             ▼
                    回答 + 新的记忆节点
```

一轮对话的流程：

```text
用户问题
   │
   ├─ 记忆 ≤ 阈值 ──► 完整加载所有节点 ────────────────────────┐
   │                                                           │
   └─ 记忆 > 阈值 ──► 规划 1–5 个检索词 ──► 每个词最多 3 个节点 │
                           （最佳匹配读正文，                   │
                             其余只读摘要）                     │
                                                               ▼
                                                    模型 + 记忆 + 工具
                                                               │
                                                            最终回答
                                                               │
                                              Markdown → 小节 → 主题路径
                                                               │
                                                        更新上下文树
```

## 安装

DeepClaw 需要 **Python 3.10 或更高版本**。唯一的运行时依赖是官方 `openai`
SDK（`openai>=3.66.0`），DeepSeek 也通过其 OpenAI 兼容接口调用。

```bash
pip install deepclaw-agent
```

导入名仍然是 `deepclaw`：

```python
import deepclaw
```

> **关于发行包名称。** PyPI 上的 `deepclaw` 已被一个无关的机器人基准项目占用，
> 因此本项目的发行名为 `deepclaw-agent`，导入名保持 `deepclaw`。两个发行包
> 暴露同一个顶层包名，请勿在同一环境中同时安装。

从源码目录安装：

```bash
pip install -e .
```

连同开发工具一起安装：

```bash
pip install -e ".[dev]"
```

## 快速开始

先设置 DeepSeek API Key。`DeepSeekModel` 会自动读取 `DEEPSEEK_API_KEY`：

```bash
export DEEPSEEK_API_KEY="sk-..."
```

```python
from deepclaw import Agent, DeepSeekModel

model = DeepSeekModel(
    "你是一位严谨的技术助手。",
    thinking=False,  # 不需要思考链时关闭，响应更快、成本更低
)
agent = Agent(model)

print(agent.chat("用三句话解释协变导数。"))
print(agent.chat("它和普通导数有什么区别？"))
```

第一轮回答会按 Markdown 小节解析，并由模型选择一个斜杠分隔的主题路径存入上
下文树。第二轮接收的是已归档的主题节点——记忆较短时全部加载，变长后只加载相
关分支——而不是第一轮对话原文的简单重放。

也可以接入任何 OpenAI 兼容端点：

```python
from deepclaw import Agent, OpenAIModel

model = OpenAIModel(
    "你是一位严谨的技术助手。",
    model="gpt-4o-mini",
    api_key="sk-...",
    base_url="https://your-endpoint.example/v1",
)
agent = Agent(model)
```

查看 Agent 记住了什么：

```python
def show(node, depth=0):
    print("  " * depth + f"- {node.title}")
    for child in node.children:
        show(child, depth + 1)

show(agent.context_manager.root)
```

几轮对话后的典型结构：

```text
- DeepClaw memory
  - 微分几何
    - 简介
    - 内蕴几何
      - 协变导数
        - 定义
        - 坐标表示
  - 线性代数
    - 特征值
      - 对角化
```

## 记忆如何组织

### 节点

每个 `ContextNode` 拥有四项内容和一条结构指针：

```python
node.title       # 可检索的主题名
node.summary     # 简短摘要，由调用方或 Agent 写入
node.full_text   # 仅该节点自己的正文，不包含子节点文本
node.children    # 直接子节点
node.parent      # 父节点；根节点为 None
```

节点还会获得稳定的 `id`，并提供 `is_leaf`。树结构通过管理器修改，节点内的
文本通过节点自身的方法修改。

### 主题路径

Agent 要求模型输出 2–4 段的斜杠主题路径：

```text
微分几何/简介                  ← 合法：有明确的本轮主题
微分几何/内蕴几何/协变导数      ← 合法：父级链稳定
微分几何                       ← 非法：只是领域，不是本轮主题
协变导数                       ← 非法：丢失父分类，会被挂到根上
```

路径中的每一段都会成为一个节点。中间段是分类节点，最后一段是本轮的主题节点。
这样，一个具体主题不会因为自身标题缺少父分类而直接挂到根节点。

如果模型连续给出不可用的单段标题，Agent 会退回到 `未分类/<主题>`，保证记忆
仍然可以导航。

## 上下文管理器用法

上下文管理器可以完全脱离模型独立使用。

```python
from deepclaw import ContextManager

cm = ContextManager(root_title="知识库")

geometry = cm.add_node(
    "微分几何",
    summary="研究光滑流形及其度量的几何学。",
    full_text="微分几何用微积分研究光滑流形及其度量。",
)
intrinsic = cm.add_node(
    "内蕴几何",
    summary="不依赖外部嵌入方式的几何性质。",
    full_text="内蕴几何研究仅凭流形内部即可测量的性质。",
    parent=geometry,
)
covariant = cm.add_node(
    "协变导数",
    summary="尊重流形联络的导数。",
    full_text="协变导数把微分推广到流形上的向量场。",
    parent=intrinsic,
)

print([node.title for node in cm.find("导数")])
print(covariant.brief())
```

预期输出：

```text
['协变导数']
Title: 协变导数
Summary: 尊重流形联络的导数。
Children: none
```

`find()` 从当前节点开始，递归搜索自身和所有后代的标题，按匹配度从高到低返回
至多 `n` 个节点。`search()` 调用 `find()`，再把命中节点各自的 `full_text`
用空行拼接：

```python
print(cm.search("几何"))
```

预期输出：

```text
微分几何用微积分研究光滑流形及其度量。

内蕴几何研究仅凭流形内部即可测量的性质。
```

修改节点内容不会影响子节点：

```python
covariant.append("\n它由流形的联络决定。")
covariant.overwrite(summary="基于联络定义的导数。")

print(covariant.summary)
print(covariant.full_text)
```

预期输出：

```text
基于联络定义的导数。
协变导数把微分推广到流形上的向量场。
它由流形的联络决定。
```

删除节点是管理器的操作。删除非叶子节点必须显式传入 `recursive=True`，根节点
永远不能删除：

```python
cm.delete_node(covariant)                  # 叶子节点：直接删除
cm.delete_node(geometry, recursive=True)   # 子树：显式递归删除
```

### 检索排序

标题在 Unicode NFKC 归一化、大小写折叠和空白压缩后进行比较，匹配优先级为：

1. 标题完全相等；
2. 标题前缀；
3. 标题子串；
4. 标题包含全部以空白分隔的查询词。

同分时，层级更浅的节点优先，再按树的先序排列。查询 `微分几何` 会找到分类节
点；查询 `导数` 会找到叶子节点，即使父分类标题里没有这个词。

只有标题参与匹配。摘要和全文在节点被选中后才读取，因此检索开销小且行为可预
期。

## Agent 如何管理上下文

### 短记忆：完整加载

如果估算出的完整存储上下文**不超过** `on_demand_threshold_chars`（默认
**6000 字符**），Agent 会把所有非空节点连同路径和完整正文一起放入提示词，
不调用检索规划器。在这个规模下，规划的开销大于它节省的 token。

### 长记忆：按需加载

当存储上下文**严格超过**阈值后：

1. Agent 让模型生成 **1–5 个精确检索词**，并结合最近的主题路径解析代词和
   追问。
2. 每个检索词最多检查 **3 个节点**。
3. 每个检索词**只有最匹配的一个节点**加载正文，且受
   `max_context_node_chars`（默认 2000）限制。
4. 其余匹配只加载标题、路径、id、摘要和子节点目录，不加载正文。
5. 模型可以调用 `context_read`，按 id 和字符偏移继续读取被摘要化或被截断的
   节点。

预加载总量同时受 `max_context_nodes` 和 `max_context_chars` 限制，因此即使
上下文树不断增长，提示词也大致保持稳定。

### 回答之后

Agent 会解析 Markdown 回答中代码块之外的 ATX 标题。每个标题按层级嵌套为小节
节点；回答开头的正文和用户问题存入本轮的主题节点。随后一次小型的归档调用会
生成主题路径和摘要，用于把该节点放入树中。系统只保留最近几个主题路径作为提
示，不保留原始对话记录。

### 内置工具

| 工具 | 作用 |
| --- | --- |
| `context_search(query, n=3)` | 预加载记忆不足时，按标题检索。最佳匹配附带有限正文；其余匹配只给摘要和子节点目录。 |
| `context_read(node_id, offset=0)` | 读取指定节点的正文和子节点目录；长文本可按字符偏移分页读取。 |

单次工具结果受 `max_tool_chars`（默认 8000）限制。未知工具、参数错误和工具
异常都会作为工具消息返回给模型，而不会中断整轮对话。

## 配置

```python
from deepclaw import Agent, ContextManager, DeepSeekModel

model = DeepSeekModel("你是一位严谨的助手。", thinking=False)
memory = ContextManager(root_title="我的长期记忆")

agent = Agent(
    model,
    context_manager=memory,          # 传 None 则由 Agent 自建
    system_prompt="回答尽量简洁。",   # 追加规则，内置行为准则仍保留
    tools=[],                         # 额外的模型工具
    max_steps=8,                      # 单次回答的模型/工具轮数上限
    context_results=3,                # 每个检索词的检查宽度，内部上限为 3
    max_context_nodes=15,             # 预加载节点总数
    max_context_chars=16000,          # 预加载字符总数
    max_context_node_chars=2000,      # 每个最佳匹配的正文上限
    on_demand_threshold_chars=6000,   # 超过该规模才启用按需加载
    max_tool_chars=8000,              # 单次工具结果上限
    temperature=None,                 # 为 None 时使用服务方默认值
    plan_queries=True,                # 设为 False 可关闭检索规划
)
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `context_manager` | `None` | 共享已有的树，或由 Agent 创建专属管理器。 |
| `system_prompt` | `None` | 追加到内置安全与行为准则之后。 |
| `tools` | `None` | 额外工具；同名时内置检索工具优先。 |
| `max_steps` | `8` | 单次回答允许的模型/工具迭代次数。 |
| `context_results` | `3` | 每个检索词检查的节点数，超过 3 会被截到 3。 |
| `max_context_nodes` | `15` | 预加载记忆块的节点数上限。 |
| `max_context_chars` | `16000` | 预加载记忆块的字符数上限。 |
| `max_context_node_chars` | `2000` | 每个最佳匹配节点的正文上限。 |
| `on_demand_threshold_chars` | `6000` | 超过该完整记忆规模后启用按需加载。 |
| `max_tool_chars` | `8000` | 单次工具调用返回的字符上限。 |
| `temperature` | `None` | 传给负责回答的模型。 |
| `plan_queries` | `True` | 设为 `False` 可跳过检索规划；在按需模式下也会停止自动预加载。 |

调用 `agent.clear_memory()` 可以删除所有对话节点，但保留根节点。只读属性
`agent.recent_topics`、`agent.context_manager` 和 `agent.tools` 可用于检查
内部状态。

## 扩展 DeepClaw

### 添加工具

```python
from deepclaw import Agent, DeepSeekModel, FunctionTool

def word_count(text: str) -> str:
    return str(len(text.split()))

tool = FunctionTool(
    "word_count",
    "统计一段文本的词数。",
    {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    word_count,
)

agent = Agent(DeepSeekModel("你是一位严谨的助手。", thinking=False), tools=[tool])
```

需要更多控制时，可以继承 `Tool` 并实现 `run(arguments)`。Agent 会把返回值转
为文本；异常会作为工具错误返回给模型。

### 在多个 Agent 之间共享记忆

```python
from deepclaw import Agent, ContextManager, DeepSeekModel

shared = ContextManager(root_title="项目共享记忆")
researcher = Agent(DeepSeekModel("你负责调研。", thinking=False), shared)
writer = Agent(DeepSeekModel("你负责写作。", thinking=False), shared)
```

两个 Agent 会读写同一棵树。管理器不加锁、不复制节点，并发写入需要应用层自行
串行化。

### 接入其他模型提供方

`Model` 刻意保持很小。子类只需要提供系统提示词、工具注册表，以及一个返回
`ModelResponse` 的非流式 `generate()`。历史始终由调用方传入，模型本身不保存
会话。

```python
from deepclaw import Model, ModelResponse

class MyModel(Model):
    def generate(self, messages, **kwargs):
        # 在这里调用你的模型服务，并返回归一化结果。
        return ModelResponse(content="...")
```

## API 速查

### `ContextManager`

| 成员 | 说明 |
| --- | --- |
| `ContextManager(root_title="Root", root_summary="", root_full_text="")` | 创建只含根节点的树。 |
| `add_node(title, summary="", full_text="", *, parent=None)` | 创建并挂载节点；`parent` 可以是节点或 id。 |
| `get_node(node_id)` | 按 id 取节点；不存在时抛出 `NodeNotFoundError`。 |
| `delete_node(node, *, recursive=False)` | 删除叶子或整棵子树；根节点受保护。 |
| `find(query, n=3, *, scope=None)` | 在指定范围及其后代中匹配标题。 |
| `search(query, n=3, *, scope=None)` | 拼接最佳匹配节点的全文。 |
| `root`、`len(cm)` | 根节点与管理器中的节点总数。 |

### `ContextNode`

| 成员 | 说明 |
| --- | --- |
| `id`、`title`、`summary`、`full_text` | 标识与内容。 |
| `children`、`parent`、`is_leaf` | 树结构。 |
| `overwrite(*, title=None, summary=None, full_text=None)` | 覆盖指定字段。 |
| `append(text, *, target="full_text")` | 追加文本，不自动插入分隔符。 |
| `delete(*, target="full_text")` | 清空 `summary`、`full_text` 或 `all`。 |
| `find(query, n=3)` | 搜索该节点及其后代。 |
| `search(query, n=3)` | 用空行拼接命中节点的全文。 |
| `catalog()` | 直接子节点的 `id` / `title` 目录。 |
| `brief()` | 标题、摘要和直接子节点目录。 |

### `Agent`

| 成员 | 说明 |
| --- | --- |
| `chat(message)` | 回答一轮、写入记忆并返回回答。 |
| `clear_memory()` | 删除所有对话节点，保留根节点。 |
| `add_tool(tool)` / `remove_tool(name)` | 管理调用方工具。 |
| `model`、`context_manager`、`system_prompt` | 只读视图。 |
| `tools`、`recent_topics`、`on_demand_threshold_chars` | 状态检查。 |

### 模型类

| 类 | 说明 |
| --- | --- |
| `Model` | 与提供方无关的基类。 |
| `OpenAIModel` | Chat Completions 适配器，支持 `base_url`、重试、工具和 JSON 模式。 |
| `DeepSeekModel` | 固定使用 `https://api.deepseek.com`，支持 `thinking` 和 `reasoning_effort`。 |
| `ModelResponse` | 归一化的 `content`、`tool_calls`、`reasoning`、`finish_reason`、`usage`。 |
| `Tool`、`FunctionTool` | 工具接口与普通函数包装器。 |

## 项目结构

```text
deepclaw/
├── README.md
├── README_ZH.md
├── LICENSE
├── requirements.txt
├── setup.py
├── MANIFEST.in
└── src/
    └── deepclaw/
        ├── __init__.py
        ├── context_manager/
        │   ├── __init__.py
        │   ├── manager.py
        │   ├── node.py
        │   └── errors.py
        └── agent/
            ├── __init__.py
            ├── agent.py
            ├── model.py
            └── errors.py
```

## 项目状态

DeepClaw 目前处于 **alpha** 阶段。上下文管理器核心小而稳定；Agent 层仍在演
进，1.0 之前公共 API 可能变化。

当前边界：

- 检索基于标题，尚无嵌入或混合检索。因此主题标题是否有意义，会直接影响检索
  质量。
- 记忆只存在于进程内，尚未提供持久化适配器；进程重启前需要自行保存整棵树。
- 调用是非流式的，工具循环会等待每个完整响应。
- 长记忆模式下每轮多一次小型检索规划调用；每轮都会有一次归档调用。短记忆会
  跳过规划。
- 主题归档由模型生成。严格提示词和兜底分类可以约束它，但它不是形式化的本体
  分类体系。

这些取舍换来的是一套容易检查、运行成本低、不依赖外部检索基础设施的上下文
系统。

## 许可证

MIT © 2026 Haozhe Xu。详见 [LICENSE](LICENSE)。

---

<p align="center">
  <strong>DeepClaw</strong> —— 上下文应该是一棵树，而不是一本流水账。<br>
  <em>与 DeepSeek Harness 共创。</em>
</p>
