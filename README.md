English | [中文](https://github.com/Haozhe-py/deepclaw/blob/main/README_ZH.md)

# 🦞 DeepClaw

**Infinite context, one branch at a time.**

DeepClaw is a long-context agent framework built around a **tree-shaped context
manager**. Instead of replaying an ever-growing transcript, it stores knowledge
as topic nodes, retrieves only the branches a turn actually needs, and gives the
model tools to look further when it must.

![Created with DeepSeek Harness](https://img.shields.io/badge/Created%20with-DeepSeek%20Harness-5B4BFF?style=for-the-badge)

> ### 🌱 Created with DeepSeek Harness
>
> DeepClaw was designed, implemented, and documented in collaboration with
> **DeepSeek Harness**, an agent runtime for long-running software work.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-alpha-orange.svg)](#project-status)

---

## Contents

- [Why DeepClaw](#why-deepclaw)
- [Design principles](#design-principles)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [How memory is organized](#how-memory-is-organized)
- [Using the context manager](#using-the-context-manager)
- [How the agent manages context](#how-the-agent-manages-context)
- [Configuration](#configuration)
- [Extending DeepClaw](#extending-deepclaw)
- [API reference](#api-reference)
- [Project layout](#project-layout)
- [Project status](#project-status)
- [License](#license)

---

## Why DeepClaw

A model rarely needs every previous token to answer the current question. Yet
most chat systems send the whole history on every turn. The prompt grows with
the conversation, cost grows with the prompt, and most of the text is irrelevant
to the step at hand.

Classic retrieval-augmented generation cuts the prompt down, but flat chunks lose
the relationships between ideas. A chunk about a definition, a chunk about its
proof, and a chunk about its application look equally distant unless something
preserves their structure.

DeepClaw keeps that structure:

| Layer | What it stores | What it is for |
| --- | --- | --- |
| **Title** | A short, searchable topic name | Finding the right branch |
| **Summary** | One or two sentences | Cheap background for secondary matches |
| **Full text** | The complete text of this node only | Precise answers, loaded on demand |
| **Children** | A directory of subtopics | Navigating deeper without loading everything |

The context manager is deliberately model-free. It stores and retrieves. The
agent decides what to load, and the model layer performs provider calls.

## Design principles

1. **Context is a tree, not a transcript.** A conversation becomes a hierarchy
   of topics, not a flat list of messages.
2. **Retrieve by topic, not by embedding.** Titles are matched with deterministic
   normalization and ranking. There is no vector database, no embedding service,
   and no hidden similarity model. Retrieval is predictable and debuggable.
3. **Load lazily, but not prematurely.** If the memory is short, loading all of
   it is cheaper than planning a retrieval. DeepClaw only switches to on-demand
   loading after the stored context crosses a character threshold.
4. **Load the best branch fully, the rest lightly.** For each search phrase, only
   the top match contributes a bounded slice of full text; other matches
   contribute summaries and child catalogs.
5. **Keep the provider replaceable.** `Model` is a small abstraction;
   `OpenAIModel` covers any Chat Completions endpoint and `DeepSeekModel` fixes
   the DeepSeek endpoint and thinking options.
6. **The model labels memory; the manager never invents it.** Summaries, topic
   paths, and answers are written by the model. The manager only stores them.

## Architecture

```text
                          user message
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
                 │  │  ├── category       │  │
                 │  │  │   ├── topic      │  │
                 │  │  │   │   ├── section│  │
                 │  │  │   │   └── ...    │  │
                 │  │  │   └── ...        │  │
                 │  │  └── ...            │  │
                 │  └─────────────────────┘  │
                 └───────────────────────────┘
                               │
                               ▼
                    answer + new memory nodes
```

A turn flows through the agent like this:

```text
question
   │
   ├─ memory ≤ threshold ──► load every stored node ──────────────┐
   │                                                             │
   └─ memory > threshold ──► plan 1–5 phrases ──► retrieve ≤ 3    │
                                nodes per phrase                  │
                                (best match gets text;            │
                                 others get summaries)            │
                                                                  ▼
                                                        model + memory + tools
                                                                  │
                                                            final answer
                                                                  │
                                              Markdown → sections → topic path
                                                                  │
                                                          tree updated
```

## Installation

DeepClaw requires **Python 3.10 or newer**. Its only runtime dependency is the
official `openai` SDK (`openai>=3.66.0`), which is also used for DeepSeek's
OpenAI-compatible endpoint.

```bash
pip install deepclaw-agent
```

The import package is `deepclaw`:

```python
import deepclaw
```

> **About the distribution name.** The name `deepclaw` on PyPI is already used by
> an unrelated robotics benchmark, so the distribution is published as
> `deepclaw-agent`. The import name remains `deepclaw`. Avoid installing both
> distributions in the same environment, because they expose the same top-level
> package name.

Install from a source checkout:

```bash
pip install -e .
```

Install the development tools as well:

```bash
pip install -e ".[dev]"
```

## Quick start

Set a DeepSeek API key. `DeepSeekModel` reads `DEEPSEEK_API_KEY` automatically:

```bash
export DEEPSEEK_API_KEY="sk-..."
```

```python
from deepclaw import Agent, DeepSeekModel

model = DeepSeekModel(
    "You are a careful technical assistant.",
    thinking=False,  # faster and cheaper when reasoning traces are not needed
)
agent = Agent(model)

print(agent.chat("Explain the covariant derivative in three sentences."))
print(agent.chat("How does it differ from an ordinary derivative?"))
```

The first answer is parsed into Markdown sections and stored under a
slash-separated topic path chosen by the model. The second turn receives stored
topic nodes — all of them while memory is short, and only the relevant branches
once it grows — rather than a replay of the raw transcript.

You can also use any OpenAI-compatible endpoint:

```python
from deepclaw import Agent, OpenAIModel

model = OpenAIModel(
    "You are a careful technical assistant.",
    model="gpt-4o-mini",
    api_key="sk-...",
    base_url="https://your-endpoint.example/v1",
)
agent = Agent(model)
```

Inspect what the agent remembered:

```python
def show(node, depth=0):
    print("  " * depth + f"- {node.title}")
    for child in node.children:
        show(child, depth + 1)

show(agent.context_manager.root)
```

A typical tree after a few turns:

```text
- DeepClaw memory
  - Differential geometry
    - Introduction
    - Intrinsic geometry
      - Covariant derivative
        - Definition
        - Coordinate expression
  - Linear algebra
    - Eigenvalues
      - Diagonalization
```

## How memory is organized

### Nodes

Every `ContextNode` owns four pieces of data and one structural pointer:

```python
node.title       # searchable topic name
node.summary     # short overview, written by the caller or the agent
node.full_text   # this node's own text; child text is never folded in
node.children    # immediate child nodes
node.parent      # parent node, or None for the root
```

Nodes also receive a stable `id` and expose `is_leaf`. Tree structure is changed
through the manager; text inside a node is changed through the node itself.

### Topic paths

The agent asks the model for a slash-separated topic path with 2–4 segments:

```text
微分几何/简介                  ← valid leaf topic
微分几何/内蕴几何/协变导数      ← valid, with a stable parent chain
微分几何                       ← invalid: a field, not this round's topic
协变导数                       ← invalid: loses its parent category
```

Each segment becomes a node. Intermediate segments act as category nodes; the
final segment is the round's topic node. This prevents a specific subject from
being attached directly to the root just because its own title lacks a parent.

If the model repeatedly produces an unusable single-segment title, the agent
falls back to `未分类/<topic>`, so memory stays navigable.

## Using the context manager

The context manager works independently of any model.

```python
from deepclaw import ContextManager

cm = ContextManager(root_title="Knowledge base")

geometry = cm.add_node(
    "Differential geometry",
    summary="Geometry built on smooth manifolds.",
    full_text="Differential geometry studies smooth manifolds and their metrics.",
)
intrinsic = cm.add_node(
    "Intrinsic geometry",
    summary="Properties that do not depend on the embedding.",
    full_text="Intrinsic geometry studies properties measurable from within a manifold.",
    parent=geometry,
)
covariant = cm.add_node(
    "Covariant derivative",
    summary="A derivative that respects the manifold's connection.",
    full_text="The covariant derivative extends differentiation to vector fields on a manifold.",
    parent=intrinsic,
)

print([node.title for node in cm.find("derivative")])
print(covariant.brief())
```

Expected output:

```text
['Covariant derivative']
Title: Covariant derivative
Summary: A derivative that respects the manifold's connection.
Children: none
```

`find()` searches the current node and all descendants by title and returns at
most `n` matches, best first. `search()` calls `find()` and concatenates the
matched nodes' own `full_text` with blank lines:

```python
print(cm.search("geometry"))
```

Expected output:

```text
Differential geometry studies smooth manifolds and their metrics.

Intrinsic geometry studies properties measurable from within a manifold.
```

Editing a node never touches its children:

```python
covariant.append("\nIt is determined by the connection.")
covariant.overwrite(summary="A connection-based derivative.")

print(covariant.summary)
print(covariant.full_text)
```

Expected output:

```text
A connection-based derivative.
The covariant derivative extends differentiation to vector fields on a manifold.
It is determined by the connection.
```

Deleting a node is a manager operation. A non-leaf node requires
`recursive=True`, and the root can never be deleted:

```python
cm.delete_node(covariant)                  # leaf: OK
cm.delete_node(geometry, recursive=True)   # subtree: explicit
```

### Retrieval ranking

Titles are compared after Unicode NFKC normalization, case folding, and
whitespace compaction. Matches are ranked by:

1. exact title match;
2. title prefix;
3. title substring;
4. titles containing every whitespace-separated query term.

Ties favor shallower nodes and then tree order. A query such as `微分几何` finds
the category; a query such as `derivative` finds the leaf even when the parent
category does not mention that word.

Only titles participate in matching. Summaries and full text are read after a
node has been selected, which keeps retrieval inexpensive and predictable.

## How the agent manages context

### Short memory: load everything

If the estimated full stored memory is **at or below** `on_demand_threshold_chars`
(default **6,000 characters**), the agent renders every non-empty node with its
path and complete text. It does not call the retrieval planner. At this size,
planning costs more than it saves.

### Long memory: retrieve on demand

Once the stored memory **strictly exceeds** the threshold:

1. The agent asks the model for **1–5 precise search phrases**, using recent
   topic paths to resolve pronouns and follow-up questions.
2. Each phrase inspects at most **3 nodes**.
3. Only the **best match for each phrase** loads full text, capped by
   `max_context_node_chars` (default 2,000).
4. Remaining matches load their title, path, id, summary, and child catalog —
   but no text.
5. The model can call `context_read` with an id and an offset to page through a
   node that was summarized or truncated.

The total preloaded memory is bounded by `max_context_nodes` and
`max_context_chars`, so the prompt stays roughly constant as the tree grows.

### After the answer

The agent parses the Markdown answer outside fenced code blocks. Each ATX heading
becomes a section node nested by heading level; the introductory text and the
user's question are stored in the round's topic node. A small labeling call then
produces the topic path and summary used to place that node in the tree. Only the
paths of the last few topics are retained as hints; the raw transcript is not.

### Built-in tools

| Tool | Purpose |
| --- | --- |
| `context_search(query, n=3)` | Search memory by title when preloaded memory is insufficient. The best match includes limited full text; other matches include summaries and child catalogs. |
| `context_read(node_id, offset=0)` | Read a specific node's full text and child catalog, paging through long text by character offset. |

Tool results are capped by `max_tool_chars` (default 8,000). Unknown tools,
invalid arguments, and tool exceptions are returned to the model as tool
messages instead of aborting the conversation.

## Configuration

```python
from deepclaw import Agent, ContextManager, DeepSeekModel

model = DeepSeekModel("You are a precise assistant.", thinking=False)
memory = ContextManager(root_title="My long-term memory")

agent = Agent(
    model,
    context_manager=memory,          # None: create a private manager
    system_prompt="Answer concisely.",  # extra rules; built-in protocol is kept
    tools=[],                         # extra model-callable tools
    max_steps=8,                      # model/tool round trips per answer
    context_results=3,                # per-phrase lookup width, capped at 3
    max_context_nodes=15,             # total preloaded nodes
    max_context_chars=16000,          # total preloaded characters
    max_context_node_chars=2000,      # full text per best match
    on_demand_threshold_chars=6000,   # switch to retrieval above this size
    max_tool_chars=8000,              # cap for one tool result
    temperature=None,                 # provider default when None
    plan_queries=True,                # False: skip planner and auto-preload
)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `context_manager` | `None` | Share an existing tree, or let the agent create one. |
| `system_prompt` | `None` | Appended to the built-in safety and behavior protocol. |
| `tools` | `None` | Additional tools; built-in retrieval tools win name collisions. |
| `max_steps` | `8` | Maximum model/tool iterations for one answer. |
| `context_results` | `3` | Nodes inspected per phrase. Values above 3 are capped. |
| `max_context_nodes` | `15` | Maximum nodes in the preloaded memory block. |
| `max_context_chars` | `16000` | Maximum characters in the preloaded memory block. |
| `max_context_node_chars` | `2000` | Full-text limit for each best match. |
| `on_demand_threshold_chars` | `6000` | Full-memory size at which on-demand loading begins. |
| `max_tool_chars` | `8000` | Maximum characters returned by one tool call. |
| `temperature` | `None` | Forwarded to the answering model. |
| `plan_queries` | `True` | Set to `False` to skip planning (and automatic preloading in on-demand mode). |

Use `agent.clear_memory()` to delete all conversation nodes while keeping the
root. The `agent.recent_topics`, `agent.context_manager`, and `agent.tools`
properties expose read-only views for inspection.

## Extending DeepClaw

### Add a tool

```python
from deepclaw import Agent, DeepSeekModel, FunctionTool

def word_count(text: str) -> str:
    return str(len(text.split()))

tool = FunctionTool(
    "word_count",
    "Count the words in a piece of text.",
    {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    word_count,
)

agent = Agent(DeepSeekModel("You are precise.", thinking=False), tools=[tool])
```

For more control, subclass `Tool` and implement `run(arguments)`. The agent
converts return values to text; exceptions are reported back to the model.

### Share memory between agents

```python
from deepclaw import Agent, ContextManager, DeepSeekModel

shared = ContextManager(root_title="Shared project memory")
researcher = Agent(DeepSeekModel("You research.", thinking=False), shared)
writer = Agent(DeepSeekModel("You write.", thinking=False), shared)
```

Both agents read and write the same tree. The manager does not lock or copy
nodes, so serialize concurrent writers at the application level.

### Implement another provider

`Model` is intentionally small. A subclass supplies a system prompt, a tool
registry, and one non-streaming `generate()` call that returns a
`ModelResponse`. History is always passed in by the caller; the model never
stores a conversation.

```python
from deepclaw import Model, ModelResponse

class MyModel(Model):
    def generate(self, messages, **kwargs):
        # Call your provider here and return normalized output.
        return ModelResponse(content="...")
```

## API reference

### `ContextManager`

| Member | Description |
| --- | --- |
| `ContextManager(root_title="Root", root_summary="", root_full_text="")` | Create a tree with one root. |
| `add_node(title, summary="", full_text="", *, parent=None)` | Create and attach a node; `parent` may be a node or id. |
| `get_node(node_id)` | Fetch a node by id; raises `NodeNotFoundError`. |
| `delete_node(node, *, recursive=False)` | Remove a leaf or a whole subtree. The root is protected. |
| `find(query, n=3, *, scope=None)` | Title matches from a scope and its descendants. |
| `search(query, n=3, *, scope=None)` | Concatenated full text of the top matches. |
| `root`, `len(cm)` | Root node and managed node count. |

### `ContextNode`

| Member | Description |
| --- | --- |
| `id`, `title`, `summary`, `full_text` | Identity and content. |
| `children`, `parent`, `is_leaf` | Tree structure. |
| `overwrite(*, title=None, summary=None, full_text=None)` | Replace selected fields. |
| `append(text, *, target="full_text")` | Append without inserting a separator. |
| `delete(*, target="full_text")` | Clear `summary`, `full_text`, or `all`. |
| `find(query, n=3)` | Search this node and its descendants. |
| `search(query, n=3)` | Join matching nodes' full text with blank lines. |
| `catalog()` | `id`/`title` entries for immediate children. |
| `brief()` | Title, summary, and immediate child catalog. |

### `Agent`

| Member | Description |
| --- | --- |
| `chat(message)` | Answer one turn, store it, and return the answer. |
| `clear_memory()` | Remove all stored conversation nodes, keep the root. |
| `add_tool(tool)` / `remove_tool(name)` | Manage caller tools. |
| `model`, `context_manager`, `system_prompt` | Read-only views. |
| `tools`, `recent_topics`, `on_demand_threshold_chars` | Introspection. |

### Models

| Class | Description |
| --- | --- |
| `Model` | Provider-neutral base class. |
| `OpenAIModel` | Chat Completions adapter with `base_url`, retries, tools, and JSON mode. |
| `DeepSeekModel` | `OpenAIModel` fixed to `https://api.deepseek.com`, with `thinking` and `reasoning_effort`. |
| `ModelResponse` | Normalized `content`, `tool_calls`, `reasoning`, `finish_reason`, `usage`. |
| `Tool`, `FunctionTool` | Tool interface and callable wrapper. |

## Project layout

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

## Project status

DeepClaw is **alpha software**. The core context manager is small and stable;
the agent layer is still evolving, and public APIs may change before 1.0.

Current boundaries:

- Retrieval is title-based. There are no embeddings or hybrid search yet, so
  topic titles must be meaningful for good results.
- Memory is in-process only. There is no persistence adapter yet; save the tree
  yourself if a process must restart.
- Calls are non-streaming. The tool loop waits for each complete response.
- Each long-memory turn adds a small planning call, and every turn adds a small
  labeling call. Short memories skip the planner.
- Topic labeling is model-generated. It is guided by strict prompts and a
  fallback category, but it is not a formal taxonomy.

These are deliberate tradeoffs for a system that is easy to inspect, cheap to
run, and free of external retrieval infrastructure.

## License

MIT © 2026 Haozhe Xu. See [LICENSE](LICENSE).

---

<p align="center">
  <strong>DeepClaw</strong> — because context should be a tree, not a transcript.<br>
  <em>Created with DeepSeek Harness.</em>
</p>
