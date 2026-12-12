"""DeepClaw: a long-context agent built around a tree-shaped context store.

The package exposes the context manager, the model adapters, and the agent
that ties them together::

    from deepclaw import Agent, DeepSeekModel

    agent = Agent(DeepSeekModel("You are a precise assistant.", thinking=False))
    print(agent.chat("Introduce yourself."))

Context text is stored and retrieved by the manager; the agent decides which
nodes enter a prompt and the model layer performs provider calls.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .agent import (
    DEFAULT_AGENT_PROMPT,
    Agent,
    AgentError,
    DeepSeekModel,
    FunctionTool,
    Message,
    Model,
    ModelError,
    ModelResponse,
    OpenAIModel,
    Tool,
    ToolCall,
)
from .context_manager import (
    ContextManager,
    ContextManagerError,
    ContextNode,
    NodeNotFoundError,
)

__all__ = [
    "__version__",
    "Agent",
    "AgentError",
    "ContextManager",
    "ContextManagerError",
    "ContextNode",
    "DEFAULT_AGENT_PROMPT",
    "DeepSeekModel",
    "FunctionTool",
    "Message",
    "Model",
    "ModelError",
    "ModelResponse",
    "NodeNotFoundError",
    "OpenAIModel",
    "Tool",
    "ToolCall",
]
