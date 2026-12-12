"""Public interface for DeepClaw's agent and model layers.

Import :class:`Agent` together with a concrete model such as
:class:`DeepSeekModel`, or implement :class:`Model` for another provider.
Tools are described by :class:`Tool` or the convenience
:class:`FunctionTool`.
"""

from __future__ import annotations

from .agent import DEFAULT_AGENT_PROMPT, Agent
from .errors import AgentError
from .model import (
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

__all__ = [
    "Agent",
    "AgentError",
    "DEFAULT_AGENT_PROMPT",
    "DeepSeekModel",
    "FunctionTool",
    "Message",
    "Model",
    "ModelError",
    "ModelResponse",
    "OpenAIModel",
    "Tool",
    "ToolCall",
]
