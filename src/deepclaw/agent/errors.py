"""Exception types raised by the DeepClaw agent layer."""

from __future__ import annotations

__all__ = ["AgentError"]


class AgentError(RuntimeError):
    """Base error for agent orchestration failures.

    Provider transport errors are raised by the model implementation and are
    not wrapped. This error covers agent-level failures such as a tool loop
    that never produces a final answer or a completion with empty content.
    """
