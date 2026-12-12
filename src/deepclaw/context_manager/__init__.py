"""Public interface for DeepClaw's tree-shaped context manager.

Import :class:`ContextManager` and :class:`ContextNode` directly from this
package. The manager handles tree structure, while nodes own caller-written
content and recursive title lookup.
"""

from __future__ import annotations

from .errors import ContextManagerError, NodeNotFoundError
from .manager import ContextManager
from .node import ContextNode

__all__ = [
    "ContextManager",
    "ContextManagerError",
    "ContextNode",
    "NodeNotFoundError",
]
