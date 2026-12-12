"""Exceptions exposed by DeepClaw's context manager.

The module keeps the failure contract small: every library-specific failure
derives from :class:`ContextManagerError`, while standard ``TypeError`` and
``ValueError`` are reserved for invalid argument values.
"""

from __future__ import annotations

__all__ = ["ContextManagerError", "NodeNotFoundError"]


class ContextManagerError(Exception):
    """Base class for invalid context-tree operations.

    Catch this type when callers need one boundary for every DeepClaw
    context failure. It is raised for operations such as deleting the root,
    deleting a non-empty node without recursion, or using a node that is not
    part of the current manager.
    """


class NodeNotFoundError(ContextManagerError):
    """Raised when a node id cannot be resolved in a manager.

    The requested identifier is available as :attr:`node_id`, which allows
    callers to report a useful error without parsing the message.
    """

    def __init__(self, node_id: object) -> None:
        """Store the missing identifier and build the error message.

        ``node_id`` is accepted as an object because callers may mistakenly
        pass a non-string lookup key; preserving it makes the failure easier
        to diagnose.
        """
        self.node_id = node_id
        super().__init__(f"Context node not found: {node_id!r}")
