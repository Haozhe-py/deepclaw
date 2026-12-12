"""Tree lifecycle and title-based retrieval for DeepClaw.

The manager owns node creation, deletion, and lookup. It deliberately does not
summarize content or decide which nodes belong in a model prompt; those choices
stay with the application or agent layer.
"""

from __future__ import annotations

from .errors import ContextManagerError, NodeNotFoundError
from .node import ContextNode

__all__ = ["ContextManager"]


class ContextManager:
    """Manage a tree of :class:`ContextNode` objects.

    The tree always has one root created by the manager. Callers store their
    own summaries and full text, attach child topics, and retrieve nodes by id
    or by matching titles. The retrieval helpers delegate to the selected
    node, so a search covers that node and its descendants only.
    """

    __slots__ = ("_root", "_nodes")

    def __init__(
        self,
        root_title: str = "Root",
        root_summary: str = "",
        root_full_text: str = "",
    ) -> None:
        """Create a manager with a single root node.

        ``root_title``, ``root_summary``, and ``root_full_text`` initialize the
        root exactly as supplied. Use ``add_node`` to grow the tree and read
        :attr:`root` for the entry point.
        """
        root = ContextNode(root_title, root_summary, root_full_text)
        self._root = root
        self._nodes: dict[str, ContextNode] = {root.id: root}

    @property
    def root(self) -> ContextNode:
        """Return the tree's root node.

        The root cannot be deleted and is the default parent for new nodes and
        the default scope for title searches.
        """
        return self._root

    def __len__(self) -> int:
        """Return the number of nodes currently managed, including the root.

        Only nodes attached to this manager are counted; detached subtrees are
        excluded after deletion.
        """
        return len(self._nodes)

    def add_node(
        self,
        title: str,
        summary: str = "",
        full_text: str = "",
        *,
        parent: ContextNode | str | None = None,
    ) -> ContextNode:
        """Create a node and attach it under ``parent``.

        ``parent`` may be a node object or a node id; it defaults to the root.
        The new node stores the supplied summary and its own full text only.
        The created node is returned for immediate editing or further use.
        """
        parent_node = self._root if parent is None else self._resolve_node(parent, "parent")
        child = ContextNode(title, summary, full_text)
        parent_node._add_child(child)
        self._nodes[child.id] = child
        return child

    def get_node(self, node_id: str) -> ContextNode:
        """Return the node with a given id.

        A missing id raises :class:`NodeNotFoundError`. Use this method when a
        node's :meth:`ContextNode.catalog` returned an id and the child's summary or
        full text is now needed.
        """
        if not isinstance(node_id, str):
            raise TypeError("node_id must be a string")
        node = self._nodes.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)
        return node

    def delete_node(
        self,
        node: ContextNode | str,
        *,
        recursive: bool = False,
    ) -> ContextNode:
        """Remove a node from the managed tree and its id index.

        A node with children requires ``recursive=True``; otherwise the call
        raises :class:`ContextManagerError`. The root can never be deleted.
        The returned node keeps its detached subtree intact, but none of those
        nodes can be used with this manager afterward.
        """
        target = self._resolve_node(node, "node")
        if target is self._root:
            raise ContextManagerError("The root node cannot be deleted.")
        if target.children and not recursive:
            raise ContextManagerError(
                "Cannot delete a non-leaf node without recursive=True."
            )

        subtree = self._collect_subtree(target)
        if target.parent is not None:
            target.parent._remove_child(target)
        for removed in subtree:
            self._nodes.pop(removed.id, None)
        return target

    def find(
        self,
        query: str,
        n: int = 3,
        *,
        scope: ContextNode | str | None = None,
    ) -> list[ContextNode]:
        """Return up to ``n`` title matches from a scope and its descendants.

        ``scope`` defaults to the root and accepts a node object or id. This
        is a convenience wrapper around :meth:`ContextNode.find`, which owns
        the matching and ranking rules.
        """
        start = self._root if scope is None else self._resolve_node(scope, "scope")
        return start.find(query, n=n)

    def search(
        self,
        query: str,
        n: int = 3,
        *,
        scope: ContextNode | str | None = None,
    ) -> str:
        """Return concatenated full text from top title matches.

        ``scope`` defaults to the root and accepts a node object or id. The
        method delegates to :meth:`ContextNode.search`, which finds the nodes
        and joins their own full text.
        """
        start = self._root if scope is None else self._resolve_node(scope, "scope")
        return start.search(query, n=n)

    def _resolve_node(
        self,
        reference: ContextNode | str,
        role: str,
    ) -> ContextNode:
        """Resolve a node reference and verify it belongs to this manager.

        String references are looked up by id. Node objects are checked by
        identity so a stale or foreign node with a reused id cannot slip in.
        ``role`` is included in the error message for easier debugging.
        """
        if isinstance(reference, str):
            return self.get_node(reference)
        if isinstance(reference, ContextNode):
            registered = self._nodes.get(reference.id)
            if registered is not reference:
                raise ContextManagerError(f"{role} does not belong to this context manager.")
            return reference
        raise TypeError(f"{role} must be a ContextNode, a node id, or None.")

    def _collect_subtree(self, start: ContextNode) -> list[ContextNode]:
        """Return ``start`` and all descendants in pre-order.

        The method is used by recursive deletion to remove every id from the
        manager's index. It does not alter parent or child links.
        """
        collected: list[ContextNode] = []
        stack = [start]
        while stack:
            current = stack.pop()
            collected.append(current)
            stack.extend(reversed(current.children))
        return collected

