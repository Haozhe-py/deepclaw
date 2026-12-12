"""The node type used by DeepClaw's context tree.

A node owns its title, summary, full text, and child branches. It also provides
the primary lookup interface: searching titles below a node and returning the
best matches, or concatenating their text for a retrieval request.
"""

from __future__ import annotations

import unicodedata
from typing import Literal
from uuid import uuid4

__all__ = ["ContextNode"]

WriteTarget = Literal["summary", "full_text"]
DeleteTarget = Literal["summary", "full_text", "all"]


class ContextNode:
    """A single entry in a DeepClaw context tree.

    A node is the storage unit for one topic. ``title`` is used for retrieval,
    ``summary`` is a short caller-written overview, and ``full_text`` contains
    only this node's own complete text. Children are addressed separately and
    their text is never folded into this node.
    """

    __slots__ = ("_id", "_title", "_summary", "_full_text", "_children", "_parent")

    def __init__(
        self,
        title: str,
        summary: str = "",
        full_text: str = "",
    ) -> None:
        """Create a standalone node with caller-provided content.

        Nodes are normally created through ``ContextManager.add_node``, which
        links them into a tree. This constructor is public so a root or a
        detached subtree can also be built explicitly. Every node receives an
        automatically generated id.
        """
        self._id = uuid4().hex
        self._title = _validate_title(title)
        self._summary = _validate_text(summary, "summary")
        self._full_text = _validate_text(full_text, "full_text")
        self._children: list[ContextNode] = []
        self._parent: ContextNode | None = None

    @property
    def id(self) -> str:
        """Return the immutable identifier assigned to this node.

        The identifier is unique within a manager and can be passed to
        ``ContextManager.get_node`` or used in a child catalog for a precise
        follow-up lookup.
        """
        return self._id

    @property
    def title(self) -> str:
        """Return the node's searchable title.

        Titles are trimmed on write and are compared by :meth:`find` after
        Unicode normalization and case folding.
        """
        return self._title

    @property
    def summary(self) -> str:
        """Return the short overview written by the caller.

        The manager never generates or truncates this value; use
        :meth:`overwrite` or :meth:`append` to maintain it.
        """
        return self._summary

    @property
    def full_text(self) -> str:
        """Return this node's complete text, excluding all child text.

        This value is stored exactly as supplied, apart from the explicit
        writes made through the node's editing methods.
        """
        return self._full_text

    @property
    def children(self) -> tuple[ContextNode, ...]:
        """Return an immutable snapshot of the immediate children.

        The tuple is a copy, so changing it does not alter the tree. Tree
        structure is changed through ``ContextManager`` methods.
        """
        return tuple(self._children)

    @property
    def parent(self) -> ContextNode | None:
        """Return the parent node when one is attached.

        Roots and subtrees detached by ``ContextManager.delete_node`` return
        ``None``. Descendants of a detached subtree still point to their own
        parent inside that subtree.
        """
        return self._parent

    @property
    def is_leaf(self) -> bool:
        """Return whether this node currently has no children.

        A leaf can be deleted without ``recursive=True``; a non-leaf node
        requires the manager's recursive mode.
        """
        return not self._children

    def overwrite(
        self,
        *,
        title: str | None = None,
        summary: str | None = None,
        full_text: str | None = None,
    ) -> ContextNode:
        """Overwrite selected fields of this node in a single operation.

        A field left as ``None`` keeps its current value. An empty string
        clears a summary or full text, while an empty title is rejected.
        Children and their text are never modified. The node itself is
        returned so writes can be chained.
        """
        new_title = self._title if title is None else _validate_title(title)
        new_summary = self._summary if summary is None else _validate_text(summary, "summary")
        new_full_text = (
            self._full_text if full_text is None else _validate_text(full_text, "full_text")
        )

        self._title = new_title
        self._summary = new_summary
        self._full_text = new_full_text
        return self

    def append(self, text: str, *, target: WriteTarget = "full_text") -> ContextNode:
        """Append text verbatim to the summary or full text.

        No separator is inserted, so callers should include their own spaces
        or newlines when needed. ``target`` must be ``summary`` or
        ``full_text``. Child nodes and all other fields are left unchanged.
        """
        if target not in ("summary", "full_text"):
            raise ValueError("target must be 'summary' or 'full_text'")
        appended = _validate_text(text, "text", allow_empty=False)

        if target == "summary":
            self._summary += appended
        else:
            self._full_text += appended
        return self

    def delete(self, *, target: DeleteTarget = "full_text") -> ContextNode:
        """Delete stored text from this node.

        ``target`` selects ``summary``, ``full_text``, or ``all``. Clearing
        text does not remove the node or any children. To remove a node from
        the tree, use ``ContextManager.delete_node`` instead.
        """
        if target not in ("summary", "full_text", "all"):
            raise ValueError("target must be 'summary', 'full_text', or 'all'")

        if target in ("summary", "all"):
            self._summary = ""
        if target in ("full_text", "all"):
            self._full_text = ""
        return self

    def find(self, query: str, n: int = 3) -> list[ContextNode]:
        """Search this node and all descendants by title.

        Returns up to ``n`` matching nodes, ordered from strongest to weakest
        match. Exact titles rank before prefixes, substrings, and matches
        containing all whitespace-separated query terms. Ties favor shallower
        nodes and then tree order. A non-positive ``n`` is rejected.
        """
        normalized_query = _validate_query(query)
        limit = _validate_limit(n)

        matches: list[tuple[int, int, int, ContextNode]] = []
        stack: list[tuple[ContextNode, int]] = [(self, 0)]
        visit_order = 0

        while stack:
            current, depth = stack.pop()
            score = _score_title(current.title, normalized_query)
            if score:
                matches.append((score, depth, visit_order, current))
            visit_order += 1

            # Push in reverse so children are visited left to right.
            stack.extend((child, depth + 1) for child in reversed(current.children))

        matches.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[3] for item in matches[:limit]]

    def search(self, query: str, n: int = 3) -> str:
        """Return concatenated text from the top title matches.

        Calls :meth:`find` with the same query and limit, then joins each
        matched node's own ``full_text`` with blank lines. Titles and child
        text are not added automatically, and matches with no full text
        contribute nothing.
        """
        return "\n\n".join(
            node.full_text for node in self.find(query, n=n) if node.full_text
        )

    def catalog(self) -> list[dict[str, str]]:
        """Return a compact directory of immediate children.

        Each entry contains only the child's ``id`` and ``title``. This keeps
        a node overview small; callers can retrieve a child's summary or full
        text only when the task needs it.
        """
        return [{"id": child.id, "title": child.title} for child in self._children]

    def brief(self) -> str:
        """Render this node's summary and immediate child catalog as text.

        The result intentionally excludes child summaries and child text, so
        it can be placed in a small model context. The caller still decides
        whether and where to use this rendering.
        """
        lines = [f"Title: {self._title}", f"Summary: {self._summary}"]
        if self._children:
            lines.append("Children:")
            lines.extend(f"- {child.id}: {child.title}" for child in self._children)
        else:
            lines.append("Children: none")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return a concise debugging representation of this node.

        Only identity, title, and immediate child count are shown; potentially
        large text fields are omitted on purpose.
        """
        return (
            f"ContextNode(id={self._id!r}, title={self._title!r}, "
            f"children={len(self._children)})"
        )

    def _add_child(self, child: ContextNode) -> None:
        """Attach a child and update its parent pointer.

        This is a manager-internal operation. The manager validates ownership
        and is responsible for adding the child to its id index.
        """
        child._parent = self
        self._children.append(child)

    def _remove_child(self, child: ContextNode) -> None:
        """Detach a direct child and clear its parent pointer.

        The manager calls this only after validating that the child is a
        member of this node, so a missing child indicates inconsistent state.
        """
        self._children.remove(child)
        child._parent = None


def _validate_title(value: object) -> str:
    """Return a trimmed, non-empty title after validating its type.

    Titles are the retrieval key, so surrounding whitespace is discarded and
    an empty title is rejected rather than becoming an unusable node.
    """
    if not isinstance(value, str):
        raise TypeError("title must be a string")
    title = value.strip()
    if not title:
        raise ValueError("title must not be empty")
    return title


def _validate_text(value: object, field: str, *, allow_empty: bool = True) -> str:
    """Return validated text for a node field.

    Text is preserved exactly. ``allow_empty`` can be disabled for appends,
    where an empty write would silently do nothing.
    """
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not allow_empty and value == "":
        raise ValueError(f"{field} must not be empty")
    return value


def _validate_query(query: object) -> str:
    """Return a normalized, non-empty search query.

    Empty or whitespace-only queries are rejected because they would match
    every title and make retrieval meaningless.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    normalized = _normalize(query)
    if not normalized:
        raise ValueError("query must not be empty")
    return normalized


def _validate_limit(n: object) -> int:
    """Return a validated positive result limit.

    The limit controls how many nodes :meth:`ContextNode.find` returns and
    must be a positive integer; booleans are rejected despite their integer
    subclassing.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an integer")
    if n < 1:
        raise ValueError("n must be at least 1")
    return n


def _normalize(value: str) -> str:
    """Normalize text for case-insensitive, Unicode-aware comparison.

    NFKC folds width variants, case folding handles letter case, and whitespace
    collapsing makes titles with irregular spacing searchable.
    """
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _score_title(title: str, normalized_query: str) -> int:
    """Score how well a title matches an already-normalized query.

    Scores are 4 for an exact match, 3 for a prefix, 2 for a substring, and 1
    when every space-separated query term appears. Zero means no match.
    """
    normalized_title = _normalize(title)
    if normalized_title == normalized_query:
        return 4
    if normalized_title.startswith(normalized_query):
        return 3
    if normalized_query in normalized_title:
        return 2
    if all(term in normalized_title for term in normalized_query.split()):
        return 1
    return 0
