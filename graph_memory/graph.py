"""In-memory directed property graph with provenance, validity tracking and JSON persistence."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

STATUS_ACTIVE = "active"  # believed true now
STATUS_SUPERSEDED = "superseded"  # was true, replaced by a newer fact
STATUS_HISTORICAL = "historical"  # stated by the user as already past
STATUS_INVALIDATED = "invalidated"  # rejected or retracted by the user
STATUSES = frozenset({STATUS_ACTIVE, STATUS_SUPERSEDED, STATUS_HISTORICAL, STATUS_INVALIDATED})

SCHEMA_VERSION = 1

# Invalidation spreads only along ownership edges ("Rome has_activity X"), and never into these
# types: constraints do not expire, and events/expenses are records of things that happened.
_CASCADE_PREFIX = "has_"
_CASCADE_PROTECTED = frozenset({"constraint", "event", "expense", "person"})


class GraphIntegrityError(ValueError):
    """Raised when a serialized graph is malformed or internally inconsistent."""


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


@dataclass
class Node:
    id: str
    type: str
    name: str
    status: str = STATUS_ACTIVE
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    data: Dict[str, Any] = field(default_factory=dict)
    # Monotonic counters: wall-clock timestamps can tie, these cannot.
    seq: int = 0
    updated_seq: int = 0
    # Provenance: indices of the conversation turns that stated this fact.
    sources: List[int] = field(default_factory=list)
    status_reason: Optional[str] = None
    superseded_by: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self.status == STATUS_ACTIVE


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str
    dst: str


@dataclass
class EdgeInfo:
    """Mutable state of an edge, kept apart so that ``Edge`` stays hashable."""

    status: str = STATUS_ACTIVE
    seq: int = 0
    sources: List[int] = field(default_factory=list)


class KnowledgeGraph:
    """Directed property graph.

    Nodes are addressed by UUID. A ``(type, normalised name)`` index gives O(1) upserts, a
    per-type index keeps ``query`` proportional to the number of nodes of that type, and
    adjacency lists in both directions give neighbour access proportional to node degree.
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.edges_out: Dict[str, List[Edge]] = {}
        self.edges_in: Dict[str, List[Edge]] = {}
        self.edge_info: Dict[Edge, EdgeInfo] = {}
        self._index: Dict[Tuple[str, str], str] = {}
        self._by_type: Dict[str, Dict[str, None]] = {}
        self._seq = 0
        self.warnings: List[str] = []
        # Set by the ingestion layer so that new facts record where they came from.
        self.current_turn: Optional[int] = None

    # ---- nodes ----
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _touch(self, node: Node) -> None:
        node.updated_at = time.time()
        node.updated_seq = self._next_seq()

    def _record_source(self, sources: List[int]) -> None:
        if self.current_turn is not None and self.current_turn not in sources:
            sources.append(self.current_turn)

    def get(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def find_by_type_name(self, type_: str, name: str) -> Optional[Node]:
        nid = self._index.get((type_, _norm(name)))
        return self.nodes.get(nid) if nid else None

    def upsert(
        self,
        type_: str,
        name: str,
        *,
        status: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
        unique: bool = True,
    ) -> Node:
        """Insert a node, or update the existing node with the same type and name.

        ``unique=False`` always inserts, for record-like nodes such as expenses. An update leaves
        the status unchanged unless ``status`` is given.
        """
        if status is not None and status not in STATUSES:
            raise ValueError(f"Unknown status: {status!r}")
        key = (type_, _norm(name))
        existing = self._index.get(key) if unique else None
        if existing is not None:
            node = self.nodes[existing]
            if status is not None and status != node.status:
                self.set_status(node, status)
        else:
            node = Node(id=uuid.uuid4().hex, type=type_, name=" ".join(name.split()))
            node.status = status or STATUS_ACTIVE
            node.seq = self._next_seq()
            self.nodes[node.id] = node
            self._by_type.setdefault(type_, {})[node.id] = None
            if unique:
                self._index[key] = node.id
        if data:
            node.data.update(data)
        self._touch(node)
        self._record_source(node.sources)
        return node

    def set_status(
        self,
        node: Node,
        status: str,
        *,
        reason: Optional[str] = None,
        superseded_by: Optional[Node] = None,
    ) -> None:
        """Change validity while keeping the node, so the previous belief stays inspectable."""
        if status not in STATUSES:
            raise ValueError(f"Unknown status: {status!r}")
        node.status = status
        node.status_reason = reason
        node.superseded_by = superseded_by.id if superseded_by else None
        self._touch(node)

    def query(
        self, type_: str, *, status: Optional[str] = None, name: Optional[str] = None
    ) -> List[Node]:
        """Return nodes of a type in a stable order (name, then age)."""
        wanted = _norm(name) if name is not None else None
        out = [
            n
            for n in (self.nodes[i] for i in self._by_type.get(type_, ()))
            if (status is None or n.status == status) and (wanted is None or _norm(n.name) == wanted)
        ]
        out.sort(key=lambda n: (_norm(n.name), n.seq))
        return out

    def iter_type(self, type_: str, *, status: Optional[str] = None) -> Iterator[Node]:
        """Like ``query`` but unsorted, for callers that do not depend on order."""
        for nid in self._by_type.get(type_, ()):
            node = self.nodes[nid]
            if status is None or node.status == status:
                yield node

    def remove_node(self, node_id: str) -> None:
        """Permanently delete a node and every edge that touches it.

        Prefer ``set_status`` for outdated facts; use this when data must actually be erased.
        """
        node = self.nodes.pop(node_id)
        for e in [*self.edges_out.get(node_id, []), *self.edges_in.get(node_id, [])]:
            self.remove_edge(e)
        self.edges_out.pop(node_id, None)
        self.edges_in.pop(node_id, None)
        self._by_type[node.type].pop(node_id, None)
        key = (node.type, _norm(node.name))
        if self._index.get(key) == node_id:
            del self._index[key]
        for other in self.nodes.values():
            if other.superseded_by == node_id:
                other.superseded_by = None

    # ---- edges ----
    def add_edge(
        self,
        src_id: str,
        rel: str,
        dst_id: str,
        *,
        status: str = STATUS_ACTIVE,
        exclusive: bool = False,
    ) -> Edge:
        """Add a directed edge; adding the same edge twice only refreshes it.

        With ``exclusive=True`` other active ``rel`` edges leaving ``src_id`` become superseded,
        which models relations that hold for one target at a time, such as ``works_at``.
        """
        if src_id not in self.nodes or dst_id not in self.nodes:
            raise KeyError("Both endpoints must exist before adding an edge")
        if status not in STATUSES:
            raise ValueError(f"Unknown status: {status!r}")
        e = Edge(src=src_id, rel=rel, dst=dst_id)
        info = self.edge_info.get(e)
        if info is None:
            info = self.edge_info[e] = EdgeInfo()
            self.edges_out.setdefault(src_id, []).append(e)
            self.edges_in.setdefault(dst_id, []).append(e)
        info.status = status
        info.seq = self._next_seq()
        self._record_source(info.sources)
        if exclusive and status == STATUS_ACTIVE:
            for other in self.edges_out[src_id]:
                if other.rel == rel and other != e and self.edge_info[other].status == STATUS_ACTIVE:
                    self.edge_info[other].status = STATUS_SUPERSEDED
        return e

    def remove_edge(self, edge: Edge) -> None:
        if self.edge_info.pop(edge, None) is None:
            return
        self.edges_out[edge.src].remove(edge)
        self.edges_in[edge.dst].remove(edge)

    def edges(
        self, *, rel: Optional[str] = None, status: Optional[str] = None
    ) -> Iterator[Tuple[Edge, EdgeInfo]]:
        for e, info in self.edge_info.items():
            if (rel is None or e.rel == rel) and (status is None or info.status == status):
                yield e, info

    def out_neighbors(self, src_id: str, rel: Optional[str] = None) -> Iterable[str]:
        """Targets of active edges leaving ``src_id``."""
        for e in self.edges_out.get(src_id, []):
            if (rel is None or e.rel == rel) and self.edge_info[e].status == STATUS_ACTIVE:
                yield e.dst

    # ---- invalidation ----
    def find_named(self, name: str) -> List[Node]:
        """All nodes whose name or ``value`` attribute equals ``name`` (linear scan)."""
        wanted = _norm(name)
        return [
            n
            for n in self.nodes.values()
            if _norm(n.name) == wanted or _norm(str(n.data.get("value", ""))) == wanted
        ]

    def invalidate_subtree(
        self, *, entity_name: str, root_type: str = "city", reason: Optional[str] = None
    ) -> int:
        """Invalidate a node and what it owns; return how many nodes changed.

        The root is looked up by ``root_type`` first and then by name among unprotected nodes. If
        nothing matches and ``root_type`` is ``city``, the name is still stored as rejected, so an
        agent does not suggest it later.
        """
        root = self.find_by_type_name(root_type, entity_name)
        if root is None:
            candidates = [n for n in self.find_named(entity_name) if n.type not in _CASCADE_PROTECTED]
            root = candidates[0] if candidates else None
        if root is None:
            if root_type != "city":
                return 0
            node = self.upsert("city", entity_name, status=STATUS_INVALIDATED)
            node.status_reason = reason
            return 1

        stack, seen, changed = [root.id], set(), 0
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            node = self.nodes[nid]
            if node.type in _CASCADE_PROTECTED:
                continue
            if node.status != STATUS_INVALIDATED:
                self.set_status(node, STATUS_INVALIDATED, reason=reason)
                changed += 1
            stack.extend(
                e.dst for e in self.edges_out.get(nid, []) if e.rel.startswith(_CASCADE_PREFIX)
            )
        return changed

    def invalidate_all(self, *, type_: str) -> int:
        nodes = self.query(type_, status=STATUS_ACTIVE)
        for node in nodes:
            self.set_status(node, STATUS_INVALIDATED)
        return len(nodes)

    # ---- budget ----
    def _active_budget(self) -> Optional[Node]:
        budgets = [
            n
            for n in self.iter_type("constraint", status=STATUS_ACTIVE)
            if n.data.get("kind") == "budget_total"
        ]
        return max(budgets, key=lambda n: n.updated_seq, default=None)

    def set_budget_total(self, total: float, *, currency: Optional[str] = None) -> Node:
        """Set the current budget; a previous, different budget is kept as superseded."""
        total = int(total) if float(total).is_integer() else float(total)
        data: Dict[str, Any] = {"kind": "budget_total", "total": total, "value": total}
        if currency:
            data["currency"] = currency
        node = self.upsert("constraint", f"budget_total:{total}", status=STATUS_ACTIVE, data=data)
        for other in list(self.iter_type("constraint", status=STATUS_ACTIVE)):
            if other.data.get("kind") == "budget_total" and other.id != node.id:
                self.set_status(other, STATUS_SUPERSEDED, superseded_by=node)
        return node

    def add_expense(
        self,
        *,
        amount: float,
        description: str,
        city: Optional[str] = None,
        raw_text: Optional[str] = None,
    ) -> Node:
        node = self.upsert(
            "expense",
            name=description or f"expense:{amount}",
            data={"amount": float(amount), "description": description, "raw_text": raw_text},
            unique=False,
        )
        if city:
            city_node = self.upsert("city", city)
            self.add_edge(city_node.id, "has_expense", node.id)
            self.add_edge(node.id, "for_city", city_node.id)
        return node

    def compute_budget_state(self) -> Dict[str, Any]:
        """Derive total, spent and remaining from the active budget and expense nodes."""
        budget = self._active_budget()
        total = budget.data.get("total", 0) if budget else 0
        spent = sum(
            float(e.data["amount"])
            for e in self.iter_type("expense", status=STATUS_ACTIVE)
            if isinstance(e.data.get("amount"), (int, float))
        )
        return {"total": total, "spent": spent, "remaining": float(total) - spent}

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    # ---- integrity and persistence ----
    def validate(self) -> List[str]:
        """Return a list of integrity problems; an empty list means the graph is consistent."""
        problems: List[str] = []
        for nid, node in self.nodes.items():
            if node.id != nid:
                problems.append(f"node {nid} is stored under a different id")
            if node.status not in STATUSES:
                problems.append(f"node {nid} has unknown status {node.status!r}")
            if nid not in self._by_type.get(node.type, {}):
                problems.append(f"node {nid} is missing from the type index")
            if node.superseded_by is not None and node.superseded_by not in self.nodes:
                problems.append(f"node {nid} is superseded by a missing node")
        for (type_, name), nid in self._index.items():
            indexed = self.nodes.get(nid)
            if indexed is None or (indexed.type, _norm(indexed.name)) != (type_, name):
                problems.append(f"index entry {type_}:{name} is stale")
        for label, adjacency in (("out", self.edges_out), ("in", self.edges_in)):
            listed = [e for edges in adjacency.values() for e in edges]
            if len(listed) != len(set(listed)):
                problems.append(f"duplicate edges in the {label} adjacency lists")
            if set(listed) != set(self.edge_info):
                problems.append(f"{label} adjacency lists disagree with the edge set")
        for e, info in self.edge_info.items():
            if e.src not in self.nodes or e.dst not in self.nodes:
                problems.append(f"dangling edge {e.src} -[{e.rel}]-> {e.dst}")
            if info.status not in STATUSES:
                problems.append(f"edge {e.rel} has unknown status {info.status!r}")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot."""
        return {
            "schema_version": SCHEMA_VERSION,
            "seq": self._seq,
            "nodes": [
                {**asdict(n), "indexed": self._index.get((n.type, _norm(n.name))) == n.id}
                for n in self.nodes.values()
            ],
            "edges": [{**asdict(e), **asdict(info)} for e, info in self.edge_info.items()],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KnowledgeGraph":
        """Rebuild a graph from ``to_dict`` output, rejecting inconsistent input."""
        if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
            raise GraphIntegrityError("Unsupported or missing schema_version")
        g = cls()
        try:
            for item in raw["nodes"]:
                item = dict(item)
                indexed = item.pop("indexed")
                node = Node(**item)
                if node.id in g.nodes:
                    raise GraphIntegrityError(f"Duplicate node id {node.id}")
                g.nodes[node.id] = node
                g._by_type.setdefault(node.type, {})[node.id] = None
                if indexed:
                    g._index[(node.type, _norm(node.name))] = node.id
            for item in raw["edges"]:
                e = Edge(item["src"], item["rel"], item["dst"])
                if e in g.edge_info:
                    raise GraphIntegrityError("Duplicate edge")
                g.edge_info[e] = EdgeInfo(item["status"], item["seq"], list(item["sources"]))
                g.edges_out.setdefault(e.src, []).append(e)
                g.edges_in.setdefault(e.dst, []).append(e)
            g._seq = int(raw["seq"])
            g.warnings = [str(w) for w in raw.get("warnings", [])]
        except (KeyError, TypeError, ValueError, AttributeError) as err:
            if isinstance(err, GraphIntegrityError):
                raise
            raise GraphIntegrityError(f"Malformed graph data: {err}") from err
        problems = g.validate()
        if problems:
            raise GraphIntegrityError("; ".join(problems[:5]))
        return g

    def save(self, path: Union[str, Path]) -> None:
        """Write the graph as plain JSON. The file holds user data in clear text."""
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "KnowledgeGraph":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise GraphIntegrityError(f"Not a JSON file: {e}") from e
        return cls.from_dict(raw)
