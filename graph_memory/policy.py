"""Rules for when a new fact replaces, conflicts with, or sits next to an existing one."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .graph import (
    STATUS_ACTIVE,
    STATUS_HISTORICAL,
    STATUS_SUPERSEDED,
    KnowledgeGraph,
    Node,
    _norm,
)

# Kinds that hold one value at a time. Everything else accumulates (allergies, projects, ...).
# "deadline" is single-valued per subject.
SINGLE_VALUED_KINDS = frozenset(
    {
        "name",
        "job_title",
        "location",
        "target_place",
        "max_activities",
        "trip_days",
        "support_wait_days",
        "deadline",
    }
)

# Relations that hold for one target at a time.
EXCLUSIVE_RELATIONS = frozenset({"works_at"})

HEALTH_KINDS = frozenset({"allergy", "intolerance", "dietary_avoid", "diet"})


def _slot(node: Node) -> tuple:
    d = node.data
    return (d.get("kind"), _norm(str(d.get("subject") or "")), _norm(str(d.get("owner") or "")))


def assert_value(
    graph: KnowledgeGraph,
    type_: str,
    kind: str,
    value: str,
    *,
    subject: Optional[str] = None,
    owner: Optional[str] = None,
    status: str = STATUS_ACTIVE,
    **attrs: Any,
) -> Optional[Node]:
    """Store ``kind=value`` and supersede the previous value if ``kind`` is single-valued.

    ``subject`` separates slots of the same kind (which deadline) and ``owner`` names the person
    a fact is about when that is not the user. Returns ``None`` for an empty value.
    """
    value = " ".join(str(value).split()).strip(" .,!?:;")
    if not value:
        return None
    data: Dict[str, Any] = {"kind": kind, "value": value, **attrs}
    name = f"{kind}:{value}"
    if subject:
        data["subject"] = subject
        name = f"{kind}:{subject}:{value}"
    if owner:
        data["owner"] = owner
        name = f"{kind}:{owner}:{value}"
    existing = graph.find_by_type_name(type_, name)
    if status == STATUS_HISTORICAL and existing is not None and existing.is_active:
        graph.set_status(existing, STATUS_HISTORICAL)
        return existing
    node = graph.upsert(type_, name, status=status, data=data)
    if "certainty" not in attrs:
        node.data.pop("certainty", None)  # restated without hedging
    if status == STATUS_ACTIVE and kind in SINGLE_VALUED_KINDS:
        for other in list(graph.iter_type(type_, status=STATUS_ACTIVE)):
            if other.id != node.id and _slot(other) == _slot(node):
                graph.set_status(other, STATUS_SUPERSEDED, superseded_by=node)
    return node


def reversed_comparison(graph: KnowledgeGraph, value: str) -> Optional[str]:
    """What the user preferred over ``value`` until now, or ``None``."""
    for node in graph.iter_type("constraint", status=STATUS_ACTIVE):
        d = node.data
        if d.get("kind") == "preference" and not d.get("owner") and _norm(str(d.get("over") or "")) == _norm(value):
            return str(d["value"])
    return None


def set_preference(
    graph: KnowledgeGraph,
    category: str,
    value: str,
    *,
    owner: Optional[str] = None,
    priority: str = "low",
    over: Optional[str] = None,
    status: str = STATUS_ACTIVE,
) -> Optional[Node]:
    """Record a like. An active dislike of the same thing by the same person is superseded.

    ``over`` names the less preferred option. An earlier comparison the other way round is demoted
    to a plain like, so the memory never holds "tea over coffee" and "coffee over tea" together.
    """
    category = category.strip().lower() or "general"
    value = " ".join(value.split()).strip(" .,!?:;").lower()
    if not value:
        return None
    data: Dict[str, Any] = {
        "kind": "preference",
        "category": category,
        "value": value,
        "priority": priority,
    }
    if owner:
        data["owner"] = owner
    if over:
        data["over"] = over
        for other in graph.iter_type("constraint", status=STATUS_ACTIVE):
            d = other.data
            if (
                d.get("kind") == "preference"
                and _norm(str(d.get("owner") or "")) == _norm(owner or "")
                and _norm(str(d.get("value", ""))) == _norm(over)
                and _norm(str(d.get("over") or "")) == _norm(value)
            ):
                del d["over"]
                d["priority"] = "low"
    parts = ["preference", owner, category, value] if owner else ["preference", category, value]
    node = graph.upsert("constraint", ":".join(p for p in parts if p), status=status, data=data)
    opposite = graph.find_by_type_name("constraint", ":".join(p for p in ("aversion", owner, value) if p))
    if status == STATUS_ACTIVE and opposite is not None and opposite.is_active:
        graph.set_status(opposite, STATUS_SUPERSEDED, superseded_by=node)
    return node


def set_aversion(graph: KnowledgeGraph, value: str, *, owner: Optional[str] = None) -> Optional[Node]:
    """Record a dislike. An active like of the same thing by the same person is superseded."""
    node = assert_value(graph, "constraint", "aversion", value, owner=owner)
    if node is not None:
        # The category of the earlier like is unknown here, so this has to scan.
        for other in list(graph.iter_type("constraint", status=STATUS_ACTIVE)):
            d = other.data
            if (
                d.get("kind") == "preference"
                and _norm(str(d.get("value", ""))) == _norm(value)
                and _norm(str(d.get("owner") or "")) == _norm(owner or "")
            ):
                graph.set_status(other, STATUS_SUPERSEDED, superseded_by=node)
    return node


def relate(
    graph: KnowledgeGraph,
    src: Node,
    rel: str,
    dst: Node,
    *,
    status: str = STATUS_ACTIVE,
) -> None:
    """Link two entities, superseding the previous target of an exclusive relation."""
    graph.add_edge(src.id, rel, dst.id, status=status, exclusive=rel in EXCLUSIVE_RELATIONS)
