"""Detect statements that retract, reject or replace something already in memory."""

from __future__ import annotations

import re
from typing import Optional

from .graph import (
    STATUS_ACTIVE,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    KnowledgeGraph,
    Node,
    _norm,
)
from .policy import HEALTH_KINDS
from .textutil import PRONOUNS, clause, clean, negated, sentences, split_values, take_name

_FORGET_RE = re.compile(r"\b(forget(?:\s+about)?|scratch|cancel)\s+(.+)", re.IGNORECASE)
_INSTEAD_RE = re.compile(
    r"\blet['’]?s\s+(?:do|go\s+to|visit)\s+(.+?)\s+instead\b(?:\s+of\s+(.+))?", re.IGNORECASE
)
_I_AM_NOT = r"\bI(?:['’]?m|\s+am)\s+(?:not|no\s+longer)\s+(?:actually\s+|really\s+)?"
_NOT_ALLERGIC_RE = re.compile(_I_AM_NOT + r"allergic\s+to\s+(.+)", re.IGNORECASE)
_NOT_DIET_RE = re.compile(
    _I_AM_NOT + r"(?:an?\s+)?(vegan|vegetarian|pescatarian|gluten[- ]free|diabetic|lactose\s+intolerant)\b",
    re.IGNORECASE,
)
_LEFT_JOB_RE = re.compile(
    r"\bI\s+(?:(?:no\s+longer|don['’]?t)\s+work\s+(?:at|for)|(?:left|quit)(?:\s+my\s+(?:job|role|position)\s+(?:at|with))?)\s+(.+)", re.IGNORECASE
)
_LEFT_HOME_RE = re.compile(r"\bI\s+(?:no\s+longer|don['’]?t)\s+live\s+in\s+(.+)", re.IGNORECASE)

# "instead" refers to something rejected in this turn or the previous exchange, if there is one.
_RECENT_TURNS = 2


def _reject(graph: KnowledgeGraph, name: str, reason: str) -> None:
    graph.invalidate_subtree(entity_name=name, root_type="city", reason=reason)
    city = graph.find_by_type_name("city", name)
    if city is not None:
        city.data["rejected_turn"] = graph.current_turn


def _handle_forget(graph: KnowledgeGraph, verb: str, raw: str) -> None:
    target = re.sub(r"^(?:the|my|our)\s+", "", clause(raw), flags=re.IGNORECASE)
    target = clean(re.sub(r"\s+(?:entirely|completely|altogether|trip|plan|idea|part)$", "", target))
    if not target or target.split()[0].lower() in PRONOUNS | {"to"}:
        return
    for name in split_values(target):
        known = graph.find_named(name)
        for node in known:
            if node.type == "constraint" and node.data.get("kind") not in HEALTH_KINDS:
                graph.set_status(node, STATUS_INVALIDATED, reason=verb)
        if any(n.type != "constraint" for n in known):
            _reject(graph, name, verb)
        elif not known and verb.startswith(("forget", "scratch")) and take_name(name) == name:
            # An unknown proper name: remember the rejection so it is not suggested later.
            _reject(graph, name, verb)


def _handle_instead(graph: KnowledgeGraph, raw_new: str, raw_old: Optional[str]) -> None:
    new = take_name(raw_new)
    if not new:
        known = graph.find_by_type_name("city", clean(raw_new))
        if known is None:
            return  # "let's do pizza instead" must not cancel a trip
        new = known.name
    active = [c for c in graph.query("city", status=STATUS_ACTIVE) if _norm(c.name) != _norm(new)]
    if raw_old:
        old = _norm(clause(raw_old))
        dropped = [c for c in active if _norm(c.name) == old]
    elif any(_recently_rejected(graph, c) for c in graph.query("city", status=STATUS_INVALIDATED)):
        dropped = []  # the replacement is for the city that was just rejected
    else:
        dropped = active
    for c in dropped:
        _reject(graph, c.name, f"replaced by {new}")
    graph.upsert("city", new, status=STATUS_ACTIVE)


def _recently_rejected(graph: KnowledgeGraph, city: Node) -> bool:
    turn = city.data.get("rejected_turn")
    if turn is None or graph.current_turn is None:
        return False
    return graph.current_turn - turn <= _RECENT_TURNS


def _retract(graph: KnowledgeGraph, kinds: set[str], value: str) -> None:
    """Invalidate the user's own active constraints of the given kinds with this value."""
    for node in graph.query("constraint", status=STATUS_ACTIVE):
        d = node.data
        values = {_norm(str(d.get("value", ""))), _norm(str(d.get("derived_from", "")))}
        if d.get("kind") in kinds and not d.get("owner") and _norm(value) in values:
            graph.set_status(node, STATUS_INVALIDATED, reason="retracted by user")


def check_invalidation(turn_text: str, graph: KnowledgeGraph) -> None:
    """Apply retractions in ``turn_text``. Run this before ``extract_entities``."""
    for s in sentences(turn_text):
        m = _FORGET_RE.search(s)
        if m and not negated(s[: m.start()]):
            _handle_forget(graph, m.group(1).lower(), m.group(2))
        m = _INSTEAD_RE.search(s)
        if m:
            _handle_instead(graph, m.group(1), m.group(2))
        m = _NOT_ALLERGIC_RE.search(s)
        if m:
            for value in split_values(clause(m.group(1))):
                _retract(graph, {"allergy"}, value)
        m = _NOT_DIET_RE.search(s)
        if m:
            value = re.sub(r"intolerant$", "intolerance", m.group(1).lower())
            _retract(graph, {"diet", "intolerance", "dietary_avoid"}, value)
        m = _LEFT_JOB_RE.search(s)
        if m:
            user = graph.find_by_type_name("person", "user")
            org = graph.find_by_type_name("organization", take_name(m.group(1)) or clause(m.group(1)))
            if user and org:
                for e in graph.edges_out.get(user.id, []):
                    if e.rel == "works_at" and e.dst == org.id:
                        graph.edge_info[e].status = STATUS_SUPERSEDED
        m = _LEFT_HOME_RE.search(s)
        if m:
            place = take_name(m.group(1)) or clause(m.group(1))
            for node in graph.query("fact", status=STATUS_ACTIVE, name=f"location:{place}"):
                graph.set_status(node, STATUS_SUPERSEDED, reason="moved away")
            for node in graph.query("place", status=STATUS_ACTIVE, name=place):
                if node.data.get("role") == "current":
                    graph.set_status(node, STATUS_SUPERSEDED, reason="moved away")
