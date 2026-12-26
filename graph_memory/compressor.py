"""Turn the knowledge graph into a compact ACTIVE MEMORY block within a token budget.

1. ``collect_items`` reads the graph into independent ``MemoryItem`` objects.
2. Items are ordered by explicit tiers (see ``Tier``), then query relevance, then recency.
3. Whole items are added in that order while they fit. An item is never cut in half.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from .graph import (
    STATUS_ACTIVE,
    STATUS_HISTORICAL,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    KnowledgeGraph,
    Node,
)
from .policy import HEALTH_KINDS
from .retrieval import RetrievedMemory, relevance
from .tokenizers import DEFAULT_COUNTER, TokenCounter

Style = Literal["dense", "verbose"]


class Tier(IntEnum):
    """Which memories go first when space is short. The order is by cost of forgetting."""

    SAFETY = 0  # allergies, intolerances, diet: omission can cause harm
    CONSTRAINT = 1  # hard limits and the budget: omission makes answers wrong
    COMMITMENT = 2  # identity, employer, goals, deadlines, events
    CONTEXT = 3  # strong preferences, people, places, relations
    DETAIL = 4  # mild preferences, items, rejected options
    BACKGROUND = 5  # single expenses, activity counts, history


@dataclass(frozen=True)
class MemoryItem:
    section: str
    key: str  # items with the same section and key share a line; "" for keyless sections
    text: str
    tier: Tier
    seq: int  # recency
    node_ids: Tuple[str, ...] = ()
    sources: Tuple[int, ...] = ()


@dataclass(frozen=True)
class CompressedContext:
    """The rendered memory block and what was left out of it."""

    text: str
    tokens: int
    max_tokens: Optional[int]
    included: Tuple[MemoryItem, ...]
    omitted: Tuple[MemoryItem, ...]

    @property
    def omitted_critical(self) -> Tuple[MemoryItem, ...]:
        """Health and hard-constraint items that did not fit. Raise the budget if non-empty."""
        return tuple(i for i in self.omitted if i.tier <= Tier.CONSTRAINT)


# Section order in the output. Sections in _INLINE render on one line, others as bullets.
_SECTIONS = [
    "USER PROFILE", "CONSTRAINTS", "BUDGET", "USER PREFERENCES", "DEADLINES", "EVENTS", "CITIES",
    "PLACES", "PEOPLE", "RELATIONS", "ITEMS", "REJECTED", "SPENT", "ACTIVITIES", "MISC", "HISTORY",
]  # fmt: skip
_INLINE = {"BUDGET": " ", "CITIES": ", ", "PLACES": ", ", "REJECTED": ", ", "ACTIVITIES": " ", "HISTORY": "; "}
_HISTORY_NOTE = "(no longer current)"
_VERBOSE_TITLES = {
    "REJECTED": "REJECTED (do not re-suggest)",
    "HISTORY": "HISTORY",
    "SPENT": "EXPENSES",
}
EMPTY_MEMORY = "(no memories stored yet)"

# Only the most recent outdated facts are worth context tokens; the graph keeps all of them.
_MAX_HISTORY = 5
_MAX_TEXT = 200

_KNOWN_TYPES = {
    "constraint", "city", "place", "person", "item", "event", "expense", "activity", "profile", "fact",
}  # fmt: skip
_STRUCTURAL_RELS = {"in_city", "for_city"}


def _text(value: Any) -> str:
    """Flatten a stored value to one line, so it cannot forge headers or extra bullets."""
    s = str(value)
    if not s.isprintable():
        s = re.sub(r"[\x00-\x1f\x7f]", " ", s)
    s = " ".join(s.split())
    return s if len(s) <= _MAX_TEXT else s[: _MAX_TEXT - 1] + "…"


def _money(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.2f}"


def _kind_value(n: Node) -> Tuple[str, str]:
    kind, value = n.data.get("kind"), n.data.get("value")
    if ":" in n.name and (not kind or value is None):
        head, tail = n.name.split(":", 1)
        kind, value = kind or head.strip().lower(), tail.strip() if value is None else value
    return _text(kind or "other"), _text(value if value not in (None, "") else n.name)


def _preference(n: Node) -> Tuple[str, str]:
    """Category and value; falls back to the "preference:<category>:<value>" naming scheme."""
    parts = n.name.split(":")
    category = n.data.get("category") or (parts[1] if len(parts) >= 3 else "general")
    return _text(category), _text(n.data.get("value") or parts[-1])


def _is_preference(n: Node) -> bool:
    return n.data.get("kind") == "preference" or n.name.lower().startswith("preference:")


def _annotate(n: Node, text: str) -> str:
    notes = [_text(n.data[k]) for k in ("owner", "certainty") if n.data.get(k)]
    return f"{text} ({', '.join(notes)})" if notes else text


def _item(section: str, key: str, text: str, tier: Tier, *nodes: Node) -> MemoryItem:
    return MemoryItem(
        section, key, text, tier,
        max((n.updated_seq for n in nodes), default=0),
        tuple(n.id for n in nodes),
        tuple(sorted({s for n in nodes for s in n.sources})),
    )  # fmt: skip


def _constraint_items(graph: KnowledgeGraph) -> Iterable[MemoryItem]:
    for n in graph.query("constraint", status=STATUS_ACTIVE):
        if n.data.get("kind") == "budget_total":
            continue
        if _is_preference(n):
            if n.data.get("owner"):
                continue  # rendered with the person it belongs to
            category, value = _preference(n)
            high = n.data.get("priority") == "high"
            if n.data.get("over"):
                value += f" (over {_text(n.data['over'])})"
            elif high:
                value += " (high)"
            yield _item("USER PREFERENCES", category, value, Tier.CONTEXT if high else Tier.DETAIL, n)
            continue
        kind, value = _kind_value(n)
        tier = Tier.SAFETY if kind in HEALTH_KINDS else Tier.CONTEXT if kind == "aversion" else Tier.CONSTRAINT
        yield _item("CONSTRAINTS", kind, _annotate(n, value), tier, n)


def _budget_items(graph: KnowledgeGraph) -> Iterable[MemoryItem]:
    expenses = graph.query("expense", status=STATUS_ACTIVE)
    budget = graph.compute_budget_state()
    if budget["total"] or budget["spent"]:
        node = graph._active_budget()
        nodes = ([node] if node else []) + expenses
        currency = f" {node.data['currency']}" if node and node.data.get("currency") else ""
        text = f"spent={_money(budget['spent'])}"
        if node:
            text = f"total={_money(budget['total'])}{currency} {text} rem={_money(budget['remaining'])}"
        yield _item("BUDGET", "", text, Tier.CONSTRAINT, *nodes)
    for e in expenses:
        if e.data.get("description") not in (None, "", "expense"):
            yield _item("SPENT", _text(e.data["description"]), _money(e.data["amount"]), Tier.BACKGROUND, e)


def _profile_items(graph: KnowledgeGraph) -> Iterable[MemoryItem]:
    for n in [*graph.query("profile", status=STATUS_ACTIVE), *graph.query("fact", status=STATUS_ACTIVE)]:
        kind, value = _kind_value(n)
        if kind == "deadline":
            yield _item("DEADLINES", _text(n.data.get("subject") or "deadline"), value, Tier.COMMITMENT, n)
        else:
            yield _item("USER PROFILE", kind, _annotate(n, value), Tier.COMMITMENT, n)


def _person_item(graph: KnowledgeGraph, person: Node, preferences: Sequence[Node]) -> MemoryItem:
    nodes, bits = [person], []
    for e in graph.edges_in.get(person.id, []):
        from_user = graph.nodes[e.src].name.lower() == "user" and graph.edge_info[e].status == STATUS_ACTIVE
        if from_user and e.rel != person.name:  # an unnamed "wife" is stored as wife -> wife
            bits.append(_text(e.rel))
    for e in graph.edges_out.get(person.id, []):
        target = graph.nodes[e.dst]
        if graph.edge_info[e].status == STATUS_ACTIVE and target.is_active:
            bits.append(f"{_text(e.rel)}={_text(target.name)}")
            nodes.append(target)
    if preferences:
        bits.append("likes=" + ", ".join(":".join(_preference(c)) for c in preferences))
        nodes.extend(preferences)
    job = person.data.get("occupation") or person.data.get("role")
    label = _text(person.name) + (f"({_text(job)})" if job else "")
    return _item("PEOPLE", "", " ".join([label, *bits]), Tier.CONTEXT, *nodes)


def _relation_items(graph: KnowledgeGraph) -> Iterable[MemoryItem]:
    """Edges between entities. Edges leaving another person are rendered under PEOPLE."""
    for e, _ in graph.edges(status=STATUS_ACTIVE):
        src, dst = graph.nodes[e.src], graph.nodes[e.dst]
        if e.rel in _STRUCTURAL_RELS or e.rel.startswith("has_") or not (src.is_active and dst.is_active):
            continue
        if src.type == "person" and src.name.lower() == "user":
            if dst.type != "person":
                yield _item("USER PROFILE", _text(e.rel), _text(dst.name), Tier.COMMITMENT, dst)
        elif src.type != "person":
            yield _item("RELATIONS", f"{_text(src.name)} {_text(e.rel)}", _text(dst.name), Tier.CONTEXT, src, dst)


def _entity_items(graph: KnowledgeGraph) -> Iterable[MemoryItem]:
    for c in graph.query("city", status=STATUS_ACTIVE):
        nights = c.data.get("nights")
        yield _item("CITIES", "", f"{_text(c.name)}({nights}n)" if isinstance(nights, int) else _text(c.name),
                    Tier.CONTEXT, c)
    for p in graph.query("place", status=STATUS_ACTIVE):
        if p.data.get("role") not in {"current", "target"}:  # those already appear in the profile
            yield _item("PLACES", "", _text(p.name), Tier.CONTEXT, p)
    likes: Dict[str, List[Node]] = {}
    for c in graph.query("constraint", status=STATUS_ACTIVE):
        if _is_preference(c) and c.data.get("owner"):
            likes.setdefault(str(c.data["owner"]).casefold(), []).append(c)
    for p in graph.query("person", status=STATUS_ACTIVE):
        if p.name.lower() != "user":
            yield _person_item(graph, p, likes.get(p.name.casefold(), []))
    for i in graph.query("item", status=STATUS_ACTIVE):
        bits = [_text(i.name)]
        if i.data.get("status"):
            bits.append(f"status={_text(i.data['status'])}")
        if isinstance(i.data.get("properties"), list) and i.data["properties"]:
            bits.append("props=" + ",".join(_text(p) for p in i.data["properties"]))
        yield _item("ITEMS", "", " ".join(bits), Tier.DETAIL, i)
    for e in graph.query("event", status=STATUS_ACTIVE):
        fields = [e.data.get(k) for k in ("kind", "city", "day", "time")]
        text = ":".join(_text(f) if f else "?" for f in fields) if any(fields) else _text(e.name)
        yield _item("EVENTS", "", text, Tier.COMMITMENT, e)
    for type_ in ("city", "place"):
        for n in graph.query(type_, status=STATUS_INVALIDATED):
            yield _item("REJECTED", "", _text(n.name), Tier.DETAIL, n)
    activities = graph.query("activity", status=STATUS_ACTIVE)
    if activities:
        yield _item("ACTIVITIES", "", f"count={len(activities)}", Tier.BACKGROUND, *activities)
    for n in graph.nodes.values():
        linked = graph.edges_out.get(n.id) or graph.edges_in.get(n.id)
        if n.is_active and n.type not in _KNOWN_TYPES and not linked:
            yield _item("MISC", _text(n.type), _text(n.name), Tier.DETAIL, n)


def _history_items(graph: KnowledgeGraph) -> List[MemoryItem]:
    out = []
    for type_ in ("constraint", "fact", "profile"):
        for n in graph.query(type_):
            if n.status not in {STATUS_SUPERSEDED, STATUS_HISTORICAL}:
                continue
            newer = graph.nodes.get(n.superseded_by or "")
            if newer and newer.data.get("value") == n.data.get("value"):
                continue  # like/dislike flip: the current statement already implies the old one
            if _is_preference(n):
                label, value = "liked", _preference(n)[1]
            else:
                label, value = _kind_value(n)
                label = {"budget_total": "budget", "deadline": f"{n.data.get('subject')} deadline"}.get(label, label)
            out.append(_item("HISTORY", "", f"{label}={_annotate(n, value)}", Tier.BACKGROUND, n))
    for e, info in graph.edges():
        if info.status in {STATUS_SUPERSEDED, STATUS_HISTORICAL}:
            src, dst = graph.nodes[e.src], graph.nodes[e.dst]
            who = "" if src.name.lower() == "user" else f"{_text(src.name)} "
            out.append(MemoryItem("HISTORY", "", f"{who}{_text(e.rel)}={_text(dst.name)}", Tier.BACKGROUND,
                                  info.seq, (src.id, dst.id), tuple(info.sources)))
    out.sort(key=lambda i: -i.seq)
    return out[:_MAX_HISTORY]


def collect_items(graph: KnowledgeGraph) -> List[MemoryItem]:
    """Read every memory that may be shown, without any token limit."""
    return [
        *_profile_items(graph),
        *_relation_items(graph),
        *_constraint_items(graph),
        *_budget_items(graph),
        *_entity_items(graph),
        *_history_items(graph),
    ]


def _render_section(section: str, items: Sequence[MemoryItem], *, verbose: bool = False) -> str:
    header = _VERBOSE_TITLES.get(section, section) if verbose else section
    if section == "HISTORY":
        header = f"{header} {_HISTORY_NOTE}"
    if section in _INLINE and not verbose:
        return f"{header} {_INLINE[section].join(i.text for i in items)}"
    grouped: Dict[str, List[MemoryItem]] = {}
    for n, i in enumerate(items):
        grouped.setdefault(i.key or f"\0{n}", []).append(i)
    lines = [f"{header}:" if verbose else header]
    for key, group in grouped.items():
        label = "" if key.startswith("\0") else f"{key}: " if verbose else f"{key}="
        line = f"- {label}{', '.join(i.text for i in group)}"
        turns = sorted({s for i in group for s in i.sources})
        if verbose and turns:
            line += f"  [turns {', '.join(map(str, turns))}]"
        lines.append(line)
    return "\n".join(lines)


def _render(items: Iterable[MemoryItem], *, verbose: bool = False) -> str:
    by_section: Dict[str, List[MemoryItem]] = {}
    for i in items:
        by_section.setdefault(i.section, []).append(i)
    return "\n".join(
        _render_section(s, by_section[s], verbose=verbose) for s in _SECTIONS if s in by_section
    )


def compress(
    graph: KnowledgeGraph,
    *,
    max_tokens: Optional[int] = None,
    query: Optional[str] = None,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> CompressedContext:
    """Build the memory block.

    ``max_tokens`` is a hard limit according to ``counter``. With ``query``, items relevant to it
    move ahead of everything except the safety tier.
    """
    if max_tokens is not None and max_tokens < 0:
        raise ValueError("max_tokens must not be negative")
    items = collect_items(graph)
    if not items:
        text = EMPTY_MEMORY if max_tokens is None or counter.count(EMPTY_MEMORY) <= max_tokens else ""
        return CompressedContext(text, counter.count(text), max_tokens, (), ())
    if max_tokens is None:
        text = _render(items)
        return CompressedContext(text, counter.count(text), None, tuple(items), ())

    scores = relevance(items, query, graph) if query else [0.0] * len(items)

    def rank(i: int) -> tuple:
        item, score = items[i], scores[i]
        group = 0 if item.tier == Tier.SAFETY else 1 if score > 0 else 2
        return (group, -score, item.tier, -item.seq)

    chosen: List[int] = []
    sections: Dict[str, List[int]] = {}
    cost: Dict[str, int] = {}
    total = 0
    for i in sorted(range(len(items)), key=rank):
        if counter.count(items[i].text) - 1 > max_tokens - total:
            continue  # cannot fit (a tokenizer may merge one token with its neighbour)
        section = items[i].section
        # Original item order inside a section keeps output stable as the budget changes.
        trial = sorted([*sections.get(section, []), i])
        new_cost = counter.count("\n" + _render_section(section, [items[j] for j in trial]))
        if total - cost.get(section, 0) + new_cost <= max_tokens:
            total += new_cost - cost.get(section, 0)
            sections[section], cost[section] = trial, new_cost
            chosen.append(i)
    # Per-section counts are only approximately additive for BPE tokenizers, so check the result.
    text = _render(items[i] for i in sorted(chosen))
    while chosen and counter.count(text) > max_tokens:
        chosen.pop()
        text = _render(items[i] for i in sorted(chosen))
    kept = set(chosen)
    return CompressedContext(
        text,
        counter.count(text),
        max_tokens,
        tuple(items[i] for i in sorted(kept)),
        tuple(items[i] for i in range(len(items)) if i not in kept),
    )


def build_compressed_context(
    graph: KnowledgeGraph,
    *,
    style: Style = "dense",
    max_tokens: Optional[int] = None,
    query: Optional[str] = None,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> str:
    """Return the memory as text.

    ``dense`` is meant for prompts and honours ``max_tokens``. ``verbose`` is meant for people: it
    adds source turns and warnings, and always shows everything.
    """
    if style == "dense":
        return compress(graph, max_tokens=max_tokens, query=query, counter=counter).text
    if style != "verbose":
        raise ValueError(f"Unknown style: {style!r}")
    lines = ["=== ACTIVE MEMORY ===", _render(collect_items(graph), verbose=True) or EMPTY_MEMORY]
    if graph.warnings:
        lines += ["WARNINGS:", *(f"- {_text(w)}" for w in graph.warnings[-3:])]
    lines.append("=== END ACTIVE MEMORY ===")
    return "\n".join(lines)


def retrieve(graph: KnowledgeGraph, query: str, *, k: int = 5) -> List[RetrievedMemory]:
    """Return up to ``k`` memories relevant to ``query``, best first. No match returns ``[]``."""
    items = collect_items(graph)
    scored = zip(relevance(items, query, graph), items, strict=True)
    hits = [RetrievedMemory(item, score) for score, item in scored if score > 0]
    hits.sort(key=lambda h: (-h.score, h.item.tier, -h.item.seq))
    return hits[:k]
