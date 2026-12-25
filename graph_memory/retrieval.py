"""Lexical relevance of memory items to a query, with one hop of graph expansion."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Sequence

if TYPE_CHECKING:
    from .compressor import MemoryItem
    from .graph import KnowledgeGraph

_WORD_RE = re.compile(r"[^\W_]+")
_STOP = frozenset(
    "a an the is are was were be been do does did has have had to of in on at for with from by and or not "
    "i me my you your we our he she they it its this that what which who whom whose when where why how "
    "user should would could can will tell about any some much many now".split()
)

# Words people use when asking about a stored kind. Without them "Where do I live?" shares no
# word with "location=Oslo".
_ALIASES: Dict[str, str] = {
    "works_at": "work job employer company",
    "job_title": "work job role profession",
    "location": "live city home based reside",
    "allergy": "allergic eat food dinner lunch restaurant recipe cook meal",
    "intolerance": "intolerant eat food drink dinner lunch restaurant recipe meal",
    "dietary_avoid": "eat food diet dinner lunch restaurant recipe meal",
    "diet": "eat food dinner lunch restaurant recipe cook meal",
    "budget": "money cost price afford spend spent remaining left hotel",
    "deadline": "due date when deadline",
    "trip_days": "long trip duration",
    "max_activities": "activity schedule plan pace",
    "aversion": "dislike hate avoid",
    "completed_course": "course study finish",
    "works_with": "colleague team",
}

_NEIGHBOUR_BONUS = 0.5


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def terms(text: str) -> FrozenSet[str]:
    return frozenset(_stem(w) for w in _WORD_RE.findall(text.casefold()) if w not in _STOP)


@dataclass(frozen=True)
class RetrievedMemory:
    item: "MemoryItem"
    score: float


def relevance(items: Sequence["MemoryItem"], query: str, graph: "KnowledgeGraph") -> List[float]:
    """Score each item as the summed IDF of the query terms it contains.

    An item that matches nothing directly but whose node is adjacent to a node named in the
    query gets a small constant, so linked facts rank above unrelated ones.
    """
    wanted = terms(query)
    if not wanted:
        return [0.0] * len(items)
    docs = [terms(f"{i.section} {i.key} {i.text} {_ALIASES.get(i.key, '')}") for i in items]
    df = Counter(t for d in docs for t in d & wanted)
    idf = {t: math.log(1 + len(items) / n) for t, n in df.items()}
    scores = [sum(idf[t] for t in d & wanted) for d in docs]

    near: set[str] = set()
    for node in graph.nodes.values():
        name = terms(node.name)
        if name and name <= wanted:
            near.update(e.dst for e in graph.edges_out.get(node.id, []))
            near.update(e.src for e in graph.edges_in.get(node.id, []))
    return [
        s if s or near.isdisjoint(i.node_ids) else _NEIGHBOUR_BONUS for s, i in zip(scores, items, strict=True)
    ]
