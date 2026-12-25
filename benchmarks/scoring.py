"""Deterministic scoring of a context string against a scenario's gold annotations.

Every method is scored by the same functions. See docs/EVALUATION.md for definitions.
"""

from __future__ import annotations

import re
from typing import Optional

from .scenarios import Pattern, Scenario

# Lines that explicitly say their content is outdated or rejected.
_MARKED_RE = re.compile(
    r"\b(no longer|not current|previously|formerly|used to|rejected\w*|invalidated|superseded|history)\b"
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set("a an the is are was were do does did has have to of in on at for user what which when where who how much many".split())


def normalise(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return text.replace("_", " ")


def scoring_lines(context: str) -> list[str]:
    """Split into lines, prefixing bullet lines with their section header so they stand alone."""
    out, header = [], ""
    for raw in context.splitlines():
        line = normalise(raw)
        if not line.strip():
            continue
        if line.lstrip().startswith("- "):
            out.append(f"{header} {line.strip()}".strip())
        else:
            header = line.strip()
            out.append(header)
    return out


def _has(line: str, term: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(normalise(term)), line) is not None


def matches(line: str, pattern: Pattern) -> bool:
    return all(any(_has(line, alt) for alt in group) for group in pattern)


def _mean(flags: list[bool]) -> Optional[float]:
    return sum(flags) / len(flags) if flags else None


def query_hit(query: dict, lines: list[str], k: int = 3) -> bool:
    """Is the answer in the ``k`` lines that share most words with the question?"""

    def stems(s: str) -> set[str]:
        return {w[:5] for w in _WORD_RE.findall(normalise(s)) if w not in _STOP}

    q = stems(query["q"])
    # Ties go to the later line, which favours recent information for transcripts.
    ranked = sorted(range(len(lines)), key=lambda i: (len(q & stems(lines[i])), i), reverse=True)
    return any(matches(lines[i], query["answer"]) for i in ranked[:k])


def score(context: str, sc: Scenario) -> dict:
    lines = scoring_lines(context)
    unmarked = [ln for ln in lines if not _MARKED_RE.search(ln)]

    def present(p: Pattern) -> bool:
        return any(matches(ln, p) for ln in lines)

    fact_hits = {f["id"]: present(f["match"]) for f in sc.facts}
    relations = [fact_hits[f["id"]] for f in sc.facts if f["kind"] == "relation"]
    updates = [
        any(matches(ln, u["current"]) for ln in unmarked)
        and not any(matches(ln, u["stale"]) for ln in unmarked)
        for u in sc.updates
    ]
    return {
        "retention": _mean(list(fact_hits.values())),
        "entity_recall": _mean([any(_has(ln, e) for ln in lines) for e in sc.entities]),
        "relation_retention": _mean(relations),
        "update_accuracy": _mean(updates),
        "query_hit3": _mean([query_hit(q, lines) for q in sc.queries]),
        "false_memories": sum(any(_has(ln, t) for ln in lines) for t in sc.forbidden),
        "missed": [i for i, ok in fact_hits.items() if not ok],
        "counts": {
            "retention": (sum(fact_hits.values()), len(fact_hits)),
            "relation_retention": (sum(relations), len(relations)),
            "update_accuracy": (sum(updates), len(updates)),
        },
    }
