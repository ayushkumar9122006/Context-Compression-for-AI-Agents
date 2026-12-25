"""Reference methods. Each maps a transcript (and optional token limit) to a context string."""

from __future__ import annotations

import re
from collections import Counter

from graph_memory.tokenizers import TokenCounter

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9$]+")
_STOP = set(
    "a an the and or but if so to of in on at for with from by is are was were be been it its this that "
    "i you we they he she my your our me us do does did have has had can could will would should not no "
    "as what how when where who which there here than then too very just more most some any all".split()
)


def full_history(lines: list[str]) -> str:
    return "\n".join(lines)


def recent_messages(lines: list[str], n: int = 6) -> str:
    return "\n".join(lines[-n:])


def truncate_tail(lines: list[str], limit: int, counter: TokenCounter) -> str:
    """Keep the newest messages that fit; the oldest kept message is cut at a word boundary."""
    kept: list[str] = []
    for line in reversed(lines):
        if counter.count("\n".join([line, *kept])) <= limit:
            kept.insert(0, line)
            continue
        words = line.split()
        while words and counter.count("\n".join([" ".join(words), *kept])) > limit:
            words.pop(0)
        if words:
            kept.insert(0, " ".join(words))
        break
    return "\n".join(kept)


def extractive_summary(lines: list[str], limit: int, counter: TokenCounter) -> str:
    """Luhn-style summary: rank sentences by mean content-word frequency, emit in source order."""
    sentences = [s for line in lines for s in _SENT_RE.split(line) if s.strip()]
    words = [[w for w in _WORD_RE.findall(s.lower()) if w not in _STOP] for s in sentences]
    freq = Counter(w for ws in words for w in ws)
    order = sorted(
        range(len(sentences)),
        key=lambda i: (-(sum(freq[w] for w in words[i]) / (len(words[i]) or 1)), i),
    )
    chosen: list[int] = []
    seen: set[str] = set()
    for i in order:
        if sentences[i] in seen:
            continue
        trial = sorted([*chosen, i])
        if counter.count("\n".join(sentences[j] for j in trial)) <= limit:
            chosen = trial
            seen.add(sentences[i])
    return "\n".join(sentences[i] for i in chosen)
