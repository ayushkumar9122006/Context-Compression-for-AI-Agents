"""Benchmark scenarios: hand-written datasets plus a seeded long-conversation generator."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

# A pattern is an AND of ORs: every group needs one alternative present on the same line.
Pattern = list[list[str]]


@dataclass
class Scenario:
    id: str
    category: str
    turns: list[tuple[str, str]]
    facts: list[dict[str, Any]] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)

    @property
    def transcript(self) -> list[str]:
        return [f"{role.title()}: {text}" for role, text in self.turns]


def load_dataset(name: str) -> list[Scenario]:
    """Load ``core`` or ``stress`` (or a path to a JSON file in the same format)."""
    path = Path(name) if name.endswith(".json") else DATASET_DIR / f"{name}.json"
    out = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        fields = {k: raw[k] for k in Scenario.__dataclass_fields__ if k in raw}
        fields["turns"] = [(role, text) for role, text in raw["turns"]]
        out.append(Scenario(**fields))
    return out


_CHATTER = [
    ("Can you explain how a hash map handles collisions?",
     "Most implementations either keep a small list per bucket, which is called chaining, or probe "
     "for the next free slot, which is called open addressing. Chaining degrades gracefully when the "
     "table is full, while open addressing is friendlier to the CPU cache."),
    ("What is a good way to start writing a blog post?",
     "Write the one sentence you want the reader to remember, then list the three points that support "
     "it. Draft the body first and leave the introduction until the end, when you know what you said."),
    ("Why is the sky red at sunset?",
     "Light from a low sun crosses much more air. Blue light is scattered out of the direct path along "
     "the way, so what reaches you is dominated by the longer red and orange wavelengths."),
    ("Give me a tip for better sleep.",
     "Keep the same wake-up time every day, including weekends. It anchors your body clock more "
     "strongly than a fixed bedtime, and the rest tends to follow within a week or two."),
    ("How do I convert a list to a set in Python?",
     "Call set(my_list). Remember that this drops duplicates and does not keep the order. If you need "
     "the original order, use list(dict.fromkeys(my_list)) instead."),
    ("Tell me something interesting about octopuses.",
     "They have three hearts, and two of those stop beating while the animal swims. That is one reason "
     "they often prefer crawling, which is less tiring for them."),
    ("What does HTTP status 409 mean?",
     "It signals a conflict with the current state of the resource, for example two clients editing "
     "the same record. The client is expected to fetch the latest version and try again."),
    ("Could you proofread this sentence for me: their going home?",
     "It should be: they're going home. Their is possessive, while they're is short for they are."),
]


def make_long_conversation(n_turns: int, *, seed: int = 7) -> Scenario:
    """Spread the facts of one core scenario through ``n_turns`` turns of unrelated chat.

    The amount of memorable information is constant, so compression figures from this
    generator grow with ``n_turns`` by construction. They describe scaling, not quality.
    """
    base = next(s for s in load_dataset("core") if s.id == "team_and_project")
    pairs = [base.turns[i : i + 2] for i in range(0, len(base.turns), 2)]
    n_pairs = max(len(pairs), n_turns // 2)
    rng = random.Random(seed)
    slots = sorted(rng.sample(range(n_pairs), len(pairs)))
    turns: list[tuple[str, str]] = []
    pending = iter(pairs)
    for i in range(n_pairs):
        if i in slots:
            turns.extend(next(pending))
        else:
            q, a = rng.choice(_CHATTER)
            turns += [("user", q), ("assistant", a)]
    return Scenario(
        id=f"generated_{len(turns)}_turns", category="large", turns=turns,
        facts=base.facts, entities=base.entities, queries=base.queries,
    )
