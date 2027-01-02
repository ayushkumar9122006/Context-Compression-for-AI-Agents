"""High-level interface: ingest conversation turns, get compact context back."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .compressor import CompressedContext, build_compressed_context, compress, retrieve
from .context_extractor_gemini import GeminiExtractor, apply_patch, sanitize_patch
from .extractor import extract_entities
from .graph import GraphIntegrityError, KnowledgeGraph, Node
from .invalidation import check_invalidation
from .llm_http import LLMError
from .metrics import measure_compression
from .retrieval import RetrievedMemory
from .textutil import sentences
from .tokenizers import DEFAULT_COUNTER, TokenCounter

logger = logging.getLogger(__name__)

# Tool output is untrusted and does not speak for the user, so only these rule types apply to it.
_TOOL_RULE_TYPES = frozenset({"activity"})


def build_baseline_context(raw_history: List[str], *, max_turns: Optional[int] = None) -> str:
    """Naive context: the raw transcript, optionally only its last ``max_turns`` turns."""
    if max_turns is not None:
        raw_history = raw_history[-max_turns:] if max_turns > 0 else []
    return "\n".join(raw_history)


@dataclass
class GraphMemoryModule:
    """Conversation memory for one user, backed by a ``KnowledgeGraph``.

    Every fact records the index of the turn it came from; the index refers to ``raw_history``.
    The default pipeline runs locally. Only the ``*_gemini`` methods send data to an API.
    """

    graph: KnowledgeGraph = field(default_factory=KnowledgeGraph)
    raw_history: List[str] = field(default_factory=list)
    gemini_extractor: Optional[GeminiExtractor] = None
    max_context_tokens: Optional[int] = None
    counter: TokenCounter = DEFAULT_COUNTER

    # ---- ingestion ----
    def ingest_turn(self, role: str, text: str, *, extract: bool = False) -> None:
        """Ingest a turn of any role.

        User turns always update the graph and assistant turns never do. ``extract=True`` lets a
        tool turn contribute activities, but never facts about the user.
        """
        role = role.strip().lower()
        if role == "user":
            self.ingest_user_turn(text)
            return
        self.add_turn(role, text)
        if extract:
            extract_entities(text, self.graph, types=_TOOL_RULE_TYPES)

    def add_turn(self, role: str, text: str) -> None:
        """Append to the transcript without updating the graph."""
        self.raw_history.append(f"{role.strip().title()}: {text.strip()}")
        self.graph.current_turn = len(self.raw_history) - 1

    def ingest_user_turn(self, text: str) -> None:
        self.add_turn("user", text)
        # Sentence by sentence, so "I work at Acme. I left Acme." is applied in the order it was said.
        for sentence in sentences(text):
            check_invalidation(sentence, self.graph)
            extract_entities(sentence, self.graph)

    def ingest_assistant_turn(self, text: str) -> None:
        self.add_turn("assistant", text)

    def ingest_user_turn_gemini(self, text: str, *, model: str = "gemini-2.5-flash") -> bool:
        """Run the local rules, then add what a Gemini/Gemma model extracts.

        Sends ``text`` and the current memory to Google. If the call fails, the local result is
        kept, a warning is logged and ``False`` is returned.
        """
        self.ingest_user_turn(text)
        if self.gemini_extractor is None or self.gemini_extractor.model != model:
            self.gemini_extractor = GeminiExtractor(model=model)
        try:
            patch = self.gemini_extractor.extract_patch(memory=self.compressed_context(), user_text=text)
        except LLMError as e:
            logger.warning("LLM extraction failed, using local extraction only: %s", e)
            return False
        self.apply_llm_patch(patch, user_text=text)
        return True

    def apply_llm_patch(self, patch: Dict[str, Any], *, user_text: str) -> None:
        """Apply a model-proposed patch after removing everything ``user_text`` does not support."""
        apply_patch(self.graph, sanitize_patch(patch, user_text=user_text, graph=self.graph))

    # ---- context ----
    def compress(self, *, max_tokens: Optional[int] = None, query: Optional[str] = None,
                 counter: Optional[TokenCounter] = None) -> CompressedContext:
        """Compress the graph and report which items were kept or omitted."""
        limit = max_tokens if max_tokens is not None else self.max_context_tokens
        return compress(self.graph, max_tokens=limit, query=query, counter=counter or self.counter)

    def compressed_context(self, *, max_tokens: Optional[int] = None, query: Optional[str] = None,
                           counter: Optional[TokenCounter] = None) -> str:
        """The ACTIVE MEMORY block as text, ready to put in a prompt."""
        return self.compress(max_tokens=max_tokens, query=query, counter=counter).text

    def compressed_context_verbose(self) -> str:
        return build_compressed_context(self.graph, style="verbose")

    def agent_context(self, *, query: Optional[str] = None, recent_turns: int = 4,
                      max_tokens: Optional[int] = None) -> str:
        """Memory plus the last few raw turns, so an agent can also follow references like "it".

        ``max_tokens`` limits the memory part only.
        """
        memory = f"MEMORY\n{self.compressed_context(max_tokens=max_tokens, query=query)}"
        recent = self.baseline_context(max_turns=recent_turns)
        return f"{memory}\n\nRECENT MESSAGES\n{recent}" if recent else memory

    def baseline_context(self, *, max_turns: Optional[int] = None) -> str:
        return build_baseline_context(self.raw_history, max_turns=max_turns)

    # ---- inspection ----
    def retrieve(self, query: str, *, k: int = 5) -> List[RetrievedMemory]:
        """Memories relevant to ``query``, best first."""
        return retrieve(self.graph, query, k=k)

    def provenance(self, node: Node) -> List[str]:
        """The transcript turns that stated this fact."""
        return [self.raw_history[i] for i in node.sources if 0 <= i < len(self.raw_history)]

    def compression_report(self) -> Dict[str, Any]:
        """Token counts, reduction and ratio of the current memory versus the full transcript."""
        return measure_compression(self.raw_history, self.compressed_context(), counter=self.counter)

    # ---- persistence ----
    def save(self, path: Union[str, Path]) -> None:
        """Save graph and transcript as JSON. The file contains the conversation in clear text."""
        data = {"raw_history": self.raw_history, "graph": self.graph.to_dict()}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path], **kwargs: Any) -> "GraphMemoryModule":
        """Load a file written by ``save``. Raises ``GraphIntegrityError`` if it is not valid."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            history = [str(t) for t in data["raw_history"]]
            graph = KnowledgeGraph.from_dict(data["graph"])
        except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as e:
            raise GraphIntegrityError(f"Not a saved memory file: {e}") from e
        graph.current_turn = len(history) - 1 if history else None
        return cls(graph=graph, raw_history=history, **kwargs)
