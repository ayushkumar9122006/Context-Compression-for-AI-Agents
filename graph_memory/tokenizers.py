"""Token counting.

Two counters are provided:

* ``HeuristicTokenCounter`` (default): dependency-free and approximate.
* ``TiktokenCounter``: exact for OpenAI models, needs the optional ``tiktoken`` package.

The heuristic models how BPE tokenizers treat *structured* text. Counting each
``\\w+`` run as one token is close for prose but undercounts strings such as
``max_activities=3``, which would flatter the compressed side of every ratio.
"""

from __future__ import annotations

import re
from typing import Protocol

_PIECE_RE = re.compile(
    r"(?P<newline>\n+[ \t]*)"
    r"|(?P<digits>\d+)"
    r"|(?P<caps>[A-Z]{4,}(?![a-z]))"
    r"|(?P<word>[A-Za-z]+)"
    r"|(?P<other>[^\W\d_]+)"  # non-ASCII letters
    r"|(?P<punct>[^\w\s]+|_+)"
)

# Alphabetic runs up to this length are usually a single vocabulary entry.
_WORD_LEN = 10
# ALL-CAPS words (section headers) split into much shorter pieces.
_CAPS_LEN = 5
_DIGITS_PER_TOKEN = 3
_PUNCT_PER_TOKEN = 2


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class TokenCounter(Protocol):
    """Anything with a name and a ``count`` method can be used as a counter."""

    name: str

    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """Approximate, model-agnostic token counter using only the standard library."""

    name = "heuristic"

    def count(self, text: str) -> int:
        total = 0
        for m in _PIECE_RE.finditer(text or ""):
            size = m.end() - m.start()
            kind = m.lastgroup
            if kind == "word":
                total += _ceil_div(size, _WORD_LEN)
            elif kind == "caps":
                total += _ceil_div(size, _CAPS_LEN)
            elif kind == "digits":
                total += _ceil_div(size, _DIGITS_PER_TOKEN)
            elif kind == "punct":
                total += _ceil_div(size, _PUNCT_PER_TOKEN)
            elif kind == "other":
                total += _ceil_div(size, 2)
            else:  # line break, plus one token if the next line is indented
                total += 2 if m.group().endswith((" ", "\t")) else 1
        return total


class TiktokenCounter:
    """Exact counts for a tiktoken encoding (``pip install tiktoken``)."""

    def __init__(self, encoding: str = "o200k_base") -> None:
        try:
            import tiktoken
        except ImportError as e:
            raise RuntimeError(
                "TiktokenCounter needs the optional 'tiktoken' package: pip install tiktoken"
            ) from e
        self.name = f"tiktoken:{encoding}"
        self._encoding = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        # disallowed_special=() treats strings like "<|endoftext|>" in user input as plain text.
        return len(self._encoding.encode(text or "", disallowed_special=()))


DEFAULT_COUNTER: TokenCounter = HeuristicTokenCounter()


def get_counter(name: str = "heuristic") -> TokenCounter:
    """Return a counter by name: ``heuristic``, ``tiktoken`` or ``tiktoken:<encoding>``."""
    if name == "heuristic":
        return DEFAULT_COUNTER
    if name == "tiktoken":
        return TiktokenCounter()
    if name.startswith("tiktoken:"):
        return TiktokenCounter(name.split(":", 1)[1])
    raise ValueError(f"Unknown token counter: {name!r}")
