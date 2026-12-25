"""Compression metrics.

With ``T_o`` original and ``T_c`` compressed tokens:

* reduction (%) = (T_o - T_c) / T_o * 100, defined for T_o > 0. Negative if the memory is larger.
* ratio (x)     = T_o / T_c, defined for T_c > 0.

They are not interchangeable: a 5x ratio is an 80 % reduction.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .tokenizers import DEFAULT_COUNTER, TokenCounter


def estimate_tokens(text: str) -> int:
    """Approximate token count, see ``graph_memory.tokenizers``."""
    return DEFAULT_COUNTER.count(text)


def reduction_percent(original: int, compressed: int) -> Optional[float]:
    """Share of tokens removed, or ``None`` when there was nothing to compress."""
    return 100.0 * (original - compressed) / original if original > 0 else None


def compression_ratio(original: int, compressed: int) -> Optional[float]:
    """Original over compressed tokens, or ``None`` when the compressed text is empty."""
    return original / compressed if compressed > 0 else None


def measure_compression(
    raw_history: List[str], compressed_ctx: str, *, counter: TokenCounter = DEFAULT_COUNTER
) -> Dict[str, Any]:
    raw = counter.count("\n".join(raw_history))
    compressed = counter.count(compressed_ctx)
    return {
        "raw_tokens": raw,
        "compressed_tokens": compressed,
        "tokens_saved": raw - compressed,
        "reduction_percent": reduction_percent(raw, compressed),
        "ratio": compression_ratio(raw, compressed),
        "turns": len(raw_history),
        "tokenizer": counter.name,
    }
