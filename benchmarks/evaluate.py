"""Offline quality benchmark: compression versus information retention.

    python -m benchmarks.evaluate                      # print tables
    python -m benchmarks.evaluate --output benchmarks/results
    python -m benchmarks.evaluate --tokenizer tiktoken # exact OpenAI token counts

No API calls are made. Results are deterministic for a given code version and tokenizer.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import platform
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from graph_memory.tokenizers import TokenCounter, get_counter

from . import baselines
from .scenarios import Scenario, load_dataset, make_long_conversation
from .scoring import score

METHODS = ["full_history", "recent_6", "truncate", "extractive", "graph_memory"]
QUALITY = ["retention", "entity_recall", "relation_retention", "update_accuracy", "query_hit3"]
LONG_SIZES = [50, 200, 1000]
BUDGETS = [25, 50, 75, 100, 150]


def graph_context(sc: Scenario, module_cls: Callable[[], Any], limit: Optional[int] = None,
                  counter: Optional[TokenCounter] = None) -> str:
    mem = module_cls()
    for role, text in sc.turns:
        mem.ingest_turn(role, text)
    if limit is None:
        return mem.compressed_context()
    return mem.compressed_context(max_tokens=limit, counter=counter)


def evaluate_scenario(sc: Scenario, counter: TokenCounter, module_cls: Callable[[], Any]) -> list[dict]:
    """Score every method. ``truncate`` and ``extractive`` get exactly graph_memory's token count."""
    lines = sc.transcript
    full = baselines.full_history(lines)
    graph = graph_context(sc, module_cls)
    limit = counter.count(graph)
    contexts = {
        "full_history": full,
        "recent_6": baselines.recent_messages(lines, 6),
        "truncate": baselines.truncate_tail(lines, limit, counter),
        "extractive": baselines.extractive_summary(lines, limit, counter),
        "graph_memory": graph,
    }
    original = counter.count(full)
    rows = []
    for method in METHODS:
        tokens = counter.count(contexts[method])
        rows.append({
            "scenario": sc.id, "category": sc.category, "method": method, "turns": len(sc.turns),
            "original_tokens": original, "context_tokens": tokens,
            "reduction_pct": round(100 * (original - tokens) / original, 1),
            "ratio": round(original / tokens, 2) if tokens else None,
            **score(contexts[method], sc),
        })
    return rows


def aggregate(rows: Iterable[dict]) -> list[dict]:
    """Per-method means over scenarios (macro average); token columns are summed."""
    rows = list(rows)
    out = []
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        orig = sum(r["original_tokens"] for r in mine)
        ctx = sum(r["context_tokens"] for r in mine)
        agg: dict[str, Any] = {
            "method": method, "scenarios": len(mine), "original_tokens": orig, "context_tokens": ctx,
            "reduction_pct": round(100 * (orig - ctx) / orig, 1),
            "ratio": round(orig / ctx, 2) if ctx else None,
        }
        for m in QUALITY:
            vals = [r[m] for r in mine if r[m] is not None]
            agg[m] = round(sum(vals) / len(vals), 3) if vals else None
        agg["false_memories"] = sum(r["false_memories"] for r in mine)
        out.append(agg)
    return out


def budget_sweep(scenarios: list[Scenario], counter: TokenCounter, module_cls: Callable[[], Any]) -> list[dict]:
    """Retention when every method is held to the same fixed token budget."""
    out = []
    for limit in BUDGETS:
        for method in ("truncate", "extractive", "graph_memory"):
            used, kept, over = [], [], 0
            for sc in scenarios:
                if method == "graph_memory":
                    ctx = graph_context(sc, module_cls, limit, counter)
                elif method == "truncate":
                    ctx = baselines.truncate_tail(sc.transcript, limit, counter)
                else:
                    ctx = baselines.extractive_summary(sc.transcript, limit, counter)
                n = counter.count(ctx)
                used.append(n)
                over += n > limit
                kept.append(score(ctx, sc)["retention"])
            out.append({"budget": limit, "method": method, "mean_tokens": round(sum(used) / len(used), 1),
                        "retention": round(sum(kept) / len(kept), 3), "over_budget": over})
    return out


def run(tokenizer: str = "heuristic", memory_package: str = "graph_memory") -> dict:
    counter = get_counter(tokenizer)
    module_cls = importlib.import_module(memory_package).GraphMemoryModule
    core, stress = load_dataset("core"), load_dataset("stress")
    long = [make_long_conversation(n) for n in LONG_SIZES]
    result: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(), "tokenizer": counter.name,
            "memory_package": memory_package, "generator_seed": 7,
        },
    }
    for name, group in (("core", core), ("stress", stress), ("long", long)):
        rows = [r for sc in group for r in evaluate_scenario(sc, counter, module_cls)]
        result[name] = {"aggregate": aggregate(rows), "scenarios": rows}
    try:
        result["budget_sweep"] = budget_sweep(core, counter, module_cls)
    except TypeError:  # older versions have no max_tokens parameter
        result["budget_sweep"] = []
    return result


def _table(rows: list[dict], cols: list[str]) -> str:
    def cell(v: Any) -> str:
        return "-" if v is None else str(v)

    widths = [max(len(c), *(len(cell(r[c])) for r in rows)) for c in cols]
    head = "  ".join(c.ljust(w) for c, w in zip(cols, widths, strict=True))
    body = ["  ".join(cell(r[c]).ljust(w) for c, w in zip(cols, widths, strict=True)) for r in rows]
    return "\n".join([head, "-" * len(head), *body])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="heuristic", help="heuristic | tiktoken | tiktoken:<encoding>")
    ap.add_argument("--memory-package", default="graph_memory",
                    help="Import path of the package to evaluate, for comparing versions.")
    ap.add_argument("--output", type=Path, help="Directory for quality.json and quality.csv.")
    args = ap.parse_args()

    res = run(args.tokenizer, args.memory_package)
    print("Tokenizer:", res["environment"]["tokenizer"])
    cols = ["method", "original_tokens", "context_tokens", "reduction_pct", "ratio", *QUALITY, "false_memories"]
    for name in ("core", "stress"):
        print(f"\n== {name} ==\n" + _table(res[name]["aggregate"], cols))
    long_rows = [r for r in res["long"]["scenarios"] if r["method"] == "graph_memory"]
    print("\n== generated long conversations (graph_memory) ==\n" + _table(
        long_rows, ["turns", "original_tokens", "context_tokens", "reduction_pct", "ratio", "retention"]))
    if res["budget_sweep"]:
        print("\n== fixed budgets, core ==\n" + _table(
            res["budget_sweep"], ["budget", "method", "mean_tokens", "retention", "over_budget"]))

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "quality.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        with (args.output / "quality.csv").open("w", newline="", encoding="utf-8") as fh:
            fields = ["dataset", "scenario", "category", "method", "turns", "original_tokens",
                      "context_tokens", "reduction_pct", "ratio", *QUALITY, "false_memories"]
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            for name in ("core", "stress", "long"):
                for r in res[name]["scenarios"]:
                    w.writerow({"dataset": name, **r})
        print(f"\nWrote {args.output}/quality.json and quality.csv")


if __name__ == "__main__":
    main()
