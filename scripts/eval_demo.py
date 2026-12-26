from __future__ import annotations

import argparse
import json
from pathlib import Path

from graph_memory import GraphMemoryModule, get_counter
from graph_memory.metrics import measure_compression


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate baseline full-history stuffing vs graph-compressed context."
    )
    ap.add_argument(
        "--file",
        default=None,
        help="Path to a conversation JSON file (list of {role,text}). Defaults to data/demo_conversation.json.",
    )
    ap.add_argument(
        "--baseline-turns",
        type=int,
        default=0,
        help="If >0, baseline uses only last N turns; if 0, uses full history.",
    )
    ap.add_argument(
        "--print-baseline",
        action="store_true",
        help="Print the baseline stuffed context (can be long).",
    )
    ap.add_argument("--budget", type=int, default=None, help="Token limit for the compressed context.")
    ap.add_argument("--tokenizer", default="heuristic", help="heuristic | tiktoken | tiktoken:<encoding>")
    args = ap.parse_args()

    if args.file:
        data_path = Path(args.file).expanduser().resolve()
    else:
        data_path = Path(__file__).resolve().parent.parent / "data" / "demo_conversation.json"

    convo = json.loads(data_path.read_text(encoding="utf-8"))

    mem = GraphMemoryModule(counter=get_counter(args.tokenizer))
    for turn in convo:
        mem.ingest_turn(turn["role"], turn["text"])

    baseline = mem.baseline_context(max_turns=args.baseline_turns if args.baseline_turns > 0 else None)
    result = mem.compress(max_tokens=args.budget)
    report = measure_compression([baseline], result.text, counter=mem.counter)

    print("Evaluation demo (transcript versus graph memory)")
    print(f"- Input file: {data_path}")
    print(f"- Turns: {len(mem.raw_history)}")
    print(f"- Tokenizer: {report['tokenizer']}")
    print(f"- Original tokens: {report['raw_tokens']}")
    print(f"- Compressed tokens: {report['compressed_tokens']}")
    if report["reduction_percent"] is not None and report["ratio"] is not None:
        print(f"- Reduction: {report['reduction_percent']:.1f}%")
        print(f"- Compression ratio: {report['ratio']:.2f}x")
    if result.omitted:
        print(f"- Omitted to fit the budget: {len(result.omitted)} items ({len(result.omitted_critical)} critical)")
    if args.print_baseline:
        print(f"\nTranscript:\n{baseline}")
    print(f"\nCompressed context:\n{result.text}")


if __name__ == "__main__":
    main()
