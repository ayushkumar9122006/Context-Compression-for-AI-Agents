"""Local latency, throughput and memory benchmark. No network or LLM time is included.

    python -m benchmarks.performance
    python -m benchmarks.performance --output benchmarks/results

One operation is one call of the named function on a memory that already holds N facts. Each
number is taken over ``--runs`` timed calls after ``--warmup`` discarded ones, in one process
with the garbage collector running normally.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

SIZES = [100, 1000, 5000]
BUDGET = 200


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _statement(i: int) -> str:
    """A turn that adds exactly one new fact; five types in rotation."""
    return (
        f"I like topic{i}.",
        f"I'm allergic to substance{i}.",
        f"Booked a taxi{i} for $5.",
        f"I'm planning a trip to Town{i}.",
        f"I built a tool{i} project.",
    )[i % 5]


def build(module_cls: Callable[[], Any], n: int) -> Any:
    mem = module_cls()
    for i in range(n):
        mem.ingest_user_turn(_statement(i))
    return mem


def measure(fn: Callable[[int], Any], *, runs: int, warmup: int) -> dict[str, float]:
    for i in range(warmup):
        fn(i)
    samples = []
    for i in range(warmup, warmup + runs):
        start = time.perf_counter()
        fn(i)
        samples.append((time.perf_counter() - start) * 1e3)
    mean = statistics.fmean(samples)
    return {
        "mean_ms": round(mean, 4),
        "stdev_ms": round(statistics.stdev(samples), 4),
        "median_ms": round(statistics.median(samples), 4),
        "p95_ms": round(sorted(samples)[int(0.95 * (len(samples) - 1))], 4),
        "ops_per_s": round(1000 / mean, 1),
    }


def run(memory_package: str = "graph_memory", *, runs: int = 100, warmup: int = 10) -> dict[str, Any]:
    module_cls = importlib.import_module(memory_package).GraphMemoryModule
    rows: list[dict[str, Any]] = []
    for n in SIZES:
        tracemalloc.start()
        mem = build(module_cls, n)
        kib = tracemalloc.get_traced_memory()[0] / 1024
        tracemalloc.stop()

        operations: dict[str, Callable[[int], Any]] = {
            "compress (no limit)": lambda i, mem=mem: mem.compressed_context(),  # type: ignore[misc]
        }
        if hasattr(mem, "retrieve"):
            operations[f"compress ({BUDGET} tokens)"] = lambda i, mem=mem: mem.compressed_context(max_tokens=BUDGET)  # type: ignore[misc]
            operations["retrieve (k=5)"] = lambda i, mem=mem: mem.retrieve("What am I allergic to?")  # type: ignore[misc]
        # Ingestion comes last because it grows the graph (by at most runs + warmup facts).
        operations["ingest one user turn"] = lambda i, mem=mem, n=n: mem.ingest_user_turn(_statement(n + i))  # type: ignore[misc]
        for name, fn in operations.items():
            rows.append({"facts": n, "operation": name, "graph_kib": round(kib), **measure(fn, runs=runs, warmup=warmup)})
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "memory_package": memory_package,
            "runs": runs,
            "warmup": warmup,
        },
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory-package", default="graph_memory")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--output", type=Path, help="Directory for performance.json.")
    args = ap.parse_args()
    res = run(args.memory_package, runs=args.runs, warmup=args.warmup)
    env = res["environment"]
    print(f"Python {env['python']}, {env['cpu']}, {env['runs']} runs after {env['warmup']} warm-up calls\n")
    print(f"{'facts':>6}  {'operation':<24}{'mean ms':>9}{'stdev':>9}{'median':>9}{'p95':>9}{'ops/s':>11}{'KiB':>8}")
    for r in res["results"]:
        print(f"{r['facts']:>6}  {r['operation']:<24}{r['mean_ms']:>9.3f}{r['stdev_ms']:>9.3f}{r['median_ms']:>9.3f}"
              f"{r['p95_ms']:>9.3f}{r['ops_per_s']:>11.1f}{r['graph_kib']:>8}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "performance.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
