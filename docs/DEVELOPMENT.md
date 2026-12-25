# Development

```bash
pip install -e ".[dev]"
python -m pytest                 # all tests, a few seconds, no network
python -m pytest tests/unit      # unit tests only
ruff check .
mypy
```

CI runs the same commands on Python 3.10 to 3.13, plus the offline benchmark. It needs no API keys.

## Tests

| File | Covers |
|---|---|
| `tests/unit/test_graph.py` | Nodes, edges, budget, integrity, JSON |
| `tests/unit/test_extraction.py` | Rules, including input that must store nothing |
| `tests/unit/test_invalidation.py` | Updates, retractions, history, provenance |
| `tests/unit/test_compression.py` | Metrics, budgets, priorities, retrieval |
| `tests/unit/test_llm.py` | Clients and patches with a fake HTTP server |
| `tests/integration/test_end_to_end.py` | CLI, examples, original suites, benchmark, random input |

## Adding an extraction rule

1. Add a failing test to `test_extraction.py`, and one for similar text that must **not** match.
2. Add the rule to `build_rules()` in `extractor.py`. Store through `assert_value`, `set_preference` or `relate`, so that updates and history work.
3. If the kind holds one value at a time, add it to `SINGLE_VALUED_KINDS` in `policy.py`.
4. If people ask for it in other words, add an entry to `_ALIASES` in `retrieval.py`.
5. Run the benchmark.

**Do not write rules for sentences in `benchmarks/datasets/stress.json`.** The set is only useful while it stays untuned. Put new development examples in `core.json`.

## Refreshing results

Run the commands in [EVALUATION.md](EVALUATION.md), then update the numbers in that file and in the README. Publish quality results with `--tokenizer tiktoken`. Run the performance benchmark on an idle machine.

## Style

Ruff and mypy settings are in `pyproject.toml`. The runtime has no dependencies, and optional ones are imported where they are used.
