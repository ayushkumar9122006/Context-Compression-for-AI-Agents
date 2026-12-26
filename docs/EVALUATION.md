# Evaluation

```bash
python -m benchmarks.evaluate --output benchmarks/results        # approximate tokens, no dependencies
python -m benchmarks.evaluate --tokenizer tiktoken               # exact, as published
python -m benchmarks.performance --output benchmarks/results
python -m benchmarks.visualize
```

Results are in [`benchmarks/results`](../benchmarks/results). Quality results are deterministic. No command here calls an LLM.

## Datasets

| Set | Size | Purpose |
|---|---|---|
| `core.json` | 11 conversations, 50 facts, 6 updates | **Development set.** Short, long, repeated, contradictory, updated preferences, several entities, history, irrelevant chat, numbers, dates, health constraints |
| `stress.json` | 8 conversations, 18 facts | The same topics in free phrasing. The rules were not tuned on it |
| Generated | 50, 200 and 1000 turns, seed 7 | One core conversation spread through unrelated chat, to show scaling |

Both files were committed before the extraction rules were changed, so the git history shows the order. The same author wrote conversations and rules, so the stress set is untuned but not independent.

A test checks that the full transcript scores 100% retention, which means that no gold label asks for something the conversation does not contain.

## Methods compared

| Name | Description | Size |
|---|---|---|
| `full_history` | Whole transcript | unlimited |
| `recent_6` | Last six messages | whatever they need |
| `truncate` | Newest text that fits | same tokens as `graph_memory` |
| `extractive` | Highest-scoring sentences by word frequency | same tokens as `graph_memory` |
| `graph_memory` | This project, local rules | its own output |

An LLM-written summary would be a stronger baseline. It is missing because it needs an API.

## Metrics

A gold fact is a list of term groups. It counts as present if one line of the context contains a term from every group. Bullets are read together with their section header. All methods are scored by the same code.

| Metric | Definition |
|---|---|
| Reduction, ratio | Token totals over the set, formulas in `metrics.py` |
| Retention | Facts present / gold facts |
| Relation retention | The same, for facts that relate two entities |
| Entity recall | Entity names present / gold entity names |
| Update accuracy | The current value is present **and** the old value does not appear without a marker such as "no longer current" |
| Query hit@3 | The answer is among the 3 lines that share most words with the question |
| False memories | Known traps that appear in the memory, for example an allergy the user denied. Only meaningful for `graph_memory`, since a transcript always contains the words |

Quality metrics are averaged per conversation.

## Quality results

Tokenizer `o200k_base`.

### Core set

| Method | Tokens | Reduction | Ratio | Retention | Entities | Relations | Updates | Hit@3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_history | 1389 | 0.0% | 1.00 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| recent_6 | 916 | 34.1% | 1.52 | 0.701 | 0.889 | 0.933 | 0.000 | 0.773 |
| truncate | 523 | 62.3% | 2.66 | 0.425 | 0.824 | 0.733 | 0.500 | 0.409 |
| extractive | 510 | 63.3% | 2.72 | 0.589 | 0.815 | 0.533 | 0.250 | 0.606 |
| **graph_memory** | **527** | **62.1%** | **2.64** | **1.000** | **1.000** | **1.000** | **1.000** | **0.955** |
| original version | 481 | 65.4% | 2.89 | 0.661 | 0.731 | 0.367 | 0.000 | 0.500 |

Per conversation, the reduction ranges from 28% (four short messages full of facts) to 88% (one fact in a long chat).

### Stress set

| Method | Tokens | Reduction | Retention | Entities | Updates | Hit@3 |
|---|---:|---:|---:|---:|---:|---:|
| **graph_memory** | 58 | 88.8% | **0.050** | 0.200 | 0.000 | 0.062 |
| original version | 83 | 83.9% | 0.025 | 0.000 | 0.000 | 0.188 |

This is the most important result on this page. The high reduction here is not a success: the memory is small because the rules understood almost nothing. The fixed-size baselines are omitted because the tiny token count makes them meaningless.

### Equal budgets, core set

Mean retention when every method gets the same limit. No method exceeded it.

| Budget | Keep newest text | Extractive | Graph memory |
|---:|---:|---:|---:|
| 25 | 0.312 | 0.353 | **0.619** |
| 50 | 0.500 | 0.605 | **0.910** |
| 75 | 0.614 | 0.743 | **1.000** |
| 100 | 0.733 | 0.803 | **1.000** |
| 150 | 0.831 | 0.974 | **1.000** |

### Long conversations

| Turns | Original tokens | Memory tokens | Ratio | Retention |
|---:|---:|---:|---:|---:|
| 50 | 1,258 | 65 | 19× | 1.0 |
| 200 | 4,892 | 65 | 75× | 1.0 |
| 1000 | 24,789 | 65 | 381× | 1.0 |

The number of facts is fixed here, so the ratio can be made as large as you like by adding chat. It shows that the memory does not grow with irrelevant text. It is not a compression claim.

## Performance

Python 3.13.18, Linux, Intel Xeon 2.10 GHz, 4 logical CPUs, single thread, mean of 100 calls after 10 warm-up calls. One operation is one call on a memory that already holds the given number of facts. No network or LLM time is included.

| Operation | Facts | Mean ± SD | ops/s | Original version, mean |
|---|---:|---:|---:|---:|
| Ingest one user turn | 1000 | 0.064 ± 0.013 ms | 15,723 | 0.105 ms |
| Ingest one user turn | 5000 | 0.083 ± 0.053 ms | 12,045 | 0.101 ms |
| Compress, no limit | 1000 | 4.8 ± 0.5 ms | 206 | 1.1 ms |
| Compress, no limit | 5000 | 28.3 ± 5.1 ms | 35 | 6.3 ms |
| Compress to 200 tokens | 1000 | 23.8 ± 1.2 ms | 42 | not available |
| Compress to 200 tokens | 5000 | 51.1 ± 3.1 ms | 20 | not available |
| Retrieve, k=5 | 1000 | 7.5 ± 0.7 ms | 134 | not available |

Traced memory is about 1 MiB per 1,000 facts (0.75 MiB in the original, which stored no provenance).

Compression is 4 to 5 times **slower** than in the original. The original showed only the first 6 to 12 entries of most sections and dropped the rest silently; the current version ranks and counts all of them.

## Earlier performance claims

| Claim | Finding |
|---|---|
| 80–90% compression | Not typical. The original reaches 65% on the core set while losing a third of the facts. Its validation scenarios A–D show 97–99%, but over 95% of their tokens are repeated `lorem ipsum` tool output |
| 4×–21× throughput | No throughput benchmark exists in the repository or its history. No operation, baseline or hardware is documented |
| Information preserved | Not measured before. Bugs in the original dropped all but one allergy and reported the wrong budget |
| Incremental updates and invalidation | Existed for cities and budgets. Employer changes were not extracted and location changes kept both values |

## Comparing versions

```bash
mkdir -p /tmp/orig && git archive 6e09218 graph_memory | tar x -C /tmp/orig
mv /tmp/orig/graph_memory /tmp/orig/graph_memory_orig
PYTHONPATH=/tmp/orig python -m benchmarks.evaluate --memory-package graph_memory_orig
```

## Threats to validity

* The sets are small and written by the project. The 100% on the core set shows that the intended behaviour works, not how often it works in real use.
* Matching terms on a line is weaker than understanding. It does not check that an LLM would answer correctly.
* LLM extraction and LLM answers have not been measured.
* The token counts are for one OpenAI encoding. Other models will differ.
