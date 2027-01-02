# Context Compression for AI Agents

**Graph-based conversation memory that gives an LLM agent a small, current, traceable context instead of the whole transcript.**

[![CI](https://github.com/ayushkumar9122006/Context-Compression-for-AI-Agents/actions/workflows/ci.yml/badge.svg)](https://github.com/ayushkumar9122006/Context-Compression-for-AI-Agents/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Runtime dependencies: none](https://img.shields.io/badge/runtime%20dependencies-none-green)

[Screenshots](#screenshots) · [Workflows](#workflows) · [Contributing](#contributing)

[Architecture](docs/ARCHITECTURE.md) · [Algorithm](docs/ALGORITHM.md) · [Evaluation](docs/EVALUATION.md) · [API](docs/API.md) · [Development](docs/DEVELOPMENT.md) · [Security](SECURITY.md)

## Overview

The engine reads user messages, stores what they state in a directed knowledge graph, and renders the graph as a compact **ACTIVE MEMORY** block that fits a token budget. When a fact changes, the old value stops being presented as current but stays in the graph as history.

It runs locally with the Python standard library. OpenAI, Gemini and Gemma are optional.

| | Result on the bundled benchmark (real `o200k_base` tokens, local rules, no LLM) |
|---|---|
| Phrasing the rules cover (11 conversations) | 62% fewer tokens (2.6×), 50 of 50 gold facts kept, 6 of 6 updates correct |
| Free phrasing the rules were not tuned on (8 conversations) | **5% of facts kept.** Regex rules miss most of it. See [Limitations](#limitations) |

![Facts retained at equal token budgets](docs/images/retention_by_budget.png)

## Screenshots

Real output of the bundled commands. Everything here runs offline, without an API key.

**Chat session** (`python -m scripts.chat_cli`): the memory grows more slowly than the transcript.

![Chat session with token savings after each turn](docs/images/screenshots/chat-session.png)

**Inspecting the memory**: `/memory` shows each fact with its source turns, and `/graph all` shows that the old employer and the rejected city are kept as history.

![Compressed memory, query result and knowledge graph](docs/images/screenshots/memory-and-graph.png)

<details>
<summary><b>More: evaluation demo, tests and validation suite</b></summary>

`python -m scripts.eval_demo`

![Evaluation demo output](docs/images/screenshots/eval-demo.png)

`python -m pytest`, `ruff check .`, `mypy` and `python -m scripts.validation_suite`

![Test, lint, type check and validation output](docs/images/screenshots/tests-and-validation.png)

</details>

## Problem

Agents usually resend the conversation on every turn. Prompts then grow with each message, cost and latency grow with them, and eventually the context window is full. The common fix, dropping old messages, loses exactly the facts that are stated once and matter later, such as an allergy. A transcript also contains outdated statements next to current ones, and leaves the model to work out which is which.

## Solution

1. **Extract** entities, relations, preferences, constraints, dates and amounts from each user turn.
2. **Update** the graph: merge repeats, supersede changed values, apply retractions.
3. **Select** the memories worth their tokens, in a fixed and documented priority order.
4. **Render** them as short labelled sections.

## Features

| Feature | Status |
|---|---|
| Directed property graph: UUID nodes, typed edges, adjacency lists, integrity check, JSON persistence | Implemented, tested |
| Rule-based entity and relation extraction (English) | Implemented, tested; low recall on free phrasing |
| Incremental updates, duplicate merging, provenance to source turns | Implemented, tested |
| Invalidation: superseded, historical and rejected facts | Implemented, tested |
| Hard token budget, safety facts first, report of what was omitted | Implemented, tested |
| Query-aware compression and retrieval (lexical, plus one graph hop) | Implemented, tested |
| Offline benchmark with baselines | Implemented, deterministic |
| Exact OpenAI token counts through `tiktoken` | Implemented, used for the published results |
| OpenAI, Gemini and Gemma replies; Gemini/Gemma extraction | Implemented, tested with mocked HTTP only, **not verified against the live APIs** |
| Embedding retrieval, pronoun resolution, relative dates | Not implemented |

## Architecture

```mermaid
flowchart TD
    U[User turn] --> I[invalidation.py<br/>retractions, rejections]
    I --> X[extractor.py<br/>local rules]
    U -. optional .-> L[context_extractor_gemini.py<br/>LLM patch]
    L -. sanitize_patch .-> P
    X --> P[policy.py<br/>merge or supersede]
    I --> G
    P --> G[(graph.py<br/>KnowledgeGraph)]
    G --> C[compressor.py<br/>collect, rank, fit budget]
    Q[Query] -.-> R[retrieval.py<br/>relevance]
    R --> C
    T[tokenizers.py] --> C
    C --> A[ACTIVE MEMORY]
    A --> M[LLM agent]
```

`memory.py` ties these together in `GraphMemoryModule`. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How it works

1. `ingest_user_turn(text)` appends the turn and goes through it sentence by sentence. Each sentence first applies its retractions ("forget Rome", "I'm no longer vegan").
2. Nearly 60 compiled rules then run on the sentence. Questions are skipped, except for rules where a question can state a fact ("Can you plan a trip to Paris?").
3. Each fact goes through the update policy. `works_at`, `location` and similar hold one value, so a new one supersedes the old. Allergies accumulate.
4. `compress(max_tokens, query)` turns the graph into items and adds whole items while they fit: health facts, then query matches, then hard constraints, commitments, context, details and background.
5. Anything left out is returned in `omitted`, and `omitted_critical` flags missing health facts or hard constraints.

## Workflows

### One agent turn

```mermaid
sequenceDiagram
    actor U as User
    participant A as Your agent
    participant M as GraphMemoryModule
    participant L as LLM
    U->>A: message
    A->>M: ingest_user_turn(message)
    M->>M: retract, extract, merge or supersede
    A->>M: agent_context(query=message, max_tokens=200)
    M-->>A: active memory + recent messages
    A->>L: system prompt with context, message
    L-->>A: reply
    A->>M: ingest_assistant_turn(reply)
    A-->>U: reply
```

### Life of a fact

```mermaid
stateDiagram-v2
    [*] --> active: stated
    [*] --> historical: "I used to work at Acme"
    active --> superseded: a newer value arrives
    active --> invalidated: "forget Rome"
    superseded --> active: stated again
    invalidated --> active: stated again
```

Only active facts are presented as current. The others stay in the graph, and the most recent ones appear under `HISTORY` or `REJECTED`.

### Development and CI

```mermaid
flowchart LR
    B[Branch] --> C[Change + test] --> K[pytest, ruff, mypy] --> P[Pull request]
    P --> L[CI lint<br/>Ruff, mypy]
    P --> T[CI test<br/>Python 3.10 to 3.13<br/>+ offline benchmark]
    L --> R[Review]
    T --> R
    R --> M[Merge to main]
```

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request and on every push to `main`. It needs no API keys.

## Metrics

With $T_o$ original and $T_c$ compressed tokens:

$$\text{reduction} = \frac{T_o - T_c}{T_o} \times 100 \quad (T_o > 0) \qquad\qquad \text{ratio} = \frac{T_o}{T_c} \quad (T_c > 0)$$

A 5× ratio is an 80% reduction. Undefined cases return `None`. Reduction is negative when the memory is larger than a very short transcript.

$$\text{retention} = \frac{\text{gold facts found in the context}}{\text{gold facts in the conversation}}$$

Neither compression figure means much without retention: an empty context has a 100% reduction.

## Technology

| Technology | Role |
|---|---|
| Python 3.10+, standard library | Whole runtime, including the HTTP clients |
| `tiktoken` (optional) | Exact token counts for OpenAI encodings |
| `matplotlib` (optional) | Benchmark charts |
| pytest, Ruff, mypy, GitHub Actions | Development |

## Project structure

```text
graph_memory/                  the package
  memory.py                    GraphMemoryModule, the public entry point
  graph.py                     KnowledgeGraph: nodes, edges, validation, JSON
  policy.py                    when a new fact replaces an old one
  extractor.py, textutil.py    extraction rules and text helpers
  invalidation.py              retractions and rejections
  compressor.py                priorities, token budget, rendering
  retrieval.py                 query relevance
  tokenizers.py, metrics.py    token counting, compression metrics
  context_extractor_gemini.py  optional LLM extraction and patch checks
  llm_http.py, llm_openai.py, llm_gemini.py, env.py
scripts/                       chat CLI, demo, original validation suites
examples/                      basic_usage.py, agent_integration.py
benchmarks/                    datasets, baselines, scoring, results
tests/                         unit and integration tests
data/                          sample conversations
docs/                          documentation and charts
```

## Installation

```bash
git clone https://github.com/ayushkumar9122006/Context-Compression-for-AI-Agents.git
cd Context-Compression-for-AI-Agents
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # add tiktoken or plot: ".[dev,tiktoken,plot]"
python -m pytest
python -m scripts.chat_cli       # offline demo, no key needed
```

For the optional LLM features, copy `.env.example` to `.env` and add your key. `.env` is ignored by git.

## Quick start

```python
from graph_memory import GraphMemoryModule

mem = GraphMemoryModule()
mem.ingest_user_turn("I work at Acme Corp. I'm allergic to peanuts and shellfish.")
mem.ingest_assistant_turn("Noted.")
mem.ingest_user_turn("I now work at Globex. My project Atlas uses FAISS.")

print(mem.compressed_context())
```

```text
USER PROFILE
- works_at=Globex
CONSTRAINTS
- allergy=peanuts, shellfish
RELATIONS
- Atlas uses=FAISS
HISTORY (no longer current) works_at=Acme Corp
```

```python
result = mem.compress(max_tokens=30, query="Suggest a restaurant")
result.text, result.tokens, result.omitted_critical

mem.retrieve("Where does the user work?", k=3)
mem.save("session.memory.json")          # clear text, see SECURITY.md
mem = GraphMemoryModule.load("session.memory.json")
```

## Example

Real output for [`data/demo_conversation.json`](data/demo_conversation.json) from `python -m scripts.eval_demo --tokenizer tiktoken`. The user plans a trip to Paris, adds Rome, drops Rome and picks Barcelona instead.

```text
Original conversation (excerpt)
User: I'm planning a trip to Paris. Budget $1200. I'm allergic to peanuts and I can't eat shellfish.
User: Meeting in Paris on Wednesday at 3pm.
User: Also going to Rome for 2 nights.
User: Change of plans: forget Rome.
User: Actually, let's do Barcelona instead.
```

```text
Graph (excerpt)
city Rome  (invalidated)
city Paris -[has_event]-> event meeting:Paris:Wednesday:3pm
```

```text
ACTIVE MEMORY                              129 -> 77 tokens (40% fewer, 1.68x)
CONSTRAINTS
- allergy=peanuts
- dietary_avoid=shellfish
- max_activities=3
- pace=no_packed_schedule
BUDGET total=1200 spent=420 rem=780
EVENTS
- meeting:Paris:Wednesday:3pm
CITIES Barcelona, Paris
REJECTED Rome
SPENT
- hotel=420
```

This conversation is short and dense, so there is little to remove. Savings grow with the amount of talk that contains no lasting facts.

## Agent integration

Put the memory and the last few raw messages into your system prompt. The recent messages let the model follow references such as "the second one", which the graph does not store. [`examples/agent_integration.py`](examples/agent_integration.py) shows the loop with any client.

The CLI does the same with the bundled clients:

```bash
python -m scripts.chat_cli --llm openai --budget 200                  # needs OPENAI_API_KEY
python -m scripts.chat_cli --llm gemini --extract gemini              # needs GEMINI_API_KEY
```

Inside the CLI, `/memory`, `/graph`, `/tokens` and `/query <text>` inspect the state, and `/help` lists all commands.

With `--extract gemini`, the model proposes a JSON patch. Everything the user's message does not support is dropped before it reaches the graph. **These modes send the message, the memory and recent turns to the provider.** The default mode sends nothing.

## Evaluation

```bash
python -m benchmarks.evaluate       # quality: retention, updates, baselines
python -m benchmarks.performance    # local latency and throughput
```

Core set, 11 conversations, 1,389 original tokens. `truncate` and `extractive` receive the same number of tokens as the graph memory in each conversation.

| Method | Tokens | Reduction | Ratio | Fact retention | Update accuracy | Answer in top 3 lines |
|---|---:|---:|---:|---:|---:|---:|
| Full history | 1,389 | 0% | 1.00× | 100% | 0%* | 100% |
| Last 6 messages | 916 | 34% | 1.52× | 70% | 0%* | 77% |
| Keep newest text | 523 | 62% | 2.66× | 43% | 50% | 41% |
| Extractive summary | 510 | 63% | 2.72× | 59% | 25% | 61% |
| **Graph memory** | **527** | **62%** | **2.64×** | **100%** | **100%** | **95%** |

\* A transcript contains the outdated statement without marking it as outdated. A capable LLM can often resolve this from the order of messages, so read this column as "is the context unambiguous", not "would the model be wrong".

The core set is a development set: the rules were written until it passed. On the untuned stress set, retention is 5%.

![Original and current version](docs/images/before_after.png)

Local speed with 1,000 stored facts (Python 3.13, Xeon 2.10 GHz, mean of 100 runs): 0.06 ms to ingest a turn, 4.8 ms to compress, 24 ms to compress to 200 tokens.

### About earlier claims

Earlier descriptions of this project mentioned 80–90% compression and a 4×–21× throughput improvement. Neither is claimed here:

* **80–90% compression** is not typical. Core conversations range from 28% to 88%. The bundled validation scenarios show 82–99%, but most of their tokens are repeated placeholder text.
* **4×–21× throughput** has no supporting benchmark in the repository or its history. Ingestion is about as fast as before, and compression is slower than in the original version because it does more. No LLM throughput was measured.

Method, per-scenario results and caveats: [docs/EVALUATION.md](docs/EVALUATION.md).

## Limitations

* **Recall depends on phrasing.** "I'm allergic to shellfish" is stored; "shellfish sends me to the ER" is not. Do not rely on the local rules alone where a missed fact is dangerous. LLM extraction is meant to close this gap, but its accuracy has not been measured.
* English only. Names are recognised mostly by capital letters.
* No pronoun resolution ("he likes tea" is ignored) and no relative dates ("next Friday").
* Assistant messages are kept in the transcript but not extracted.
* The default token counter is approximate, within about 8% of `o200k_base` on the benchmark texts. Use `tiktoken` when a limit is strict.
* The benchmark is small, written by the project itself, and scores text matches rather than LLM answers.
* Everything is in memory for one user. Compression time grows linearly with the number of facts.

## Roadmap

* Measure LLM extraction on the stress set, and LLM answers from compressed context.
* Evaluate on a public long-conversation dataset.
* Optional embedding-based retrieval.
* Relative dates and simple pronoun resolution.

## Contributing

Contributions are welcome. Sentences that the rules miss are especially useful, because recall on free phrasing is the weakest part of the project.

1. Open an issue first for larger changes.
2. Fork the repository and create a branch: `git checkout -b fix/short-description`.
3. Install the development tools: `pip install -e ".[dev]"`.
4. Make the change and add a test. A bug fix should come with a test that failed before.
5. Run the checks that CI runs:

   ```bash
   python -m pytest
   ruff check .
   mypy
   python -m benchmarks.evaluate
   ```

6. Describe behaviour changes in [CHANGELOG.md](CHANGELOG.md) and open a pull request.

| I want to... | Start here |
|---|---|
| Report a sentence that is missed or misread | [Open an issue](https://github.com/ayushkumar9122006/Context-Compression-for-AI-Agents/issues) with the sentence and what should be stored. Invent the details; never post real conversations |
| Add an extraction rule | [Adding an extraction rule](docs/DEVELOPMENT.md#adding-an-extraction-rule) |
| Add a benchmark conversation | [docs/EVALUATION.md](docs/EVALUATION.md) |
| Report a security problem | [SECURITY.md](SECURITY.md) |

The full guide is in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

No license has been chosen yet, so default copyright applies: others may view this code but have no permission to reuse it. The maintainers need to add a `LICENSE` file before accepting outside contributions.

## Acknowledgements

Token counts were calibrated with [tiktoken](https://github.com/openai/tiktoken). The optional integrations use the [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses) and the [Gemini API](https://ai.google.dev/). Charts are drawn with [Matplotlib](https://matplotlib.org/).
