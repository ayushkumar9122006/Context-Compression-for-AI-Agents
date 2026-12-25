# API

Import the main names from `graph_memory`.

## `GraphMemoryModule`

```python
GraphMemoryModule(graph=…, raw_history=…, gemini_extractor=None, max_context_tokens=None, counter=…)
```

One instance holds one user's conversation. All parameters are optional.

| Method | Description |
|---|---|
| `ingest_user_turn(text)` | Store the turn, apply retractions, extract facts |
| `ingest_assistant_turn(text)` | Store the turn only |
| `ingest_turn(role, text, *, extract=False)` | Any role. `extract=True` lets a tool turn add activities |
| `ingest_user_turn_gemini(text, *, model="gemini-2.5-flash") -> bool` | Local rules plus LLM extraction. **Sends data to Google.** `False` if the call failed |
| `apply_llm_patch(patch, *, user_text)` | Check and apply a patch from your own model |
| `add_turn(role, text)` | Append to the transcript without extraction |
| `compress(*, max_tokens=None, query=None, counter=None) -> CompressedContext` | Compress with details |
| `compressed_context(*, max_tokens=None, query=None, counter=None) -> str` | The same, text only |
| `compressed_context_verbose() -> str` | For people: everything, with source turns and warnings |
| `agent_context(*, query=None, recent_turns=4, max_tokens=None) -> str` | Memory plus recent messages. The limit covers the memory only |
| `baseline_context(*, max_turns=None) -> str` | Raw transcript |
| `retrieve(query, *, k=5) -> list[RetrievedMemory]` | Relevant items with scores, best first |
| `provenance(node) -> list[str]` | The turns that stated a fact |
| `compression_report() -> dict` | `raw_tokens`, `compressed_tokens`, `tokens_saved`, `reduction_percent`, `ratio`, `turns`, `tokenizer` |
| `save(path)`, `load(path)` | JSON in clear text. `load` raises `GraphIntegrityError` for invalid files |

To erase a fact, call `mem.graph.remove_node(node.id)`. The transcript in `mem.raw_history` still contains the original sentence and must be edited separately.

## `CompressedContext`

`text`, `tokens`, `max_tokens`, `included`, `omitted`, and `omitted_critical` for health facts and hard constraints that did not fit. Items are `MemoryItem(section, key, text, tier, seq, node_ids, sources)`; `tier` is a `Tier`.

## `KnowledgeGraph`

| Method | Description |
|---|---|
| `upsert(type, name, *, status=None, data=None, unique=True) -> Node` | Insert or update |
| `find_by_type_name(type, name)`, `find_named(name)`, `get(id)` | Lookup |
| `query(type, *, status=None, name=None)`, `iter_type(type, *, status=None)` | Sorted list, unsorted iterator |
| `set_status(node, status, *, reason=None, superseded_by=None)` | Change validity |
| `add_edge(src, rel, dst, *, status="active", exclusive=False)`, `remove_edge(edge)` | Edges |
| `edges(*, rel=None, status=None)`, `out_neighbors(src, rel=None)` | Traversal |
| `invalidate_subtree(*, entity_name, root_type="city", reason=None) -> int` | Reject an entity and what it owns |
| `remove_node(id)` | Erase a node and its edges |
| `set_budget_total(total, *, currency=None)`, `add_expense(…)`, `compute_budget_state()` | Budget |
| `validate() -> list[str]` | Integrity problems, empty if consistent |
| `to_dict()`, `from_dict(raw)`, `save(path)`, `load(path)` | Persistence |

## Token counters

`HeuristicTokenCounter()` is the default. `TiktokenCounter(encoding="o200k_base")` is exact. `get_counter("tiktoken:cl100k_base")` creates one by name. Any object with `name` and `count(text) -> int` works.

## LLM clients

```python
from graph_memory.llm_openai import create_response
from graph_memory.llm_gemini import generate_content

create_response(instructions=…, user_text=…, model=…).text
generate_content(system_instruction=…, user_text=…, model=…).text
```

Both accept `api_key`, `base_url`, `timeout`, `temperature` and `max_output_tokens`. HTTP 408, 429, 5xx, timeouts and connection errors are retried up to 3 times (`OPENAI_MAX_RETRIES`, `GEMINI_MAX_RETRIES`).

All failures derive from `graph_memory.llm_http.LLMError`: `MissingAPIKeyError`, `LLMHTTPError` (with `status`), `RateLimitError`, `LLMConnectionError` and `LLMResponseError`.

## Changes from the original version

* `compression_report()["ratio"]` is `None` instead of `inf` when the memory is empty, and token counts are integers.
* The output format changed: values of one key share a line, and other people's preferences appear only under `PEOPLE`.
* Tool turns are labelled `Tool:` instead of `User:`, and may only add activities.
