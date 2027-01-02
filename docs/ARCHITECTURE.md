# Architecture

## Components

| Module | Responsibility | Depends on |
|---|---|---|
| `graph.py` | Nodes, edges, indexes, status, budget arithmetic, validation, JSON | nothing |
| `policy.py` | Which facts hold one value, and what a new value does to the old one | graph |
| `textutil.py` | Sentence, clause and name parsing, money | nothing |
| `invalidation.py` | Retractions, rejections, replacements | graph, policy |
| `extractor.py` | Nearly 60 regex rules and their handlers | graph, policy, invalidation |
| `compressor.py` | Graph to items, priorities, token budget, rendering | graph, retrieval, tokenizers |
| `retrieval.py` | Relevance of items to a query | nothing at run time |
| `tokenizers.py`, `metrics.py` | Token counts, reduction, ratio | nothing |
| `context_extractor_gemini.py` | LLM prompt, patch sanitising, patch application | policy, LLM client |
| `llm_http.py`, `llm_openai.py`, `llm_gemini.py`, `env.py` | HTTP with retries, provider formats, `.env` | nothing |
| `memory.py` | `GraphMemoryModule`, the facade | all of the above |

The core works without any LLM. The provider modules are plain functions: two providers do not justify an abstraction layer.

## Graph representation

This is a real directed property graph, not a dictionary of facts.

* **Node**: UUID, `type`, `name`, `status`, `data` attributes, timestamps, a monotonic sequence number, `sources` (turn indices), `status_reason` and `superseded_by`.
* **Edge**: `(src, rel, dst)`, hashable, with a separate `EdgeInfo` holding status, sequence number and sources.
* **Indexes**: `(type, normalised name)` to id, type to ids, adjacency lists in both directions.

Relations between entities are edges: `user -works_at-> Globex`, `Atlas -uses-> FAISS`, `user -brother-> Rahul`, `Paris -has_event-> meeting`. Simple attributes of the user, such as `location=Oslo` or `allergy=peanuts`, are typed nodes with a `kind` and a `value`. They are not connected to the user node, because there is one user per graph.

### Status

| Status | Meaning | Shown as |
|---|---|---|
| `active` | Believed true now | its section |
| `superseded` | Replaced by a newer value | `HISTORY` |
| `historical` | Stated as past ("I used to work at …") | `HISTORY` |
| `invalidated` | Rejected or retracted by the user | cities and places under `REJECTED`, others hidden |

Uncertainty is an attribute, not a status: `certainty="unconfirmed"` is rendered as `(unconfirmed)` and removed when the user restates the fact without hedging.

## Life of a fact

```mermaid
stateDiagram-v2
    [*] --> active: stated
    [*] --> historical: stated as past
    active --> active: repeated (source turn added)
    active --> superseded: newer value, or like/dislike flips
    active --> invalidated: rejected or retracted
    superseded --> active: stated again
    invalidated --> active: stated again
```

Nothing is deleted automatically. `KnowledgeGraph.remove_node` erases a node and its edges when data must go.

## One turn

1. `add_turn` appends the message and sets `graph.current_turn`, which new facts record as their source.
2. The turn is processed sentence by sentence. In each, `check_invalidation` runs first, so that "forget Rome, let's do Oslo instead" rejects before it adds.
3. `extract_entities` then runs the rules on the same sentence.
4. Optionally, `ingest_user_turn_gemini` asks a model for a patch and applies the supported parts through the same policy. If the call fails, the local result stands.

Assistant turns are stored but not extracted. Tool turns may add activities only, because tool output is untrusted and does not speak for the user.

## Design decisions

* **Health facts are protected.** "Forget nuts" and LLM patches cannot remove an allergy. Only an explicit "I'm not allergic to nuts" can.
* **Cascades follow ownership.** Invalidating a city spreads along `has_*` edges only and stops at events, expenses, constraints and people.
* **"Instead" is resolved narrowly.** It replaces the city rejected in the last exchange, or the one named after "instead of". Only without either does it replace the active cities.
* **JSON, not pickle.** Loading a file cannot run code, and an inconsistent file is refused.

## Agent context

`agent_context()` returns the memory followed by recent raw messages. The memory carries long-term facts; recent messages carry references and tone. The CLI builds its system prompt the same way and leaves the current message out of the recent ones.
