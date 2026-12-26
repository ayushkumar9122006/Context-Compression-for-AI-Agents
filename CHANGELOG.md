# Changelog

## 0.2.0

### Fixed

* Budget: `$900` followed by `$1200` reported 900, because values were compared as text.
* Allergies: only the first of a list was stored, and only one was shown. "I'm not allergic to nuts" stored an allergy to nuts.
* Expenses: "Booked 3 nights for $90" was recorded as $3. Limits and wishes are no longer counted.
* "Don't forget to pack sunscreen" rejected a city called "to pack sunscreen", and "I'm going to sleep early" added one.
* A rejected city stayed rejected when the user chose it again. "Let's do pizza instead" cancelled every city.
* Other people's preferences were listed as the user's own.
* The token estimate undercounted compressed output by about 30%.
* The OpenAI CLI mode chained responses that were never stored.
* Tool messages were labelled as user messages.
* Repeated statements created duplicate nodes.

### Added

* Superseded and historical facts, provenance, edge status, graph validation and JSON persistence.
* Employers, tools used by projects, courses, deadlines, moves and facts about other people.
* Token budgets, documented priorities, a report of omitted items, query-aware compression and retrieval.
* Retries, timeouts and typed errors for both LLM clients, and stricter checks of LLM patches.
* Offline benchmark with baselines, tests, CI and documentation.
* CLI commands, `--budget`, `--recent-turns`, `--tokenizer` and `--extract-model`.

### Changed

* Output format, see [docs/API.md](docs/API.md#changes-from-the-original-version).
* Tool output may only add activities.

### Removed

* The Windows virtual environment that had been committed.
