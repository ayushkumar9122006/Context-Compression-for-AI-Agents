# Changelog

## Unreleased

### Fixed

* A retraction in the same message as the fact was ignored: "I work at Google. I left Google." still listed Google. Messages are now processed sentence by sentence.
* "I prefer coffee" after "I prefer tea over coffee" kept both comparisons.
* "I quit my job at Acme" did not end the employment.
* Names with an apostrophe, hyphen or accent were cut or missed: "O'Brien" was stored as "O".
* A budget of 0 was not shown, and reducing a budget could make it negative.
* CLI: `/forget` turned unknown words into rejected cities, and invalid `--budget` or `--tokenizer` values and non-text files given to `/load` caused a traceback.

### Added

* README: screenshots, workflow diagrams and contribution steps.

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
