# Contributing

1. Open an issue first for larger changes.
2. Set up the project as described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
3. Add tests. A bug fix should come with a test that failed before.
4. Run `python -m pytest`, `ruff check .` and `mypy`.
5. Describe behaviour changes in `CHANGELOG.md`.

Useful contributions:

* Sentences the extractor misses or misreads, with what should be stored. Please invent the details; never post real conversations.
* Independently written benchmark conversations.
* Measurements with real LLMs, including the model, date and settings.

Performance and quality claims need a command that reproduces them.
