# Security and privacy

## Reporting a problem

Please use **Report a vulnerability** on the repository's Security tab if it is available. Otherwise open an issue that says only that you have a security report, without details, so that a private channel can be arranged. Please do not include real conversation data.

## Where conversation data goes

| Mode | Sent to a provider |
|---|---|
| Default (`--llm rule --extract regex`), examples, tests, benchmarks | Nothing |
| `--llm openai` | Your message, the compressed memory and recent turns, to OpenAI, with `store: false` |
| `--llm gemini` or `gemma` | The same, to Google |
| `--extract gemini` or `gemma`, `ingest_user_turn_gemini` | Your message and the full compressed memory, to Google |

The memory can include health information, names, employers and spending. The provider's own terms decide how long it keeps the data.

## Stored data

* Memory lives in the process. It is written to disk only by `save`, as **unencrypted JSON** that includes the transcript. `*.memory.json` is ignored by git.
* Superseded and rejected facts stay in the graph. Use `KnowledgeGraph.remove_node` to erase one, and remove the sentence from `raw_history` too.
* Logs contain provider, status, retry timing and stack traces of failing rules, not message text. Provider error text is included in exceptions, cut to 500 characters.

## Protections

* API keys come from the environment or `.env`, which git ignores. They are sent in headers, only over HTTPS or to localhost.
* Files are loaded as JSON and checked for consistency.
* Stored values are reduced to one line of at most 200 characters, so a value cannot add its own section to the memory block.
* Tool output cannot write facts about the user.
* LLM patches are checked against the user's message and cannot remove health constraints.
* Sentence length is capped, which bounds the regex work per sentence.

## Known limits

* **Prompt injection is reduced, not solved.** The text of a stored fact still reaches the model. Treat memory as data in your prompt, and do not let model output trigger sensitive actions unchecked.
* There is no authentication, encryption or separation of users. Keep one `GraphMemoryModule` per user.
* Extraction can miss facts. Do not use this as the only safeguard for medical or dietary information.
