"""Use the memory in your own agent loop.

``call_llm`` is a stub so that this runs offline. Replace it with any client, for example
``graph_memory.llm_openai.create_response`` or ``graph_memory.llm_gemini.generate_content``.

    python -m examples.agent_integration
"""

from graph_memory import GraphMemoryModule


def call_llm(system: str, user: str) -> str:
    return f"(stub reply; the system prompt had {len(system)} characters)"


def main() -> None:
    mem = GraphMemoryModule(max_context_tokens=200)
    for user in ("I'm vegetarian and I live in Oslo.", "Budget is $500.", "Where should I eat tonight?"):
        mem.ingest_user_turn(user)  # updates the graph; the message itself is sent as `user` below
        memory = mem.compressed_context(query=user)
        recent = "\n".join(mem.raw_history[-5:-1])
        reply = call_llm(system=f"MEMORY\n{memory}\n\nRECENT MESSAGES\n{recent}", user=user)
        mem.ingest_assistant_turn(reply)
        print(f"You: {user}\nBot: {reply}")
    print("\nFinal memory:\n" + mem.compressed_context())


if __name__ == "__main__":
    main()
