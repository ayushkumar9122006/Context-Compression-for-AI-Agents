"""Minimal use of the memory engine. Runs offline: python -m examples.basic_usage"""

from graph_memory import GraphMemoryModule


def main() -> None:
    mem = GraphMemoryModule()
    mem.ingest_user_turn("I work at Acme Corp as a backend engineer. I'm allergic to peanuts and shellfish.")
    mem.ingest_assistant_turn("Noted. What are you working on?")
    mem.ingest_user_turn("My project Atlas uses FAISS and PostgreSQL. Budget is $900.")
    mem.ingest_assistant_turn("A common pairing. Remember to keep the two in sync when you delete records.")
    mem.ingest_user_turn("Good news, I now work at Globex. My budget is $1200 now.")

    print(mem.compressed_context())

    print("\nReport:", mem.compression_report())

    print("\nWithin 30 tokens, for a question about food:")
    result = mem.compress(max_tokens=30, query="Suggest a restaurant")
    print(result.text)
    print(f"[{result.tokens} tokens, {len(result.omitted)} items omitted, {len(result.omitted_critical)} critical]")

    print("\nWhere does the user work?")
    for hit in mem.retrieve("Where does the user work?", k=2):
        print(f"  {hit.score:.2f}  {hit.item.section}: {hit.item.key} {hit.item.text}")

    budget = mem.graph.find_by_type_name("constraint", "budget_total:1200")
    assert budget is not None
    print("\nSource of the budget:", mem.provenance(budget))


if __name__ == "__main__":
    main()
