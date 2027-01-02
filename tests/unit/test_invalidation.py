import pytest
from test_extraction import memory, names, targets, values


def test_job_change_keeps_history():
    mem = memory("I work at Acme.", "I now work at Globex.")
    assert targets(mem, "person", "user", "works_at") == {"Globex"}
    current, history = mem.compressed_context().split("HISTORY")
    assert "Globex" in current and "Acme" not in current
    assert "works_at=Acme" in history


def test_past_statement_does_not_replace_current_fact():
    mem = memory("I work at Globex. I live in Oslo.", "I used to work at Acme. I used to live in Rome.")
    assert targets(mem, "person", "user", "works_at") == {"Globex"}
    assert values(mem, "location", "fact") == {"Oslo"}
    assert values(mem, "location", "fact", "historical") == {"Rome"}


def test_leaving_without_replacement():
    mem = memory("I work at Acme. I live in Oslo.", "I quit Acme.", "I no longer live in Oslo.")
    assert targets(mem, "person", "user", "works_at") == set()
    assert not values(mem, "location", "fact")


def test_like_and_dislike_flip():
    mem = memory("I like coffee.", "I don't like coffee anymore.")
    assert values(mem, "preference") == set() and values(mem, "aversion") == {"coffee"}
    mem.ingest_user_turn("I like coffee")
    assert values(mem, "preference") == {"coffee"} and values(mem, "aversion") == set()


def test_deadlines_are_updated_per_subject():
    mem = memory("My report is due on March 14. My essay is due on May 2.", "The report deadline is March 21 now.")
    assert values(mem, "deadline", "fact") == {"March 21", "May 2"}


def test_explicit_health_retraction():
    mem = memory("I'm allergic to nuts and eggs. I'm vegan.", "I'm not allergic to eggs. I'm no longer vegan.")
    assert values(mem, "allergy") == {"nuts"}
    assert not values(mem, "diet")


def test_forget_does_not_remove_health_constraints():
    assert values(memory("I'm allergic to nuts", "forget nuts"), "allergy") == {"nuts"}


def test_forget_rejects_and_a_later_mention_restores():
    mem = memory("I'm planning a trip to Rome.", "Forget the Rome trip.")
    assert names(mem, "city") == set() and names(mem, "city", "invalidated") == {"Rome"}
    assert "REJECTED Rome" in mem.compressed_context()
    mem.ingest_user_turn("Actually I am going to Rome after all")
    assert names(mem, "city") == {"Rome"}


@pytest.mark.parametrize("text", ["Don't forget to pack sunscreen", "Forget it, never mind", "Never forget Paris", "I forget"])
def test_forget_idioms_are_ignored(text):
    assert not memory(text).graph.nodes


def test_instead_replaces_the_plan():
    mem = memory("Trip to Bali", "Scratch Bali entirely. Let's do Switzerland instead.")
    assert names(mem, "city") == {"Switzerland"}


def test_instead_after_a_rejection_keeps_other_cities():
    mem = memory("Trip to Paris", "Also going to Rome for 2 nights", "Forget Rome.", "Let's do Barcelona instead.")
    assert names(mem, "city") == {"Paris", "Barcelona"}


def test_instead_of_names_what_is_replaced():
    mem = memory("Trip to Paris and Rome", "Let's go to Oslo instead of Rome")
    assert names(mem, "city") == {"Paris", "Oslo"}


def test_instead_with_a_non_place_does_not_cancel_the_trip():
    assert names(memory("Trip to Paris", "Let's do pizza instead"), "city") == {"Paris"}


def test_provenance_points_to_the_source_turns():
    mem = memory("Hello there", "I'm vegan", "As I said, I'm vegan")
    (node,) = mem.graph.query("constraint")
    assert node.sources == [1, 2]
    assert mem.provenance(node)[0] == "User: I'm vegan"


def test_retraction_later_in_the_same_turn():
    mem = memory("I work at Google. I left Google. I'm going to Rome. Forget Rome.")
    assert targets(mem, "person", "user", "works_at") == set()
    assert not names(mem, "city")


def test_quitting_a_job_at_an_employer():
    assert targets(memory("I work at Acme.", "I quit my job at Acme."), "person", "user", "works_at") == set()


@pytest.mark.parametrize("text", ["Actually I prefer coffee.", "I prefer coffee over tea."])
def test_reversed_comparison_replaces_the_old_one(text):
    context = memory("I prefer tea over coffee.", text).compressed_context()
    assert "coffee (over tea)" in context and "tea (over coffee)" not in context


def test_liking_the_other_option_is_not_a_reversal():
    assert "tea (over coffee)" in memory("I prefer tea over coffee.", "I like coffee.").compressed_context()
