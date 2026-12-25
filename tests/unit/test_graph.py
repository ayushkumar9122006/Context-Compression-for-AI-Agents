import json

import pytest

from graph_memory.graph import (
    STATUS_ACTIVE,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    Edge,
    GraphIntegrityError,
    KnowledgeGraph,
)


@pytest.fixture
def g():
    return KnowledgeGraph()


def test_upsert_deduplicates_by_normalised_name(g):
    a = g.upsert("city", "New York", data={"nights": 2})
    b = g.upsert("city", "  new   YORK ", data={"visited": True})
    assert a is b
    assert len(g.nodes) == 1
    assert a.data == {"nights": 2, "visited": True}


def test_same_name_different_type_is_a_different_node(g):
    assert g.upsert("city", "Paris").id != g.upsert("person", "Paris").id


def test_non_unique_nodes_accumulate(g):
    g.add_expense(amount=5, description="taxi")
    g.add_expense(amount=5, description="taxi")
    assert g.compute_budget_state()["spent"] == 10


def test_update_keeps_status_unless_given(g):
    node = g.upsert("city", "Rome", status=STATUS_INVALIDATED)
    g.upsert("city", "Rome")
    assert node.status == STATUS_INVALIDATED
    g.upsert("city", "Rome", status=STATUS_ACTIVE)
    assert node.is_active


def test_unknown_status_is_rejected(g):
    with pytest.raises(ValueError):
        g.upsert("city", "Rome", status="maybe")


def test_duplicate_edge_is_stored_once(g):
    a, b = g.upsert("project", "Atlas"), g.upsert("technology", "FAISS")
    g.add_edge(a.id, "uses", b.id)
    g.add_edge(a.id, "uses", b.id)
    assert g.edges_out[a.id] == [Edge(a.id, "uses", b.id)]
    assert list(g.out_neighbors(a.id, "uses")) == [b.id]


def test_edge_needs_existing_endpoints(g):
    a = g.upsert("city", "Rome")
    with pytest.raises(KeyError):
        g.add_edge(a.id, "x", "missing")


def test_exclusive_edge_supersedes_previous_target(g):
    u, a, b = g.upsert("person", "user"), g.upsert("organization", "A"), g.upsert("organization", "B")
    old = g.add_edge(u.id, "works_at", a.id, exclusive=True)
    g.add_edge(u.id, "works_at", b.id, exclusive=True)
    assert g.edge_info[old].status == STATUS_SUPERSEDED
    assert list(g.out_neighbors(u.id, "works_at")) == [b.id]


def test_remove_node_leaves_no_dangling_references(g):
    a, b = g.upsert("city", "A"), g.upsert("event", "B")
    g.add_edge(a.id, "has_event", b.id)
    g.add_edge(b.id, "in_city", a.id)
    c = g.upsert("city", "C")
    g.set_status(c, STATUS_SUPERSEDED, superseded_by=a)
    g.remove_node(a.id)
    assert g.validate() == []
    assert not g.edge_info
    assert c.superseded_by is None
    assert g.find_by_type_name("city", "A") is None


def test_validate_reports_corruption(g):
    a, b = g.upsert("city", "A"), g.upsert("city", "B")
    g.add_edge(a.id, "near", b.id)
    del g.nodes[b.id]
    problems = " ".join(g.validate())
    assert "dangling edge" in problems and "stale" in problems


def test_cascade_follows_ownership_only(g):
    city, act = g.upsert("city", "Rome"), g.upsert("activity", "Colosseum")
    event, user = g.upsert("event", "meeting"), g.upsert("person", "user")
    g.add_edge(city.id, "has_activity", act.id)
    g.add_edge(city.id, "has_event", event.id)
    g.add_edge(city.id, "visited_by", user.id)
    assert g.invalidate_subtree(entity_name="Rome") == 2
    assert not city.is_active and not act.is_active
    assert event.is_active and user.is_active


def test_unknown_city_is_remembered_as_rejected(g):
    assert g.invalidate_subtree(entity_name="Rome") == 1
    assert g.find_by_type_name("city", "Rome").status == STATUS_INVALIDATED


@pytest.mark.parametrize("first,second", [(900, 1200), (1200, 900), (1200, 300)])
def test_latest_budget_wins(g, first, second):
    """Regression: budgets were compared as strings, so 900 beat 1200."""
    g.set_budget_total(first)
    g.set_budget_total(second)
    assert g.compute_budget_state()["total"] == second


def test_budget_can_return_to_an_earlier_value(g):
    for total in (500, 800, 500):
        g.set_budget_total(total)
    assert g.compute_budget_state()["total"] == 500
    assert len(g.query("constraint", status=STATUS_ACTIVE)) == 1


def _sample():
    g = KnowledgeGraph()
    g.current_turn = 3
    a, b = g.upsert("person", "Zoë", data={"x": [1, "é"]}), g.upsert("organization", "Acme")
    g.add_edge(a.id, "works_at", b.id)
    g.add_expense(amount=2.5, description="tea", city="Oslo")
    g.set_budget_total(10)
    g.set_budget_total(20)
    return g


def test_json_round_trip_preserves_everything(tmp_path):
    g = _sample()
    g.save(tmp_path / "g.json")
    h = KnowledgeGraph.load(tmp_path / "g.json")
    assert h.to_dict() == g.to_dict()
    assert h.find_by_type_name("person", "zoë").sources == [3]
    before = len(h.nodes)
    h.upsert("person", "Zoë")
    assert len(h.nodes) == before


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d.pop("schema_version"),
        lambda d: d["nodes"].pop(0),
        lambda d: d["edges"].append(d["edges"][0]),
        lambda d: d["nodes"].append(d["nodes"][0]),
        lambda d: d["nodes"][0].update(status="bogus"),
        lambda d: d["nodes"][0].pop("name"),
        lambda d: d.update(edges="nope"),
    ],
)
def test_inconsistent_files_are_rejected(corrupt):
    raw = json.loads(json.dumps(_sample().to_dict()))
    corrupt(raw)
    with pytest.raises(GraphIntegrityError):
        KnowledgeGraph.from_dict(raw)


def test_non_json_file_is_rejected(tmp_path):
    (tmp_path / "x").write_text("nope")
    with pytest.raises(GraphIntegrityError):
        KnowledgeGraph.load(tmp_path / "x")
