"""Whole-system checks: bundled scripts, the CLI, the examples and the benchmark."""

import random

import pytest

from benchmarks import baselines, evaluate
from benchmarks.scenarios import load_dataset, make_long_conversation
from benchmarks.scoring import score
from examples import agent_integration, basic_usage
from graph_memory import GraphMemoryModule, KnowledgeGraph
from graph_memory.tokenizers import DEFAULT_COUNTER
from scripts import chat_cli, eval_demo, general_validation_suite, validation_suite


@pytest.mark.parametrize("main", [validation_suite.main, general_validation_suite.main])
def test_original_validation_suites_pass(main, capsys):
    assert main() == 0


@pytest.mark.parametrize("main", [basic_usage.main, agent_integration.main])
def test_examples_run(main, capsys):
    main()
    assert capsys.readouterr().out


def test_eval_demo(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["eval_demo", "--budget", "30"])
    eval_demo.main()
    out = capsys.readouterr().out
    assert "allergy=peanuts" in out and "Omitted" in out


def run_cli(monkeypatch, capsys, lines, *args):
    it = iter(lines)
    monkeypatch.setattr("builtins.input", lambda _: next(it))
    monkeypatch.setattr("sys.argv", ["chat_cli", *args])
    chat_cli.main()
    return capsys.readouterr().out


def test_cli_session(monkeypatch, capsys, tmp_path):
    f = tmp_path / "s.memory.json"
    out = run_cli(
        monkeypatch, capsys,
        ["I'm allergic to nuts. My project Atlas uses FAISS", "/memory", "/graph", "/tokens", "/query Atlas",
         f"/save {f}", f"/load {f}", "/load missing", "/nope", "exit"],
    )  # fmt: skip
    for expected in ("allergy: nuts", "-[uses]->", "ratio=", "Atlas uses=FAISS", "Loaded", "Could not load", "Commands:"):
        assert expected in out


def test_cli_falls_back_when_the_api_is_unavailable(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "OPENAI_API_KEY is not set" in run_cli(monkeypatch, capsys, ["hello", "exit"], "--llm", "openai")


@pytest.mark.parametrize("name", ["core", "stress"])
def test_gold_labels_are_valid(name):
    """The full transcript must contain every gold fact, otherwise the label is wrong."""
    for sc in load_dataset(name):
        s = score("\n".join(sc.transcript), sc)
        assert s["retention"] == 1 and s["entity_recall"] in (1, None) and s["query_hit3"] == 1, sc.id


def test_benchmark_is_deterministic_and_does_not_regress():
    a, b = evaluate.run(), evaluate.run()
    assert a == b
    graph = next(r for r in a["core"]["aggregate"] if r["method"] == "graph_memory")
    assert graph["retention"] >= 0.95 and graph["update_accuracy"] == 1 and graph["false_memories"] == 0
    assert all(r["over_budget"] == 0 for r in a["budget_sweep"])


def test_scoring_detects_missing_and_stale_facts():
    sc = next(s for s in load_dataset("core") if s.id == "job_change")
    good = "works_at=Globex\nlocation=Denver\nHISTORY (no longer current) works_at=Acme; location=Boston"
    assert score(good, sc)["update_accuracy"] == 1
    assert score("works_at=Globex\nworks_at=Acme\nlocation=Denver", sc)["update_accuracy"] == 0.5
    assert score("", sc)["retention"] == 0


def test_baselines_respect_the_limit():
    lines = make_long_conversation(50).transcript
    for limit in (0, 10, 100):
        assert DEFAULT_COUNTER.count(baselines.truncate_tail(lines, limit, DEFAULT_COUNTER)) <= limit
        assert DEFAULT_COUNTER.count(baselines.extractive_summary(lines, limit, DEFAULT_COUNTER)) <= limit


def test_random_input_keeps_the_graph_consistent():
    rng = random.Random(0)
    words = [w for d in ("core", "stress") for s in load_dataset(d) for _, t in s.turns for w in t.split()]
    words += ["budget", "$", "forget", "instead", "let's do", "\n", "🙂", ":", "allergic to"]
    for _ in range(60):
        mem = GraphMemoryModule()
        for _ in range(12):
            mem.ingest_user_turn(" ".join(rng.choice(words) for _ in range(rng.randint(0, 40))))
        assert mem.graph.validate() == []
        limit = rng.randint(0, 200)
        assert mem.compress(max_tokens=limit).tokens <= limit
        clone = GraphMemoryModule(graph=KnowledgeGraph.from_dict(mem.graph.to_dict()))
        assert clone.compressed_context() == mem.compressed_context()


@pytest.mark.parametrize("args", [["--budget", "-5"], ["--tokenizer", "nope"]])
def test_cli_rejects_bad_options(monkeypatch, capsys, args):
    with pytest.raises(SystemExit) as e:
        run_cli(monkeypatch, capsys, [], *args)
    assert e.value.code == 2


def test_cli_forget_keeps_health_facts_and_survives_binary_files(monkeypatch, capsys, tmp_path):
    f = tmp_path / "bad.json"
    f.write_bytes(b"\xff\xfe")
    out = run_cli(
        monkeypatch, capsys,
        ["I'm allergic to peanuts. I'm going to Rome.", "/forget peanuts", "/forget Rome", f"/load {f}", "/memory", "exit"],
    )  # fmt: skip
    assert "0 node(s) invalidated" in out and "1 node(s) invalidated" in out and "Could not load" in out
    memory_block = out.split("ACTIVE MEMORY")[1]
    assert "allergy: peanuts" in memory_block and "- Rome" in memory_block.split("REJECTED")[1]
