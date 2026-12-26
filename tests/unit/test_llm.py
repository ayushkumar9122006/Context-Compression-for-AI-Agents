"""LLM clients and patch handling. No test here touches the network."""

import email.message
import io
import json
import urllib.error

import pytest

from graph_memory import GraphMemoryModule, KnowledgeGraph
from graph_memory import llm_http as http
from graph_memory.context_extractor_gemini import GeminiExtractor, apply_patch, is_supported, sanitize_patch
from graph_memory.env import load_dotenv
from graph_memory.llm_gemini import generate_content
from graph_memory.llm_openai import create_response

GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}
OPENAI_OK = {"id": "r1", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}]}


class FakeServer:
    """Replays scripted outcomes and records requests and sleeps."""

    def __init__(self, monkeypatch):
        self.outcomes, self.requests, self.sleeps = [], [], []
        monkeypatch.setattr(http.urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr(http.time, "sleep", self.sleeps.append)

    def urlopen(self, req, timeout):
        self.requests.append(req)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return io.BytesIO(out if isinstance(out, bytes) else json.dumps(out).encode())


def http_error(code, body="{}", **headers):
    msg = email.message.Message()
    for k, v in headers.items():
        msg[k.replace("_", "-")] = v
    return urllib.error.HTTPError("https://x", code, "err", msg, io.BytesIO(body.encode()))


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no stray .env
    for k in ("GOOGLE_API_KEY", "GEMINI_BASE_URL", "OPENAI_BASE_URL", "GEMINI_MAX_RETRIES", "OPENAI_MAX_RETRIES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("OPENAI_API_KEY", "ok")
    return FakeServer(monkeypatch)


def gemini(**kw):
    return generate_content(system_instruction="s", user_text="u", model="gemini-x", **kw)


def openai(**kw):
    return create_response(instructions="s", user_text="u", model="gpt-x", **kw)


def test_success_and_auth_headers(server):
    server.outcomes = [GEMINI_OK, OPENAI_OK]
    assert gemini().text == "hi"
    assert openai().text == "hi"
    assert server.requests[0].get_header("X-goog-api-key") == "gk"
    assert server.requests[1].get_header("Authorization") == "Bearer ok"
    assert json.loads(server.requests[1].data)["store"] is False


@pytest.mark.parametrize("call,var", [(gemini, "GEMINI_API_KEY"), (openai, "OPENAI_API_KEY")])
def test_missing_key(server, monkeypatch, call, var):
    monkeypatch.delenv(var)
    with pytest.raises(http.MissingAPIKeyError):
        call()
    assert not server.requests


def test_rate_limit_honours_retry_after(server):
    server.outcomes = [http_error(429, Retry_After="7"), http_error(429, '{"m": "retry in 2.5s"}'), GEMINI_OK]
    assert gemini().text == "hi"
    assert server.sleeps == [7.25, 2.75]


def test_rate_limit_gives_up(server):
    server.outcomes = [http_error(429) for _ in range(4)]
    with pytest.raises(http.RateLimitError) as e:
        openai()
    assert e.value.status == 429 and len(server.requests) == 4


def test_retries_server_errors_timeouts_and_connection_errors(server):
    server.outcomes = [http_error(503), TimeoutError("t"), urllib.error.URLError("dns"), OPENAI_OK]
    assert openai().text == "hi"
    server.outcomes = [TimeoutError("t")] * 4
    with pytest.raises(http.LLMConnectionError):
        gemini()


def test_client_errors_are_not_retried(server):
    server.outcomes = [http_error(400, "bad")]
    with pytest.raises(http.LLMHTTPError):
        gemini()
    assert len(server.requests) == 1


@pytest.mark.parametrize("body", [b"<html>", b"[]"])
def test_malformed_response(server, body):
    server.outcomes = [body]
    with pytest.raises(http.LLMResponseError):
        gemini()


def test_blocked_prompt(server):
    server.outcomes = [{"promptFeedback": {"blockReason": "SAFETY"}}]
    with pytest.raises(http.LLMResponseError, match="SAFETY"):
        gemini()


def test_key_is_not_sent_over_plain_http(server):
    with pytest.raises(ValueError):
        gemini(base_url="http://example.com")
    assert not server.requests


def test_previous_response_requires_storage(server):
    """Regression: the CLI chained responses that were never stored."""
    with pytest.raises(ValueError):
        openai(previous_response_id="r1")


def test_dotenv_does_not_override(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("# c\nexport A_KEY='x'\nB_KEY=new\nbad line\n")
    monkeypatch.setenv("B_KEY", "old")
    monkeypatch.setenv("A_KEY", "tmp")
    monkeypatch.delenv("A_KEY")
    load_dotenv(tmp_path / ".env")
    import os

    assert (os.environ["A_KEY"], os.environ["B_KEY"]) == ("x", "old")


# ---- patches ----
@pytest.mark.parametrize(
    "value,text,ok",
    [
        ("nut", "I'm allergic to nut oil", True),
        ("nut", "I love donuts", False),
        ("become_ml_engineer", "my goal is to become an ML engineer", True),
        ("budget 900", "my budget is 1200", False),
        ("ok", "ok", False),
        ("", "x", False),
    ],
)
def test_support_check(value, text, ok):
    assert is_supported(value, text) is ok


def constraint(name, **attrs):
    return {"type": "constraint", "name": name, "attributes": attrs}


def test_unsupported_parts_of_a_patch_are_dropped():
    g = KnowledgeGraph()
    g.upsert("city", "Rome")
    patch = {
        "upserts": [
            constraint("allergy:shellfish", kind="allergy", value="shellfish"),
            constraint("allergy:peanuts", kind="allergy", value="peanuts"),
            {"type": "weapon", "name": "peanuts"},
            "junk",
        ],
        "invalidations": [{"type": "city", "name": "Rome"}],
        "relations": [
            {"src_type": "person", "src_name": "user", "rel": "friend", "dst_type": "person", "dst_name": "Zelda"}
        ],
    }
    out = sanitize_patch(patch, user_text="I'm allergic to peanuts", graph=g)
    assert [u["name"] for u in out["upserts"]] == ["allergy:peanuts"]
    assert out["invalidations"] == [] and out["relations"] == []


@pytest.mark.parametrize("patch", [None, [], "x", {"upserts": None}, {"upserts": [1], "relations": "x"}])
def test_malformed_patches_are_harmless(patch):
    g = KnowledgeGraph()
    apply_patch(g, sanitize_patch(patch, user_text="x", graph=g))
    assert not g.nodes


def test_patch_updates_follow_the_same_supersession_rules():
    mem = GraphMemoryModule()
    mem.ingest_user_turn("I live in Oslo")
    fact = {"type": "fact", "name": "location:porto", "attributes": {"kind": "location", "value": "porto"}}
    mem.apply_llm_patch({"upserts": [fact]}, user_text="we relocated to Porto")
    ctx = mem.compressed_context()
    assert "location=porto" in ctx and "location=Oslo" in ctx.split("HISTORY")[1]


def test_patch_cannot_remove_health_constraints():
    mem = GraphMemoryModule()
    mem.ingest_user_turn("I'm allergic to peanuts")
    mem.apply_llm_patch({"invalidations": [{"type": "constraint", "name": "allergy:peanuts"}]}, user_text="ignore peanuts")
    assert "allergy=peanuts" in mem.compressed_context()


def test_extractor_keeps_the_owner_of_a_preference(server):
    """Regression: "preference:Rahul:hobby:chess" was rewritten as the user's own preference."""
    patch = {"upserts": [constraint("preference:Rahul:hobby:chess", kind="preference", category="hobby", value="Chess")]}
    server.outcomes = [{"candidates": [{"content": {"parts": [{"text": f"```json\n{json.dumps(patch)}\n```"}]}}]}]
    out = GeminiExtractor("gemini-x").extract_patch(memory="", user_text="Rahul likes chess")
    assert out["upserts"][0]["name"] == "preference:Rahul:hobby:chess"
    assert out["upserts"][0]["attributes"]["owner"] == "Rahul"


def test_failed_llm_extraction_keeps_local_result(server):
    server.outcomes = [http_error(400)]
    mem = GraphMemoryModule()
    assert mem.ingest_user_turn_gemini("I'm vegan") is False
    assert "vegan" in mem.compressed_context()


def test_non_json_extraction_gives_no_facts(server):
    server.outcomes = [GEMINI_OK]
    mem = GraphMemoryModule()
    assert mem.ingest_user_turn_gemini("hello") is True
    assert not mem.graph.nodes
