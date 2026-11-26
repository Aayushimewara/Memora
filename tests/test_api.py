import pytest
from fastapi.testclient import TestClient

from conftest import D, T0
from memora.api import create_app
from memora.memory import Memora


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MEMORA_API_KEY", raising=False)
    return TestClient(create_app(Memora()))


def msg(c, ns, text, day=0, **kw):
    return c.post(f"/v1/{ns}/messages", json={"text": text, "ts": T0 + day * D, **kw})


def test_message_to_recall_lifecycle(client):
    r = msg(c := client, "u1", "I live in Boston.", 1)
    assert r.status_code == 200 and r.json()["changes"][0]["action"] == "created"
    r2 = msg(c, "u1", "I moved to Austin.", 20).json()
    assert [x["action"] for x in r2["changes"]] == ["created", "superseded"]
    facts = c.get("/v1/u1/facts").json()
    assert [f["object"] for f in facts] == ["Austin"]
    assert len(c.get("/v1/u1/facts?history=true").json()) == 2
    assert [f["object"] for f in c.get(f"/v1/u1/facts?as_of={T0 + 5 * D}").json()] == ["Boston"]
    rec = c.post("/v1/u1/recall", json={"query": "Where do I live now?"}).json()
    assert rec["items"][0]["text"].startswith("User lives in Austin") and "<memory_context>" in rec["prompt"]
    assert len(c.get("/v1/u1/episodes").json()) == 2
    assert {n["id"] for n in c.get("/v1/u1/graph").json()["nodes"]} >= {"user", "Austin"}


def test_batch_and_consolidate(client):
    body = {"messages": [{"text": f"I love {f}.", "ts": T0 + i * D} for i, f in enumerate(["sushi", "tacos", "ramen"])] + [{"text": "I live in Rome.", "ts": T0 + 90 * D}]}
    assert len(client.post("/v1/b/messages/batch", json=body).json()) == 4
    r = client.post("/v1/b/consolidate", json={"older_than_days": 30}).json()
    assert r["archived_episodes"] == 3 and r["summaries"] == 1


def test_delete_paths_and_cascade(client):
    ep = msg(client, "d", "I live in Boston.").json()["episode_id"]
    fid = client.get("/v1/d/facts").json()[0]["id"]
    assert client.delete(f"/v1/d/facts/{fid}").status_code == 200 and client.delete(f"/v1/d/facts/{fid}").status_code == 404
    assert client.delete(f"/v1/d/episodes/{ep}").json() == {"episode": True, "facts_deleted": 0}
    assert client.delete(f"/v1/d/episodes/{ep}").status_code == 404
    msg(client, "d", "I live in Paris.")
    assert client.delete("/v1/d").json() == {"episodes": 1, "facts": 1}
    assert client.get("/v1/d/export").json() == {"episodes": [], "facts": []}


@pytest.mark.parametrize("path,body", [
    ("/v1/a/messages", {"text": ""}), ("/v1/a/messages", {"text": "x" * 8001}), ("/v1/a/messages", {"text": "hi", "role": "root"}),
    ("/v1/a/messages", {"text": "hi", "ts": -1}), ("/v1/a/messages/batch", {"messages": []}),
    ("/v1/a/recall", {"query": "x", "strategy": "nope"}), ("/v1/a/recall", {"query": "x", "budget_tokens": 1}),
    ("/v1/a/consolidate", {"older_than_days": -3}), ("/v1/bad ns/messages", {"text": "hi"}), ("/v1/a;b/recall", {"query": "x"}),
])
def test_validation_returns_422(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_namespaces_isolated_over_http(client):
    msg(client, "alice", "I live in Boston.")
    msg(client, "bob", "I live in Austin.")
    assert [f["object"] for f in client.get("/v1/alice/facts").json()] == ["Boston"]
    assert "Austin" not in str(client.post("/v1/alice/recall", json={"query": "Where do I live?"}).json())


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("MEMORA_API_KEY", "s3cret")
    assert client.get("/v1/a/facts").status_code == 401
    assert msg(client, "a", "hi").status_code == 401
    assert client.get("/v1/a/facts", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/v1/a/facts", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_llm_extractor_needs_explicit_remote_opt_in(monkeypatch):
    monkeypatch.setenv("MEMORA_EXTRACTOR", "llm")
    monkeypatch.delenv("MEMORA_ALLOW_REMOTE", raising=False)
    with pytest.raises(RuntimeError):
        create_app()


def test_dashboard_and_config(client):
    assert "Memora" in client.get("/").text
    assert "hybrid_fresh" in client.get("/api/config").json()["strategies"]


def test_tools_dispatch(mem):
    from memora.tools import TOOLS, dispatch
    assert {t["function"]["name"] for t in TOOLS} == {"recall_memory", "remember", "forget_fact"}
    assert dispatch(mem, "t", "remember", {"text": "I live in Rome."})["stored"] is True
    assert "Rome" in dispatch(mem, "t", "recall_memory", {"query": "Where do I live?"})["memories"][0]
    assert "error" in dispatch(mem, "t", "recall_memory", {}) and "error" in dispatch(mem, "t", "nope", {})
    assert "error" in dispatch(mem, "t", "forget_fact", {"fact_id": "abc"})
    assert dispatch(mem, "t", "forget_fact", {"fact_id": 999}) == {"deleted": False}


def test_agent_uses_memory_and_stores_turns(mem):
    from memora.agent import MemoryAgent
    a = MemoryAgent(mem, "t")
    a.chat("I live in Boston.", ts=T0)
    out = a.chat("Where do I live?", ts=T0 + D)
    assert any("Boston" in m for m in out["memories_used"]) and "Boston" in out["reply"]
    assert len(mem.episodes("t")) == 4
