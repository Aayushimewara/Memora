import pytest

from conftest import D, T0
from memora.memory import Memora


def val(mem, ns="t", **kw):
    return sorted((f.subject, f.predicate, f.object, f.status) for f in mem.facts(ns, **kw))


def test_new_value_supersedes_old(mem):
    mem.add("t", "I live in Boston.", ts=T0)
    r = mem.add("t", "I moved to Austin.", ts=T0 + 10 * D)
    assert [c.action for c in r.changes] == ["created", "superseded"]
    assert val(mem) == [("user", "lives_in", "Austin", "active")]
    old = mem.facts("t", include_history=True)[0]
    assert (old.object, old.status, old.valid_to) == ("Boston", "superseded", T0 + 10 * D)


def test_restating_same_value_reinforces(mem):
    mem.add("t", "I live in Boston.", ts=T0)
    r = mem.add("t", "I live in BOSTON.", ts=T0 + D)   # case-insensitive match
    f = mem.facts("t")
    assert r.changes[0].action == "reinforced" and len(f) == 1 and f[0].evidence == 2 and f[0].confidence > 0.9
    assert len(f[0].sources) == 2


def test_multi_valued_accumulate(mem):
    mem.add("t", "I love sushi.", ts=T0)
    mem.add("t", "I love tacos.", ts=T0 + D)
    assert [f.object for f in mem.facts("t")] == ["sushi", "tacos"]


def test_retraction_closes_fact(mem):
    mem.add("t", "I work at Initech.", ts=T0)
    mem.add("t", "I no longer work at Initech.", ts=T0 + 5 * D)
    assert mem.facts("t") == []
    f = mem.facts("t", include_history=True)[0]
    assert f.status == "retracted" and f.valid_to == T0 + 5 * D
    assert mem.add("t", "I no longer work at Nowhere.", ts=T0 + 6 * D).changes[0].action == "noop"


def test_dislike_closes_like(mem):
    mem.add("t", "I love cilantro.", ts=T0)
    mem.add("t", "I hate cilantro.", ts=T0 + D)
    assert val(mem) == [("user", "dislikes", "cilantro", "active")]


def test_out_of_order_arrival_becomes_history(mem):
    mem.add("t", "I live in Austin.", ts=T0 + 20 * D)           # newest value arrives first
    r = mem.add("t", "I live in Boston.", ts=T0 + 5 * D)        # older statement arrives late
    assert r.changes[0].action == "historical"
    assert val(mem) == [("user", "lives_in", "Austin", "active")]   # current value unchanged
    boston = [f for f in mem.facts("t", include_history=True) if f.object == "Boston"][0]
    assert boston.valid_to == T0 + 20 * D


def test_as_of_queries(story):
    at = lambda d: sorted((f.subject, f.object) for f in story.facts("s", as_of=T0 + d * D, predicate="lives_in"))
    assert at(0.5) == []                                   # before anything was said
    assert at(5) == [("user", "Boston")]
    assert at(30) == [("Maya", "Dallas"), ("user", "Austin")]
    assert at(50) == [("Maya", "Denver"), ("user", "Austin")]


def test_chain_has_no_gaps_or_overlaps(story):
    h = [f for f in story.facts("s", include_history=True) if f.subject == "user" and f.predicate == "lives_in"]
    h.sort(key=lambda f: f.valid_from)
    assert all(a.valid_to == b.valid_from for a, b in zip(h, h[1:])) and h[-1].valid_to is None


def test_namespaces_are_isolated(mem):
    mem.add("a", "I live in Boston.", ts=T0)
    mem.add("b", "I live in Austin.", ts=T0)
    assert [f.object for f in mem.facts("a")] == ["Boston"]
    assert mem.recall("a", "Where do I live?", "bm25").items[0].text.endswith("Boston.")
    assert all("Austin" not in i.text for i in mem.recall("a", "Where do I live?", "hybrid").items)


@pytest.mark.parametrize("kwargs", [
    {"text": ""}, {"text": "   "}, {"text": "x" * 9000}, {"text": "hi", "role": "root"},
    {"text": "hi", "ts": float("nan")}, {"text": "hi", "ts": -5}, {"text": "hi", "ts": 9e12},
])
def test_input_validation(mem, kwargs):
    with pytest.raises(ValueError):
        mem.add("t", **kwargs)


@pytest.mark.parametrize("ns", ["", "a b", "../x", "a/b", "x" * 65, "ns;drop"])
def test_bad_namespaces(mem, ns):
    with pytest.raises(ValueError):
        mem.add(ns, "hi")


def test_only_user_messages_create_facts(mem):
    r = mem.add("t", "I live in Paris.", role="assistant")
    assert r.changes == [] and mem.facts("t") == []     # assistant text is not trusted as a source of facts


def test_add_is_atomic_when_extraction_apply_fails(mem, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db error")
    monkeypatch.setattr(Memora, "_apply", boom)
    with pytest.raises(RuntimeError):
        mem.add("t", "I live in Paris.")
    assert mem.episodes("t") == []                      # the episode insert was rolled back too
