from conftest import D, T0


def test_dedupe_merges_duplicate_facts(mem):
    for i in range(2):  # force duplicates the normal path would reinforce, e.g. imported data
        mem.store.add_fact("t", "user", "likes", "sushi", "", T0 + i * D, None, "active", 0.7, [i + 1], 0.0)
    assert mem.consolidate("t")["merged_facts"] == 1
    f = mem.facts("t")
    assert len(f) == 1 and f[0].evidence == 2 and f[0].sources == [1, 2]


def test_compaction_archives_and_summarises(story):
    n_before = len(story.store.episodes("s"))
    stats = story.consolidate("s", older_than_days=30)
    assert stats["archived_episodes"] > 0 and stats["summaries"] > 0
    active = story.store.episodes("s")
    assert all(not (e.kind == "message" and e.ts < max(x.ts for x in active) - 30 * D) for e in active)
    assert len(story.store.episodes("s", include_archived=True)) == n_before + stats["summaries"]
    assert [f.object for f in story.facts("s", subject="user", predicate="lives_in")] == ["Austin"]      # facts untouched
    summaries = [e.text for e in active if e.kind == "summary"]
    assert any("Boston" in s for s in summaries)                                          # history survives in summaries
    assert story.add("s", "Summary of nothing. I live in Rome.", role="system", kind="summary").changes == []


def test_compaction_delete_raw_removes_text(story):
    story.consolidate("s", older_than_days=30, delete_raw=True)
    assert "I live in Boston" not in " ".join(e.text for e in story.store.episodes("s", include_archived=True))


def test_forget_episode_cascades_to_derived_facts_and_restores_old(story):
    austin_ep = [f for f in story.facts("s", subject="user", predicate="lives_in") if f.object == "Austin"][0].sources[0]
    r = story.forget_episode("s", austin_ep)
    assert r == {"episode": True, "facts_deleted": 1}
    assert [f.object for f in story.facts("s", subject="user", predicate="lives_in")] == ["Boston"]      # Boston is current again
    assert story.forget_episode("s", austin_ep)["episode"] is False


def test_forget_episode_keeps_facts_with_other_sources(mem):
    a = mem.add("t", "I live in Boston.", ts=T0).episode_id
    mem.add("t", "I live in Boston.", ts=T0 + D)
    mem.forget_episode("t", a)
    f = mem.facts("t")
    assert len(f) == 1 and f[0].evidence == 1


def test_forget_namespace_and_isolation(mem):
    mem.add("a", "I live in Boston.", ts=T0)
    mem.add("b", "I live in Austin.", ts=T0)
    assert mem.forget_namespace("a") == {"episodes": 1, "facts": 1}
    assert mem.facts("a") == [] and [f.object for f in mem.facts("b")] == ["Austin"]
    assert mem.recall("a", "Where do I live?", "bm25").items == []        # index cache must not serve deleted data


def test_export_roundtrip_shape(story):
    e = story.export("s")
    assert len(e["episodes"]) == 10 and any(f["object"] == "Boston" for f in e["facts"])


def test_graph(story):
    g = story.graph("s")
    ids = {n["id"] for n in g["nodes"]}
    assert {"user", "Maya", "Austin", "Denver", "Globex"} <= ids and "Boston" not in ids
    assert {"source": "user", "target": "Maya", "predicate": "sibling", "label": "sister"} in g["edges"]
    assert next(n for n in g["nodes"] if n["id"] == "user")["attributes"]["name"] == ["Sam"]
