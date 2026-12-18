"""Embeddings (Stage 2/3). A deterministic concept-table embedder stands in for a real sentence model so the tests
check plumbing (incremental storage, isolation, deletion, thresholds, fusion), not the quality of any real model."""
import sys

import numpy as np
import pytest

from memora.embed import DEFAULT_ST_MODEL, SentenceTransformerEmbedder, embedder_from_env
from memora.memory import Memora

D, T0 = 86400.0, 1735689600.0
CONCEPTS = {
    "residence": "live lives living reside resides residing moved relocated settled home town city address".split(),
    "employer": "work works working employer company job hired".split(),
    "pet": "dog cat parrot pet named".split(),
}
WORD2C = {w: c for c, ws in CONCEPTS.items() for w in ws}
CNAMES = list(CONCEPTS)


class ConceptEmbedder:
    """Maps words to a few shared concepts, so 'reside' and 'live' are similar (unlike a lexical hash)."""
    name, persist, min_cosine = "fake-concepts", True, 0.3

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        m = np.zeros((len(texts), len(CNAMES)), np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().replace(".", " ").replace("?", " ").split():
                if w in WORD2C:
                    m[r, CNAMES.index(WORD2C[w])] += 1
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)

    @property
    def embedded(self):
        return sum(len(c) for c in self.calls)


def emb_rows(mem, ns=None):
    q, a = "SELECT kind, item_id, model FROM embeddings", ()
    if ns:
        q, a = q + " WHERE ns=?", (ns,)
    return sorted(tuple(r) for r in mem.store.conn.execute(q, a))


@pytest.fixture
def emb():
    return ConceptEmbedder()


@pytest.fixture
def mem(emb):
    m = Memora(embedder=emb)
    for d, t in [(0, "I live in Boston."), (3, "Can you recommend a podcast?"), (20, "I just moved to Austin."), (25, "I work at Initech.")]:
        m.add("s", t, ts=T0 + d * D)
    return m


# ------------------------------------------------------------- storage & incrementality
def test_vectors_are_stored_and_only_new_messages_are_embedded(mem, emb):
    mem.index("s")
    assert emb.embedded == 4 and len(emb_rows(mem)) == 4
    mem.add("s", "I have a dog named Biscuit.", ts=T0 + 30 * D)
    before = emb.embedded
    mem.index("s")
    assert emb.calls[-1] == ["I have a dog named Biscuit."] and emb.embedded == before + 1 and len(emb_rows(mem)) == 5


def test_vectors_survive_a_restart_without_re_embedding(tmp_path):
    path, e1 = str(tmp_path / "m.db"), ConceptEmbedder()
    m1 = Memora(path, embedder=e1)
    m1.add("s", "I live in Boston.", ts=T0)
    m1.index("s")
    e2 = ConceptEmbedder()
    m2 = Memora(path, embedder=e2)
    idx = m2.index("s")
    assert e2.embedded == 0 and idx.vectors.shape == (1, len(CNAMES))
    assert m2.recall("s", "Where do I reside?", "vector", 100).items


def test_hashing_default_stores_nothing_extra():
    m = Memora()
    m.add("s", "I live in Boston.", ts=T0)
    m.index("s")
    assert emb_rows(m) == []


def test_changed_text_hash_triggers_re_embedding(mem, emb):
    mem.index("s")
    mem.store.conn.execute("UPDATE embeddings SET text_hash='bogus' WHERE item_id=1")
    mem._cache.clear()
    n = emb.embedded
    mem.index("s")
    assert emb.embedded == n + 1


def test_switching_models_re_embeds_but_never_mixes_vectors(mem):
    mem.index("s")
    other = ConceptEmbedder()
    other.name = "fake-concepts-v2"
    m2 = Memora.__new__(Memora)
    m2.__dict__.update(mem.__dict__)
    m2.embedder, m2.embedder_name, m2._cache = other, "fake-concepts-v2", {}
    m2.index("s")
    assert other.embedded == 4
    assert {r[2] for r in emb_rows(mem)} == {"fake-concepts", "fake-concepts-v2"}


# ------------------------------------------------------------- consistency on delete / isolation
def test_deleting_an_episode_removes_its_vector_and_search_hit(mem):
    mem.index("s")
    boston = [e for e in mem.episodes("s") if "Boston" in e.text][0]
    mem.forget_episode("s", boston.id)
    assert ("episode", boston.id) not in [(k, i) for k, i, _ in emb_rows(mem)]
    texts = [i.text for i in mem.recall("s", "Where do I reside?", "vector", 200).items]
    assert not any("Boston" in t for t in texts)


def test_forget_fact_and_namespace_remove_fact_and_episode_vectors(emb):
    m = Memora(embedder=emb, fact_vectors=True)
    r = m.add("a", "I live in Boston.", ts=T0)
    m.add("b", "I live in Rome.", ts=T0)
    m.fact_index("a"); m.fact_index("b"); m.index("a"); m.index("b")
    assert {k for k, _, _ in emb_rows(m, "a")} == {"fact", "episode"}
    fid = r.changes[0].fact.id
    m.forget_fact("a", fid)
    assert ("fact", fid) not in [(k, i) for k, i, _ in emb_rows(m)]
    m.forget_namespace("a")
    assert emb_rows(m, "a") == [] and emb_rows(m, "b") != []


def test_consolidation_compaction_prunes_vectors_of_deleted_messages(emb):
    m = Memora(embedder=emb)
    for d in range(0, 200, 20):
        m.add("a", "I like sushi.", ts=T0 + d * D)
    m.index("a")
    n_before = len(emb_rows(m))
    m.consolidate("a", older_than_days=60, delete_raw=True)
    m.index("a")
    assert len(emb_rows(m)) < n_before and len(emb_rows(m)) == len(m.store.episodes("a"))


def test_namespaces_are_isolated_in_vector_search(emb):
    m = Memora(embedder=emb)
    m.add("alice", "I live in Boston.", ts=T0)
    m.add("bob", "I reside in Rome.", ts=T0)
    texts = [i.text for i in m.recall("alice", "Where do I reside?", "vector", 200).items]
    assert any("Boston" in t for t in texts) and not any("Rome" in t for t in texts)
    m.recall("bob", "Where do I reside?", "vector", 200)
    pairs = m.store.conn.execute("SELECT v.ns, e.ns FROM embeddings v JOIN episodes e ON e.id=v.item_id WHERE v.kind='episode'").fetchall()
    assert len(pairs) == 2 and all(a == b for a, b in pairs)          # every stored vector is filed under its episode's namespace


# ------------------------------------------------------------- retrieval behaviour
def test_semantic_search_finds_what_lexical_search_cannot(mem):
    q = "Which town am I settled in?"          # shares no stem with "I just moved to Austin."
    assert not any("Austin" in i.text for i in mem.recall("s", q, "bm25", 200).items)
    assert any("Austin" in i.text for i in mem.recall("s", q, "vector", 200).items)


def test_min_cosine_is_configurable_per_memora(emb):
    m = Memora(embedder=emb, min_cosine=0.99)
    m.add("s", "I live in Boston and work at Initech.", ts=T0)
    assert m.recall("s", "Where do I reside?", "vector", 100).items == []
    assert Memora(embedder=emb).min_cosine == 0.3 and Memora().min_cosine == 0.12


def test_hybrid_fresh_does_not_serve_the_outdated_episode_with_real_vectors(mem):
    q = "Where do I reside?"
    hybrid = " ".join(i.text for i in mem.recall("s", q, "hybrid", 300).items)
    fresh = " ".join(i.text for i in mem.recall("s", q, "hybrid_fresh", 300).items)
    assert "Austin" in fresh and "Boston" not in fresh


def test_all_four_strategies_respect_the_token_budget(mem):
    for s in ("bm25", "vector", "hybrid", "hybrid_fresh"):
        r = mem.recall("s", "Where do I reside and work?", s, 12)
        assert r.tokens <= 12, s


def test_fact_vectors_rescue_questions_the_query_analyzer_cannot_parse(emb):
    def build(flag):
        m = Memora(embedder=emb, fact_vectors=flag)
        m.add("s", "I live in Boston.", ts=T0)
        m.add("s", "I just moved to Austin.", ts=T0 + 20 * D)
        return m
    q = "Where am I settled?"                    # no word from the analyzer's lexicon
    plain = [i for i in build(False).recall("s", q, "hybrid_fresh", 300).items if i.kind == "fact"]
    boosted = [i for i in build(True).recall("s", q, "hybrid_fresh", 300).items if i.kind == "fact"]
    assert plain == [] and [("Austin" in i.text) for i in boosted] == [True]    # and Boston (superseded) is never offered
    assert not any("Boston" in i.text for i in build(True).recall("s", q, "hybrid_fresh", 300).items if i.kind == "fact")


def test_fact_vectors_honour_as_of(emb):
    m = Memora(embedder=emb, fact_vectors=True)
    m.add("s", "I live in Boston.", ts=T0)
    m.add("s", "I just moved to Austin.", ts=T0 + 20 * D)
    items = m.recall("s", "Where was I settled?", "hybrid_fresh", 300, as_of=T0 + 5 * D).items
    assert any(i.kind == "fact" and "Boston" in i.text for i in items) and not any("Austin" in i.text for i in items)


# ------------------------------------------------------------- the sentence-transformer wrapper
class FakeST:
    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy, show_progress_bar):
        assert normalize_embeddings and convert_to_numpy
        return np.array([[3.0, 4.0] for _ in texts])


def test_sentence_transformer_wrapper_shapes_and_naming():
    e = SentenceTransformerEmbedder("x/model", model=FakeST())
    assert e.embed(["a", "b"]).dtype == np.float32 and e.embed(["a", "b"]).shape == (2, 2)
    assert e.embed([]).shape[0] == 0 and e.name == "st:x/model" and e.persist
    m = Memora(embedder=e)
    m.add("s", "I live in Boston.", ts=T0)
    assert m.index("s").vectors.shape == (1, 2) and emb_rows(m)[0][2] == "st:x/model"


def test_missing_sentence_transformers_gives_an_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match=r"memora\[embeddings\]"):
        SentenceTransformerEmbedder().embed(["x"])


def test_embedder_selection_from_env():
    assert embedder_from_env({}).name == "hashing-lexical"
    e = embedder_from_env({"MEMORA_EMBEDDER": "st", "MEMORA_MIN_COSINE": "0.4"})
    assert e.model_name == DEFAULT_ST_MODEL and e.min_cosine == 0.4      # constructing does not load the model
    assert embedder_from_env({"MEMORA_EMBEDDER": "st:BAAI/bge-small-en-v1.5"}).model_name == "BAAI/bge-small-en-v1.5"
    for bad in ({"MEMORA_EMBEDDER": "magic"}, {"MEMORA_MIN_COSINE": "abc"}):
        with pytest.raises(ValueError):
            embedder_from_env(bad)
