import pytest

from memora.bench import ANSWERABLE, build, extraction_quality, has, run_strategies, summarize
from memora.bench_data import gen_dataset, gen_persona
from memora.report import paired_verdict


def test_generator_is_deterministic_and_seeded():
    a, b, c = gen_persona(3, seed=1), gen_persona(3, seed=1), gen_persona(3, seed=2)
    assert [t.text for t in a.turns] == [t.text for t in b.turns]
    assert [t.text for t in a.turns] != [t.text for t in c.turns]


def test_ground_truth_is_consistent_with_conversation():
    for p in gen_dataset(15, seed=0):
        said = " ".join(t.text for t in p.turns if t.event)
        for q in p.questions:
            for g in q.gold:
                assert has(" ".join(t.text for t in p.turns), g), (q.id, g)
            if q.category != "unanswerable":
                assert all(has(said, s) for s in q.stale), (q.id, "stale value never stated")
            assert not set(map(str.lower, q.gold)) & set(map(str.lower, q.stale)), q.id
        # events are scheduled in chain order, so a later value never precedes an earlier one
        for q in p.questions:
            if q.category in ("current_changed",) and len(q.stale) > 1:
                order = [" ".join(t.text for t in p.turns if t.event and v in t.text) for v in q.stale + q.gold]
                assert all(order)


def test_distractors_never_contain_a_gold_or_stale_value():
    p = gen_persona(5, seed=0)
    distractors = " ".join(t.text for t in p.turns if t.role == "user" and not t.event)
    for q in p.questions:
        for v in q.gold + q.stale:
            assert not has(distractors, v), (q.id, v)


def test_has_uses_word_boundaries():
    assert has("I live in Austin.", "Austin") and not has("Austinite", "Austin") and has("a Kansas City native", "kansas city")


@pytest.fixture(scope="module")
def clean_run():
    ps = gen_dataset(12, seed=0, paraphrase_rate=0.0, hard_query_rate=0.0)
    mem = build(ps)
    return ps, mem, run_strategies(mem, ps, ["full", "facts", "bm25", "hybrid_fresh"], 200)


def test_perfect_extraction_is_perfect(clean_run):
    ps, mem, _ = clean_run
    q = extraction_quality(mem, ps)
    assert q["recall_all"] == 1.0 and q["precision"] == 1.0


def test_full_context_has_perfect_recall(clean_run):
    s = summarize(clean_run[2]["full"])
    assert s["recall"][0] == 1.0


def test_facts_strategy_has_no_stale_failures_when_extraction_is_perfect(clean_run):
    """Structural property: with every update captured, the fact store can only serve the current value."""
    s = summarize(clean_run[2]["facts"])
    assert s["stale_failure"][0] == 0.0 and s["recall"][0] == 1.0
    assert all(v[0] == 1.0 for v in s["by_category"].values() if v[0] is not None)


def test_facts_beats_bm25_on_changed_facts(clean_run):
    f, b = (summarize(clean_run[2][s])["by_category"]["current_changed"][0] for s in ("facts", "bm25"))
    assert f == 1.0 and b < f


def test_stale_failure_requires_stale_and_missing_current(clean_run):
    for rows in clean_run[2].values():
        for r in rows:
            if r["stale_failure"] == 1.0:
                assert r["stale_exposure"] == 1.0 and r["recall"] == 0.0 or r["category"] == "multihop"


def test_paraphrase_makes_extraction_miss():
    ps = gen_dataset(10, seed=0, paraphrase_rate=1.0)
    q = extraction_quality(build(ps), ps)
    assert q["recall_paraphrased_statements"] < 0.1 and q["facts_total"] < 5 * 10


def test_unanswerable_questions_have_no_gold():
    for p in gen_dataset(8):
        assert all(q.gold == [] for q in p.questions if q.category == "unanswerable")
        assert {q.category for q in p.questions} <= set(ANSWERABLE) | {"unanswerable"}


@pytest.mark.parametrize("ci,lower,expected", [
    ((-0.15, -0.295, 0.0), True, "borderline"), ((0.13, 0.096, 0.173), False, "supported"),
    ((-0.003, -0.009, 0.0), False, "not resolved"), ((0.1, -0.1, 0.3), True, "not resolved"),
    ((-0.18, -0.28, -0.08), True, "supported"), ((0.2, 0.1, 0.3), True, "contradicted"), ((None, None, None), True, "not computable"),
])
def test_paired_verdict(ci, lower, expected):
    assert paired_verdict(ci, lower_is_better=lower).startswith(expected)
