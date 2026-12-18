"""Evaluation metrics (Stage 5/6): hand-built cases where the right answer is known, plus an offline end-to-end dry run."""
import json

import pytest

from memora.answer import Answer
from memora.bench import ANSWERABLE
from memora.bench_data import Persona, Question, Turn, gen_dataset
from memora.evals import (answer_rows, compare, ranking_rows, render, save, summarize_answers, summarize_ranking)
from memora.memory import Memora

T0, D = 1735689600.0, 86400.0


def tiny():
    """3 user turns; the question's only evidence is turn 2 ('Austin')."""
    turns = [Turn("user", "I live in Boston.", T0), Turn("user", "Nice weather today.", T0 + D), Turn("user", "I moved to Austin.", T0 + 2 * D)]
    qs = [Question("t-q0", "t", "current_changed", "Austin moved", ["Austin"], ["Boston"], None, False, [2]),
          Question("t-q1", "t", "current_stable", "weather today", ["Austin"], [], None, False, [2]),     # evidence NOT what the query matches
          Question("t-q2", "t", "unanswerable", "what is my blood type", [], [], None, False, [])]
    p = Persona("t", turns, qs)
    m = Memora()
    for t in turns:
        t.episode_id = m.add("t", t.text, ts=t.ts).episode_id
    return m, p


def test_ranking_metrics_on_a_known_case():
    m, p = tiny()
    rows = {r["qid"]: r for r in ranking_rows(m, [p], "bm25")}
    assert rows["t-q0"]["rr"] == 1.0 and rows["t-q0"]["recall@1"] == 1.0           # the evidence message is ranked first
    assert rows["t-q1"]["rr"] == 0.0 and rows["t-q1"]["recall@10"] == 0.0           # the retrieved message is not the evidence
    assert "t-q2" not in rows                                                       # unanswerable questions are not ranked
    s = summarize_ranking(list(rows.values()))
    assert s["mrr"][0] == 0.5 and s["recall@5"][0] == 0.5


def test_a_fact_counts_as_evidence_through_its_sources():
    m, p = tiny()
    r = {x["qid"]: x for x in ranking_rows(m, [p], "facts")}
    assert r["t-q0"]["rr"] == 1.0          # the Austin fact was extracted from the evidence message


def test_ranking_metrics_are_ordered_sensibly_on_the_real_generator():
    ps = gen_dataset(3, 0, paraphrase_rate=0.3)
    from memora.bench import build
    m = build(ps)
    rows = ranking_rows(m, ps, "hybrid_fresh")
    assert rows and all(0 <= r["rr"] <= 1 for r in rows)
    for r in rows:
        assert r["recall@1"] <= r["recall@3"] <= r["recall@5"] <= r["recall@10"]
        assert r["rr"] >= r["recall@1"] and (r["recall@10"] == 0 or r["rr"] > 0)


class Oracle:
    """Answers from ground truth, so the metric arithmetic can be checked exactly."""
    def __init__(self, personas, mode):
        self.q = {(q.ns, q.text): q for p in personas for q in p.questions}
        self.mode = mode

    def answer(self, ns, question, as_of=None, today=None):
        q = self.q[(ns, question)]
        base = dict(question=question, prompt_tokens=100, completion_tokens=10, llm_called=True, retrieval_ms=1.0, llm_ms=50.0)
        if self.mode == "oracle":
            return Answer(status="abstained", **base) if q.category == "unanswerable" else Answer(status="answered", answer=", ".join(q.gold), **base)
        if self.mode == "stale":      # always claims the outdated value (or a made-up one)
            return Answer(status="answered", answer=(q.stale or ["Atlantis"])[0], **base)
        return Answer(status="error", reason="down", **base)


@pytest.fixture(scope="module")
def personas():
    return gen_dataset(3, 0, paraphrase_rate=0.3)


def test_answer_metrics_oracle_stale_and_error(personas):
    o = summarize_answers(answer_rows(personas, Oracle(personas, "oracle")))
    assert (o["accuracy"][0], o["hallucination"][0], o["abstain_correct"][0], o["over_abstention"][0]) == (1.0, 0.0, 1.0, 0.0)
    assert o["mean_prompt_tokens"] == 100 and o["error_rate"] == 0
    s = summarize_answers(answer_rows(personas, Oracle(personas, "stale")))
    assert s["accuracy"][0] < 0.3 and s["hallucination"][0] == 1.0 and s["stale_answer"][0] > 0.5
    e = summarize_answers(answer_rows(personas, Oracle(personas, "error")))
    assert e["error_rate"] == 1.0 and e["accuracy"][0] == 0.0 and e["abstain_correct"][0] == 0.0


def test_compare_dry_run_and_report_never_overclaims(tmp_path, personas):
    res = compare(personas=personas, improved={"fact_vectors": True}, answerer_factory=lambda mem: Oracle(personas, "oracle"), answer_limit=2)
    assert [c["name"] for c in res["configs"]] == ["baseline", "improved"]
    for c in res["configs"]:
        assert set(c["retrieval"]) == {"bm25", "vector", "hybrid", "hybrid_fresh"} and c["answers"]["n_answerable"] > 0
    md = render(res)
    assert "synthetic" in md.lower() and "does **not** measure real-world" in md and "Recall@5" in md
    save(res, str(tmp_path / "r.md"))
    assert json.loads((tmp_path / "r.json").read_text())["dataset"]["kind"] == "synthetic"


def test_report_says_not_run_when_answers_were_skipped(personas):
    md = render(compare(personas=personas))
    assert "_Not run._" in md and "improved" not in md.split("## Fact extraction")[0].split("## Configurations")[1].replace("baseline", "")
