"""Compare two Memora configurations on the same synthetic data: ``baseline`` (the original rules + hashing
pipeline) against an ``improved`` one (LLM extractor, sentence embeddings, fact vectors and/or LLM answering).

Metrics (all on the SYNTHETIC benchmark in ``bench_data``; see the caveats printed in every report)
  extraction     precision / recall of stored facts against the facts the generator planted
  retrieval      Recall@K and MRR over the ranked list (evidence = the messages that state the gold fact),
                 in-budget recall, stale exposure, tokens and latency  (``bench.py`` metrics, unchanged)
  answers        accuracy, over-abstention, stale-answer rate, hallucination on unanswerable questions,
                 tokens and latency (needs an LLM; never run implicitly)
Nothing here fabricates numbers: a section that was not run says so."""
from __future__ import annotations

import json
import platform
import sys
import time
from typing import Callable

import numpy as np

from .bench import ANSWERABLE, build, extraction_quality, has, run_strategies, summarize
from .bench_data import Persona, gen_dataset
from .memory import Memora
from .stats import bootstrap_ci

STRATEGIES_COMPARED = ("bm25", "vector", "hybrid", "hybrid_fresh")
KS = (1, 3, 5, 10)


# ------------------------------------------------------------------ retrieval: Recall@K and MRR
def _evidence_of(mem: Memora, ns: str, item) -> set[int]:
    """Episode ids an item stands for: itself if it is an episode, its source messages if it is a fact."""
    if item.kind == "fact":
        f = mem.store.get_fact(ns, item.id)
        return set(f.sources) if f else set()
    return {item.id}


def ranking_rows(mem: Memora, personas: list[Persona], strategy: str, ks=KS, k: int = 20) -> list[dict]:
    """One row per answerable question. ``recall@K``: every gold evidence message is represented in the top K items
    (a fact counts for the messages it was extracted from). ``rr``: 1/rank of the first item carrying any evidence."""
    rows = []
    for p in personas:
        for q in p.questions:
            if q.category not in ANSWERABLE:
                continue
            gold = {p.turns[i].episode_id for i in q.evidence}
            items = mem.recall(q.ns, q.text, strategy, 20000, as_of=q.as_of, k=k).items
            hits = [_evidence_of(mem, q.ns, it) & gold for it in items]
            row = {"qid": q.id, "category": q.category, "rr": 0.0}
            for j, h in enumerate(hits):
                if h:
                    row["rr"] = 1.0 / (j + 1)
                    break
            for K in ks:
                row[f"recall@{K}"] = float(set().union(*hits[:K]) >= gold) if hits[:K] else 0.0
            rows.append(row)
    return rows


def summarize_ranking(rows: list[dict], ks=KS) -> dict:
    out = {f"recall@{K}": bootstrap_ci([r[f"recall@{K}"] for r in rows]) for K in ks}
    out["mrr"] = bootstrap_ci([r["rr"] for r in rows])
    return out


# ------------------------------------------------------------------ end-to-end answers
def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def answer_rows(personas: list[Persona], answerer, limit_per_persona: int | None = None) -> list[dict]:
    """Ask every question through ``answerer.answer(ns, question, as_of=, today=)``. Correct = all gold strings appear in the
    answer (word-boundary match, like the retrieval metrics); an unanswerable question is correct only if it abstains."""
    rows = []
    for p in personas:
        end = p.turns[-1].ts
        for q in (p.questions if limit_per_persona is None else p.questions[:limit_per_persona]):
            a = answerer.answer(q.ns, q.text, as_of=q.as_of, today=q.as_of or end)
            txt = a.answer if a.status == "answered" else ""
            r = {"qid": q.id, "category": q.category, "status": a.status, "error": float(a.status == "error"),
                 "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens, "estimated": a.tokens_estimated,
                 "retrieval_ms": a.retrieval_ms, "llm_ms": a.llm_ms, "llm_called": a.llm_called}
            if q.category == "unanswerable":
                r.update(correct=float(a.status == "abstained"), hallucinated=float(a.status == "answered"))
            else:
                ok = a.status == "answered" and all(has(txt, g) for g in q.gold)
                r.update(correct=float(ok), over_abstained=float(a.status == "abstained"),
                         stale_answer=float(any(has(txt, s) for s in q.stale) and not ok) if q.stale and q.as_of is None else None)
            rows.append(r)
    return rows


def summarize_answers(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["category"] in ANSWERABLE]
    un = [r for r in rows if r["category"] == "unanswerable"]
    called = [r for r in rows if r["llm_called"]]
    pt = [r["prompt_tokens"] for r in called if r["prompt_tokens"] is not None]
    ct = [r["completion_tokens"] for r in called if r["completion_tokens"] is not None]
    return {"n_answerable": len(ans), "n_unanswerable": len(un),
            "accuracy": bootstrap_ci([r["correct"] for r in ans]),
            "over_abstention": bootstrap_ci([r["over_abstained"] for r in ans]),
            "stale_answer": bootstrap_ci([r["stale_answer"] for r in ans]),
            "abstain_correct": bootstrap_ci([r["correct"] for r in un]),
            "hallucination": bootstrap_ci([r["hallucinated"] for r in un]),
            "error_rate": sum(r["error"] for r in rows) / max(1, len(rows)),
            "llm_calls": len(called), "mean_prompt_tokens": float(np.mean(pt)) if pt else None,
            "mean_completion_tokens": float(np.mean(ct)) if ct else None,
            "tokens_estimated_share": sum(r["estimated"] for r in called) / max(1, len(called)),
            "retrieval_ms_p50": _pct([r["retrieval_ms"] for r in rows], 50), "retrieval_ms_p95": _pct([r["retrieval_ms"] for r in rows], 95),
            "llm_ms_p50": _pct([r["llm_ms"] for r in called], 50), "llm_ms_p95": _pct([r["llm_ms"] for r in called], 95),
            "by_category": {c: bootstrap_ci([r["correct"] for r in ans if r["category"] == c]) for c in ANSWERABLE}}


# ------------------------------------------------------------------ the comparison
def run_config(name: str, personas: list[Persona], budget: int, extractor=None, embedder=None, fact_vectors=False,
               min_cosine=None, answerer_factory: Callable[[Memora], object] | None = None,
               answer_limit: int | None = None) -> dict:
    t0 = time.perf_counter()
    mem = build(personas, extractor, embedder, fact_vectors=fact_vectors, min_cosine=min_cosine)
    build_s = time.perf_counter() - t0
    for p in personas:
        mem.index(p.ns)
        if fact_vectors:
            mem.fact_index(p.ns)
    rows = run_strategies(mem, personas, STRATEGIES_COMPARED, budget)
    res = {"name": name, "extractor": mem.extractor.name, "embedder": mem.embedder_name, "fact_vectors": fact_vectors,
           "min_cosine": mem.min_cosine, "build_seconds": build_s, "extraction": extraction_quality(mem, personas),
           "retrieval": {s: {**summarize(rows[s]), "ranking": summarize_ranking(ranking_rows(mem, personas, s))}
                         for s in STRATEGIES_COMPARED},
           "answers": None}
    if answerer_factory is not None:
        res["answers"] = summarize_answers(answer_rows(personas, answerer_factory(mem), answer_limit))
    return res


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}
    try:
        import sentence_transformers
        env["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return env


def compare(n_personas: int = 10, seed: int = 0, budget: int = 200, improved: dict | None = None,
            answerer_factory=None, answer_limit: int | None = None, personas: list[Persona] | None = None) -> dict:
    """Run baseline (rules + hashing) and ``improved`` (kwargs for ``run_config``) on identical personas."""
    personas = personas or gen_dataset(n_personas, seed, paraphrase_rate=0.3)
    out = {"dataset": {"kind": "synthetic", "n_personas": len(personas), "seed": seed, "budget_tokens": budget,
                       "n_questions": sum(len(p.questions) for p in personas),
                       "n_user_turns": sum(t.role == "user" for p in personas for t in p.turns)},
           "environment": environment(), "configs": []}
    out["configs"].append(run_config("baseline", personas, budget, answerer_factory=answerer_factory, answer_limit=answer_limit))
    if improved is not None:
        out["configs"].append(run_config("improved", personas, budget, answerer_factory=answerer_factory,
                                         answer_limit=answer_limit, **improved))
    return out


# ------------------------------------------------------------------ report
def _f(t, pct=True):
    if t is None or t[0] is None:
        return "n/a"
    g = (lambda v: f"{v * 100:.0f}%") if pct else (lambda v: f"{v:.2f}")
    return f"{g(t[0])} [{g(t[1])}, {g(t[2])}]"


def _p(v):
    return "n/a" if v is None else f"{v * 100:.0f}%"


def render(result: dict) -> str:
    d, cfgs = result["dataset"], result["configs"]
    L = ["# Memora: baseline vs improved (synthetic benchmark)", "",
         "> **Read this first.** Every number below comes from a *synthetic* benchmark: conversations generated from a small set of "
         "templates and paraphrases, 30% of fact statements paraphrased. It measures whether each component behaves as designed on "
         "this data. It does **not** measure real-world accuracy, and an LLM extractor or sentence-embedding model may score "
         "differently on real conversations. Intervals are 95% bootstrap CIs over questions; with few personas they are wide.", "",
         f"Dataset: {d['n_personas']} personas, seed {d['seed']}, {d['n_questions']} questions, {d['n_user_turns']} user messages, "
         f"context budget {d['budget_tokens']} tokens. Environment: " + ", ".join(f"{k} {v}" for k, v in result["environment"].items()) + ".", "",
         "## Configurations", "", "| name | extractor | embedder | fact vectors | min cosine | build time |", "|---|---|---|---|---|---|"]
    for c in cfgs:
        L.append(f"| {c['name']} | {c['extractor']} | {c['embedder']} | {c['fact_vectors']} | {c['min_cosine']:.2f} | {c['build_seconds']:.1f}s |")
    L += ["", "## Fact extraction (against planted facts)", "", "| config | recall (all) | recall: pattern statements | recall: paraphrased | precision | facts stored |", "|---|---|---|---|---|---|"]
    for c in cfgs:
        e = c["extraction"]
        L.append(f"| {c['name']} | {_p(e['recall_all'])} | {_p(e['recall_pattern_statements'])} | "
                 f"{_p(e['recall_paraphrased_statements'])} | {_p(e['precision'])} | {e['facts_total']} |")
    L += ["", f"Paraphrased statements are {cfgs[0]['extraction']['n_paraphrased']} of "
          f"{cfgs[0]['extraction']['n_pattern'] + cfgs[0]['extraction']['n_paraphrased']} fact statements.", "",
          "## Retrieval (answerable questions)", "",
          "Recall@K: all evidence messages are represented in the top K items. MRR: reciprocal rank of the first evidence item. "
          "Budget recall: all gold strings inside the token budget. Stale exposure: an outdated value appears in the context.", "",
          "| config | strategy | Recall@1 | Recall@5 | MRR | budget recall | stale exposure | tokens | ms |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        for s, r in c["retrieval"].items():
            rk = r["ranking"]
            L.append(f"| {c['name']} | {s} | {_f(rk['recall@1'])} | {_f(rk['recall@5'])} | {_f(rk['mrr'], False)} | {_f(r['recall'])} | "
                     f"{_f(r['stale_exposure'])} | {r['tokens']:.0f} | {r['latency_ms']:.1f} |")
    L += ["", "## End-to-end answers", ""]
    if all(c["answers"] is None for c in cfgs):
        L.append("_Not run._ Pass `--answer` with an LLM configured (e.g. `MEMORA_LLM_PROVIDER=ollama`) to measure answer accuracy, "
                 "abstention, hallucination, token use and latency.")
    else:
        L += ["Same LLM and prompt for every configuration, so differences come from what was retrieved. Tokens are provider-reported "
              "where available (see `tokens_estimated_share` in the JSON).", "",
              "| config | accuracy | over-abstain | stale answer | abstain correctly | hallucinated | errors | prompt tok | ms (retr p50 / llm p50 / llm p95) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in cfgs:
            a = c["answers"]
            if a is None:
                continue
            ms = " / ".join("n/a" if a[k] is None else f"{a[k]:.0f}" for k in ("retrieval_ms_p50", "llm_ms_p50", "llm_ms_p95"))
            tok = "n/a" if a["mean_prompt_tokens"] is None else f"{a['mean_prompt_tokens']:.0f}"
            L.append(f"| {c['name']} | {_f(a['accuracy'])} | {_f(a['over_abstention'])} | {_f(a['stale_answer'])} | "
                     f"{_f(a['abstain_correct'])} | {_f(a['hallucination'])} | {a['error_rate'] * 100:.0f}% | {tok} | {ms} |")
    L += ["", "## Reading these results", "",
          "- A difference counts only if the intervals clearly separate; overlapping intervals mean *not resolved*, not *equal*.",
          "- Small local LLMs can be slow and inconsistent; re-run with a larger persona count and a fixed model before drawing conclusions.",
          "- Stale exposure and hallucination are *safety* metrics: lower is better. All others: higher is better."]
    return "\n".join(L) + "\n"


def save(result: dict, md_path: str) -> None:
    from pathlib import Path
    p = Path(md_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(result), encoding="utf-8")
    p.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
