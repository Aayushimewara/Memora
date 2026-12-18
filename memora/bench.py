"""Run the retrieval benchmark and write a report.

Per question we measure (retrieval-level, no LLM reader involved):
  recall          every gold string appears somewhere in the retrieved context
  precision       share of retrieved items that contain a gold string (only when something was retrieved)
  stale_failure   the context holds an outdated value but NOT the current one (an agent would answer wrongly)
  stale_exposure  the context holds an outdated value at all (even next to the correct one)
  tokens          estimated context size;  latency_ms  measured retrieval time on this machine
Questions with no answer (`unanswerable`) are scored on tokens spent and whether the strategy abstained."""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass

from .bench_data import DAY, Persona, gen_dataset
from .memory import Memora
from .retrieval import STRATEGIES
from .stats import bootstrap_ci, paired_diff

ANSWERABLE = ("current_changed", "current_stable", "historical", "multihop")
BUDGETS = (50, 100, 200, 400, 800)


def has(text: str, needle: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", text, re.I) is not None


def build(personas: list[Persona], extractor=None, embedder=None, **mem_kw) -> Memora:
    mem = Memora(extractor=extractor, embedder=embedder, **mem_kw)
    for p in personas:
        for t in p.turns:
            t.episode_id = mem.add(p.ns, t.text, role=t.role, ts=t.ts).episode_id
    return mem


def extraction_quality(mem: Memora, personas: list[Persona]) -> dict:
    """Did the extractor recover the facts that the statements actually contain?"""
    got = defaultdict(lambda: [0, 0])  # extractable? -> [found, total]
    correct = total = 0
    for p in personas:
        gold = {(s, pr, o.casefold()) for t in p.turns if t.event for s, pr, o, _ in t.event.facts}
        by_ep = defaultdict(set)
        for f in mem.store.facts(p.ns):
            total += 1
            correct += (f.subject, f.predicate, f.object.casefold()) in gold
            for e in f.sources:
                by_ep[e].add((f.subject, f.predicate, f.object.casefold()))
        for t in p.turns:
            if t.event:
                for s, pr, o, _ in t.event.facts:
                    g = got[t.event.extractable]
                    g[1] += 1
                    g[0] += (s, pr, o.casefold()) in by_ep.get(t.episode_id, set())
    r = lambda k: got[k][0] / got[k][1] if got[k][1] else None
    return {"recall_all": (got[True][0] + got[False][0]) / max(1, got[True][1] + got[False][1]),
            "recall_pattern_statements": r(True), "recall_paraphrased_statements": r(False),
            "precision": correct / total if total else None, "facts_total": total,
            "n_pattern": got[True][1], "n_paraphrased": got[False][1]}


def eval_question(mem: Memora, q, strategy: str, budget: int) -> dict:
    res = mem.recall(q.ns, q.text, strategy, budget, as_of=q.as_of)
    ctx = " ".join(i.text for i in res.items)
    out = {"qid": q.id, "category": q.category, "tokens": res.tokens, "latency_ms": res.latency_ms,
           "empty": float(not res.items), "recall": None, "precision": None, "stale_failure": None, "stale_exposure": None}
    if q.category == "unanswerable":
        return out
    out["recall"] = float(all(has(ctx, g) for g in q.gold))
    if res.items:
        out["precision"] = sum(any(has(i.text, g) for g in q.gold) for i in res.items) / len(res.items)
    if q.stale and q.as_of is None:
        out["stale_exposure"] = float(any(has(ctx, s) for s in q.stale))
        out["stale_failure"] = float(out["stale_exposure"] == 1.0 and not all(has(ctx, g) for g in q.gold[-1:]))
    return out


def run_strategies(mem: Memora, personas, strategies, budget: int) -> dict[str, list[dict]]:
    for p in personas:
        mem.index(p.ns)  # warm so latency excludes the one-time index build
    out = {}
    for s in strategies:
        out[s] = [eval_question(mem, q, s, budget) for p in personas for q in p.questions]
    return out


def summarize(rows: list[dict]) -> dict:
    col = lambda k, cat=None: [r[k] for r in rows if (cat is None or r["category"] in cat)]
    ans = [r for r in rows if r["category"] in ANSWERABLE]
    un = [r for r in rows if r["category"] == "unanswerable"]
    stats = lambda k, rs=ans: bootstrap_ci([r[k] for r in rs])
    mean_tok = sum(r["tokens"] for r in ans) / max(1, len(ans))
    rec = stats("recall")[0] or 0.0
    return {
        "n_answerable": len(ans), "n_unanswerable": len(un),
        "recall": stats("recall"), "precision": stats("precision"),
        "stale_failure": stats("stale_failure"), "stale_exposure": stats("stale_exposure"),
        "empty_rate": stats("empty"), "tokens": mean_tok, "latency_ms": sum(r["latency_ms"] for r in ans) / max(1, len(ans)),
        "recall_per_100_tokens": (rec / mean_tok * 100) if mean_tok else None,
        "by_category": {c: bootstrap_ci([r["recall"] for r in ans if r["category"] == c]) for c in ANSWERABLE},
        "unanswerable_tokens": sum(r["tokens"] for r in un) / max(1, len(un)),
        "unanswerable_abstain": sum(r["empty"] for r in un) / max(1, len(un)),
    }


def run_benchmark(n_personas=40, seed=0, budget=200, paraphrase_rates=(0.0, 0.3, 0.6), compact_days=60, **kw) -> dict:
    """Main run at paraphrase_rate=0.3, a paraphrase sweep, a budget sweep and a compaction variant."""
    t0 = time.time()
    personas = gen_dataset(n_personas, seed, paraphrase_rate=0.3, **kw)
    mem = build(personas)
    rows = run_strategies(mem, personas, STRATEGIES, budget)
    result = {"config": {"n_personas": n_personas, "seed": seed, "budget_tokens": budget, "paraphrase_rate": 0.3,
                         "n_questions": sum(len(p.questions) for p in personas),
                         "n_episodes": sum(len(p.turns) for p in personas)},
              "extraction": extraction_quality(mem, personas),
              "summary": {s: summarize(r) for s, r in rows.items()}, "rows": rows}
    # tokens for the "full context" baseline are far above any budget; keep them visible
    # compaction variant
    memc = build(personas)
    stats_c = [memc.consolidate(p.ns, older_than_days=compact_days, delete_raw=True) for p in personas]
    rc = run_strategies(memc, personas, ["hybrid_fresh"], budget)["hybrid_fresh"]
    result["compaction"] = {"days": compact_days, "summary": summarize(rc), "rows": rc,
                            "deleted_episodes": sum(s["deleted_episodes"] for s in stats_c),
                            "episodes_after": sum(len(memc.store.episodes(p.ns)) for p in personas)}
    # budget sweep
    result["budget_sweep"] = {}
    for b in BUDGETS:
        rr = run_strategies(mem, personas, ["recent", "bm25", "facts", "hybrid_fresh"], b)
        result["budget_sweep"][b] = {s: summarize(r)["recall"][0] for s, r in rr.items()}
    # paraphrase sweep (re-generates conversations; question set identical in structure)
    result["paraphrase_sweep"] = {}
    for pr in paraphrase_rates:
        ps = gen_dataset(n_personas, seed, paraphrase_rate=pr, **kw)
        m = build(ps)
        rr = run_strategies(m, ps, ["bm25", "facts", "hybrid", "hybrid_fresh"], budget)
        sm = {s: summarize(r) for s, r in rr.items()}
        ans = [i for i, r in enumerate(rr["facts"]) if r["category"] in ANSWERABLE]
        result["paraphrase_sweep"][pr] = {
            "recall": {s: x["recall"] for s, x in sm.items()},
            "stale_failure": {s: x["stale_failure"] for s, x in sm.items()},
            "hybrid_minus_facts_recall": paired_diff([rr["hybrid"][i]["recall"] for i in ans], [rr["facts"][i]["recall"] for i in ans]),
            "extraction_recall": extraction_quality(m, ps)["recall_all"]}
    # paired comparisons (same questions)
    def pair(a, b, metric):
        ra, rb = rows[a], rows[b]
        idx = [i for i, r in enumerate(ra) if r["category"] in ANSWERABLE]
        return paired_diff([ra[i][metric] for i in idx], [rb[i][metric] for i in idx])
    result["paired"] = {f"{a} - {b}": {m: pair(a, b, m) for m in ("recall", "stale_failure", "stale_exposure")}
                        for a, b in (("facts", "bm25"), ("hybrid", "bm25"), ("hybrid_fresh", "hybrid"), ("hybrid_fresh", "recent"))}
    result["runtime_s"] = time.time() - t0
    return result
