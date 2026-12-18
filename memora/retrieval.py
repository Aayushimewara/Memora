"""Retrieval strategies. All of them return a token-budgeted list of context items.

  full    every episode (upper bound on recall, ignores the budget)
  recent  newest episodes first (a sliding window; what most chat apps do)
  bm25    sparse lexical ranking over episodes
  vector  hashed-embedding cosine ranking over episodes
  facts   current semantic facts, with relation hops (my sister -> her city)
  hybrid  reciprocal-rank fusion of facts + bm25 + vector (equal weights, nothing tuned); with
          Memora(fact_vectors=True) a fourth list ranks facts by embedding similarity
  hybrid_fresh  hybrid, but episodes that only support outdated facts are dropped (provenance-based staleness filter)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .models import ContextItem, RecallResult
from .schema import LEXICON, RELATION_WORDS, USER, fmt_date, render_fact
from .text import content_stems, count_tokens, stem, tokenize

STRATEGIES = ("full", "recent", "bm25", "vector", "facts", "hybrid", "hybrid_fresh")
RRF_K = 60
MIN_COSINE = 0.12     # historical default; the effective floor is Memora.min_cosine (per embedder)

_LEX = {stem(w): p for p, ws in LEXICON.items() for w in ws}
_FIRST = {"i", "my", "me", "mine", "i'm", "i've", "we", "our", "myself"}
_Q_WORDS = set("What Where Who Which How Why When Do Does Did Is Are Was Were Can Tell Name Show List Please".split())
_HISTORICAL = re.compile(
    r"\b(used to|previously|formerly|before|back then|at that time|earlier|history|ago|last (?:year|month)|"
    r"in (?:january|february|march|april|may|june|july|august|september|october|november|december)|in 20\d\d)\b", re.I)
_SPECIES = {"dog", "cat", "parrot", "rabbit", "hamster", "fish", "turtle", "puppy", "kitten"}


@dataclass
class Analysis:
    predicates: set = field(default_factory=set)
    relations: list = field(default_factory=list)   # [(word, predicate, qualifier)]
    entities: list = field(default_factory=list)
    first_person: bool = False
    historical: bool = False
    species: set = field(default_factory=set)


def analyze(query: str, known_entities=frozenset()) -> Analysis:
    q = re.sub(r"['’]s\b", "", query)
    toks = tokenize(q)
    a = Analysis()
    a.first_person = bool(set(toks) & _FIRST)
    a.historical = bool(_HISTORICAL.search(query))
    for t in toks:
        st = stem(t.strip("'-"))
        if st in _LEX:
            a.predicates.add(_LEX[st])
        if t in RELATION_WORDS and not any(r[0] == t for r in a.relations):
            a.relations.append((t, *RELATION_WORDS[t]))
        if t in _SPECIES:
            a.species.add("dog" if t == "puppy" else "cat" if t == "kitten" else t)
    a.entities = [w for w in re.findall(r"\b[A-Z][A-Za-z]+\b", q) if w not in _Q_WORDS and w in known_entities]
    return a


def _episode_item(e, score: float) -> ContextItem:
    text = f"[{fmt_date(e.ts)}] {e.text}" if e.kind == "summary" else f"[{fmt_date(e.ts)}] {e.role}: {e.text}"
    return ContextItem(kind="summary" if e.kind == "summary" else "episode", id=e.id, text=text, score=float(score), ts=e.ts, tokens=count_tokens(text), status=e.status)


def _fact_item(f, score: float) -> ContextItem:
    text = render_fact(f)
    return ContextItem(kind="fact", id=f.id, text=text, score=float(score), ts=f.valid_from, tokens=count_tokens(text), status=f.status)


# ------------------------------------------------------------------ facts
def rank_facts(mem, ns: str, query: str, as_of: float | None, k: int = 8) -> list:
    """Returns [(Fact, score)]. Resolves relation words by walking the fact graph."""
    known = mem._known_entities(ns)
    an = analyze(query, known)
    history_mode = an.historical and as_of is None
    pool = mem.facts(ns, as_of=as_of, include_history=history_mode)
    if not pool:
        return []
    focus = list(an.entities) or ([USER] if an.first_person else [])
    support: list = []
    for _, pred, qual in an.relations:
        base = focus or [USER]
        hits = [f for f in pool if f.subject in base and f.predicate == pred and (not qual or f.qualifier == qual)]
        if not hits:
            return []                      # the relation cannot be resolved: abstain
        support += hits
        focus = list(dict.fromkeys(f.object for f in hits))
    cands: list = []
    if an.predicates:
        subjects = focus or None
        for f in pool:
            if f.predicate in an.predicates and (subjects is None or f.subject in subjects):
                if f.predicate == "has_pet" and an.species and f.qualifier not in an.species:
                    continue
                cands.append(f)
    elif an.relations:
        cands, support = support, []
    elif an.entities:
        cands = [f for f in pool if f.subject in an.entities]
    else:                                   # lexical fallback over fact text; abstain if nothing overlaps
        q = set(content_stems(query))
        for f in pool:
            if focus and f.subject not in focus:
                continue
            if q & set(content_stems(render_fact(f, with_time=False))):
                cands.append(f)
    cands.sort(key=lambda f: -f.valid_from)
    out = [(f, 2.0 + 0.5 / (1 + i)) for i, f in enumerate(cands[:k])]
    seen = {f.id for f, _ in out}
    out += [(f, 1.5) for f in support if f.id not in seen]
    return out


# --------------------------------------------------------------- episodes
def _allowed(idx, as_of):
    return np.array([as_of is None or e.ts <= as_of for e in idx.episodes], dtype=bool)


def rank_bm25(mem, ns, query, as_of, k):
    idx = mem.index(ns)
    if not idx.episodes:
        return []
    sc = np.where(_allowed(idx, as_of), idx.bm25.scores(content_stems(query)), 0.0)
    order = [i for i in np.argsort(-sc)[:k] if sc[i] > 0]
    return [(idx.episodes[i], sc[i]) for i in order]


def rank_vector(mem, ns, query, as_of, k):
    idx = mem.index(ns)
    if not idx.episodes:
        return []
    sims = np.where(_allowed(idx, as_of), idx.vectors @ mem.embed_query(query), 0.0)
    order = [i for i in np.argsort(-sims)[:k] if sims[i] >= mem.min_cosine]
    return [(idx.episodes[i], sims[i]) for i in order]


def rank_fact_vectors(mem, ns, query, as_of, k):
    """Facts ranked by embedding similarity to the query. Only facts that are valid (as of ``as_of``, or currently;
    or any, for 'used to'-style questions) take part, so superseded values are never returned for a 'now' question.
    This is what lets a question that shares no keywords with the analyzer's lexicon still find the right fact."""
    fi = mem.fact_index(ns)
    if not fi.facts:
        return []
    history = analyze(query, mem._known_entities(ns)).historical and as_of is None
    if as_of is not None:
        ok = [f.valid_from <= as_of and (f.valid_to is None or as_of < f.valid_to) for f in fi.facts]
    else:
        ok = [history or f.status == "active" for f in fi.facts]
    sims = np.where(np.array(ok, dtype=bool), fi.vectors @ mem.embed_query(query), 0.0)
    order = [i for i in np.argsort(-sims)[:k] if sims[i] >= mem.min_cosine]
    return [(fi.facts[i], sims[i]) for i in order]


# ---------------------------------------------------------------- packing
def pack(items: list[ContextItem], budget: int, skip_episodes=frozenset()) -> list[ContextItem]:
    out, used = [], 0
    for it in items:
        if it.kind != "fact" and it.id in skip_episodes:
            continue
        if used + it.tokens <= budget:
            out.append(it)
            used += it.tokens
    return out


def _hybrid(mem, ns, query, as_of, k, budget, fresh: bool) -> list[ContextItem]:
    fl = rank_facts(mem, ns, query, as_of)
    fact_by_id = {f.id: f for f, _ in fl}
    lists = [[("fact", f.id, _fact_item(f, s)) for f, s in fl],
             [("ep", e.id, _episode_item(e, s)) for e, s in rank_bm25(mem, ns, query, as_of, k)],
             [("ep", e.id, _episode_item(e, s)) for e, s in rank_vector(mem, ns, query, as_of, k)]]
    if mem.fact_vectors:
        fv = rank_fact_vectors(mem, ns, query, as_of, min(k, 8))
        fact_by_id.update({f.id: f for f, _ in fv})
        lists.append([("fact", f.id, _fact_item(f, s)) for f, s in fv])
    fused: dict = {}
    for lst in lists:
        for rank, (kind, i, item) in enumerate(lst, 1):
            cur = fused.setdefault((kind, i), [0.0, item])
            cur[0] += 1.0 / (RRF_K + rank)
    ranked = [it.model_copy(update={"score": sc}) for sc, it in sorted(fused.values(), key=lambda x: -x[0])]
    stale: set = set()
    if fresh:  # episodes whose facts are no longer valid (at as_of, or now) carry outdated information
        for f in mem.facts(ns, include_history=True):
            if f.valid_to is not None and (as_of is None or f.valid_to <= as_of):
                stale.update(f.sources)
    covered: set = set()
    chosen: list[ContextItem] = []
    used = 0
    for it in ranked:
        if it.kind != "fact" and (it.id in covered or it.id in stale):  # facts already cite their sources
            continue
        if used + it.tokens <= budget:
            chosen.append(it)
            used += it.tokens
            if it.kind == "fact":
                covered.update(fact_by_id[it.id].sources)
    return chosen


def recall(mem, ns: str, query: str, strategy: str, budget_tokens: int, as_of: float | None, k: int) -> RecallResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy '{strategy}'. Choose from {STRATEGIES}")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not 10 <= budget_tokens <= 20000:
        raise ValueError("budget_tokens must be between 10 and 20000")
    t0 = time.perf_counter()
    if strategy == "full":
        items = [_episode_item(e, 0.0) for e in mem.store.episodes(ns, until=as_of)]
    elif strategy == "recent":
        items = pack([_episode_item(e, 0.0) for e in mem.store.episodes(ns, until=as_of, newest_first=True)], budget_tokens)
    elif strategy == "bm25":
        items = pack([_episode_item(e, s) for e, s in rank_bm25(mem, ns, query, as_of, k)], budget_tokens)
    elif strategy == "vector":
        items = pack([_episode_item(e, s) for e, s in rank_vector(mem, ns, query, as_of, k)], budget_tokens)
    elif strategy == "facts":
        items = pack([_fact_item(f, s) for f, s in rank_facts(mem, ns, query, as_of)], budget_tokens)
    else:
        items = _hybrid(mem, ns, query, as_of, k, budget_tokens, fresh=(strategy == "hybrid_fresh"))
    return RecallResult(query=query, strategy=strategy, as_of=as_of, budget_tokens=budget_tokens, items=items,
                        tokens=sum(i.tokens for i in items), latency_ms=(time.perf_counter() - t0) * 1000)
