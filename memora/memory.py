"""The Memora engine: ingest -> extract -> temporal fact updates; recall; consolidation; forgetting."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .extract import FactCandidate, RuleExtractor
from .index import BM25, HashingEmbedder
from .models import AddResult, Episode, Fact, FactChange, RecallResult
from .schema import PREDICATES, RELATION_PREDICATES, USER, fmt_date, render_fact
from .store import Store, check_ns
from .text import content_stems

MAX_TEXT = 8000
MAX_TS = 4102444800.0  # year 2100
ROLES = ("user", "assistant", "system", "tool")
DAY = 86400.0


@dataclass
class EpisodeIndex:
    episodes: list[Episode]
    bm25: BM25
    vectors: np.ndarray


class Memora:
    def __init__(self, db_path: str = ":memory:", extractor=None, embedder=None, extract_roles=("user",)):
        self.store = Store(db_path)
        self.extractor = extractor or RuleExtractor()
        self.embedder = embedder or HashingEmbedder()
        self.extract_roles = tuple(extract_roles)
        self._cache: dict[str, tuple[tuple, EpisodeIndex]] = {}

    # ------------------------------------------------------------------ ingest
    def add(self, ns: str, text: str, role: str = "user", ts: float | None = None,
            session: str | None = None, extract: bool = True, kind: str = "message") -> AddResult:
        check_ns(ns)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > MAX_TEXT:
            raise ValueError(f"text longer than {MAX_TEXT} characters")
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        ts = time.time() if ts is None else float(ts)
        if not math.isfinite(ts) or not 0 <= ts <= MAX_TS:
            raise ValueError("ts must be a finite unix timestamp between 1970 and 2100")
        cands: list[FactCandidate] = []
        if extract and kind == "message" and role in self.extract_roles:
            cands = self.extractor.extract(text, self._known_entities(ns))  # outside the lock: may call an LLM
        with self.store.tx():
            ep_id = self.store.add_episode(ns, role, text.strip(), ts, session, kind)
            changes: list[FactChange] = []
            for c in cands:
                changes += self._apply(ns, c, ts, ep_id)
        return AddResult(episode_id=ep_id, changes=changes)

    def add_many(self, ns: str, messages: list[dict]) -> list[AddResult]:
        return [self.add(ns, **m) for m in messages]

    def _known_entities(self, ns: str) -> frozenset:
        out = set()
        for f in self.store.facts(ns):
            if f.subject != USER:
                out.add(f.subject)
            if f.predicate in RELATION_PREDICATES:
                out.add(f.object)
        return frozenset(out)

    # ------------------------------------------------------- temporal updates
    def _apply(self, ns: str, c: FactCandidate, ts: float, ep_id: int) -> list[FactChange]:
        d = PREDICATES[c.predicate]
        key = c.object.casefold()
        sp = self.store.facts(ns, subject=c.subject, predicate=c.predicate)
        S = self.store

        if c.op == "retract":
            hits = [f for f in sp if f.status == "active" and f.object.casefold() == key]
            if not hits:
                return [FactChange(action="noop", detail=f"nothing to retract for {c.predicate}={c.object}")]
            out = []
            for f in hits:
                S.update_fact(f.id, valid_to=max(ts, f.valid_from), status="retracted", sources=_uniq(f.sources + [ep_id]))
                out.append(FactChange(action="retracted", fact=S.get_fact(ns, f.id)))
            return out

        same = [f for f in sp if f.status == "active" and f.object.casefold() == key and (d.single or f.qualifier == c.qualifier)]
        if same:  # same value restated: strengthen, don't duplicate. Validity period is left unchanged.
            f = same[0]
            S.update_fact(f.id, evidence=f.evidence + 1, confidence=min(0.99, f.confidence + (1 - f.confidence) * 0.3),
                          sources=_uniq(f.sources + [ep_id]))
            return [FactChange(action="reinforced", fact=S.get_fact(ns, f.id))]

        changes: list[FactChange] = []
        if d.single:
            later = sorted((f for f in sp if f.valid_from > ts), key=lambda f: f.valid_from)
            current = [f for f in sp if f.valid_from <= ts and (f.valid_to is None or f.valid_to > ts)]
            if later:  # arrived out of order: record it as history ending when the next value began
                fid = S.add_fact(ns, c.subject, c.predicate, c.object, c.qualifier, ts, later[0].valid_from,
                                 "superseded", c.confidence, [ep_id], time.time())
                S.update_fact(fid, superseded_by=later[0].id)
                action = "historical"
            else:
                fid = S.add_fact(ns, c.subject, c.predicate, c.object, c.qualifier, ts, None, "active", c.confidence, [ep_id], time.time())
                action = "created"
            changes.append(FactChange(action=action, fact=S.get_fact(ns, fid)))
            for f in current:
                S.update_fact(f.id, valid_to=ts, status="superseded", superseded_by=fid)
                changes.append(FactChange(action="superseded", fact=S.get_fact(ns, f.id)))
            return changes

        fid = S.add_fact(ns, c.subject, c.predicate, c.object, c.qualifier, ts, None, "active", c.confidence, [ep_id], time.time())
        changes.append(FactChange(action="created", fact=S.get_fact(ns, fid)))
        for cp in d.conflicts:  # "I hate X" closes "I like X"
            for f in S.facts(ns, subject=c.subject, predicate=cp, status="active"):
                if f.object.casefold() == key:
                    S.update_fact(f.id, valid_to=ts, status="superseded", superseded_by=fid)
                    changes.append(FactChange(action="superseded", fact=S.get_fact(ns, f.id)))
        return changes

    # ------------------------------------------------------------------- read
    def facts(self, ns: str, as_of: float | None = None, include_history: bool = False,
              subject: str | None = None, predicate: str | None = None) -> list[Fact]:
        check_ns(ns)
        fs = self.store.facts(ns, subject=subject, predicate=predicate)
        if as_of is not None:
            return [f for f in fs if f.valid_from <= as_of and (f.valid_to is None or as_of < f.valid_to)]
        return fs if include_history else [f for f in fs if f.status == "active"]

    def episodes(self, ns: str, limit: int = 100, offset: int = 0, include_archived: bool = False) -> list[Episode]:
        check_ns(ns)
        return self.store.episodes(ns, include_archived=include_archived, limit=limit, offset=offset, newest_first=True)

    def index(self, ns: str) -> EpisodeIndex:
        """Per-namespace search index, rebuilt only when the episodes change."""
        sig = self.store.episode_signature(ns)
        hit = self._cache.get(ns)
        if hit and hit[0] == sig:
            return hit[1]
        eps = self.store.episodes(ns)
        idx = EpisodeIndex(eps, BM25([content_stems(e.text) for e in eps]),
                           self.embedder.embed([e.text for e in eps]) if eps else np.zeros((0, 1), np.float32))
        self._cache[ns] = (sig, idx)
        return idx

    def recall(self, ns: str, query: str, strategy: str = "hybrid", budget_tokens: int = 300,
               as_of: float | None = None, k: int = 20) -> RecallResult:
        from .retrieval import recall

        check_ns(ns)
        return recall(self, ns, query, strategy, budget_tokens, as_of, k)

    def graph(self, ns: str, as_of: float | None = None) -> dict:
        kinds = {"lives_in": "place", "works_at": "org", "studies_at": "org", "sibling": "person", "spouse": "person", "knows": "person"}
        nodes: dict[str, dict] = {USER: {"id": USER, "label": "You", "kind": "user", "attributes": {}}}
        edges = []
        for f in self.facts(ns, as_of=as_of):
            n = nodes.setdefault(f.subject, {"id": f.subject, "label": f.subject, "kind": "person", "attributes": {}})
            if PREDICATES[f.predicate].entity_object:
                nodes.setdefault(f.object, {"id": f.object, "label": f.object, "kind": kinds[f.predicate], "attributes": {}})
                edges.append({"source": f.subject, "target": f.object, "predicate": f.predicate,
                              "label": f.qualifier or f.predicate.replace("_", " ")})
            else:
                n["attributes"].setdefault(f.predicate, []).append(f.object)
        return {"nodes": list(nodes.values()), "edges": edges}

    # ----------------------------------------------------------- consolidation
    def consolidate(self, ns: str, older_than_days: float | None = None, now: float | None = None,
                    delete_raw: bool = False) -> dict:
        """1) merge duplicate facts; 2) optionally compact old messages into summary episodes.
        Compaction keeps the *facts* but loses anything the extractor did not capture. With delete_raw
        the original text is removed (saves space, supports retention policies, but is irreversible)."""
        check_ns(ns)
        stats = {"merged_facts": 0, "archived_episodes": 0, "deleted_episodes": 0, "summaries": 0}
        with self.store.tx():
            groups: dict[tuple, list[Fact]] = defaultdict(list)
            for f in self.store.facts(ns):
                groups[(f.subject, f.predicate, f.object.casefold(), f.qualifier, f.status, f.valid_to)].append(f)
            for dup in groups.values():
                if len(dup) > 1:
                    keep = dup[0]
                    for extra in dup[1:]:
                        self.store.update_fact(keep.id, evidence=keep.evidence + extra.evidence,
                                               sources=_uniq(keep.sources + extra.sources), valid_from=min(keep.valid_from, extra.valid_from))
                        keep = self.store.get_fact(ns, keep.id)
                        self.store.delete_fact(ns, extra.id)
                        stats["merged_facts"] += 1
            if older_than_days is not None:
                eps = [e for e in self.store.episodes(ns) if e.kind == "message"]
                if eps:
                    cutoff = (now if now is not None else max(e.ts for e in eps)) - older_than_days * DAY
                    old = [e for e in eps if e.ts < cutoff]
                    by_group: dict[str, list[Episode]] = defaultdict(list)
                    for e in old:
                        by_group[e.session or fmt_date(e.ts)[:7]].append(e)
                    facts = self.store.facts(ns)
                    for key, grp in sorted(by_group.items()):
                        ids = {e.id for e in grp}
                        lines = [render_fact(f) for f in facts if ids & set(f.sources)]
                        if lines:
                            text = (f"Summary of {len(grp)} earlier messages ({fmt_date(min(e.ts for e in grp))} to "
                                    f"{fmt_date(max(e.ts for e in grp))}): " + "; ".join(lines) + ".")
                            self.store.add_episode(ns, "system", text, max(e.ts for e in grp), key, "summary")
                            stats["summaries"] += 1
                        if delete_raw:
                            stats["deleted_episodes"] += self.store.delete_episodes(ns, ids)
                        else:
                            self.store.set_episode_status(ids, "archived")
                            stats["archived_episodes"] += len(ids)
        return stats

    # ---------------------------------------------------------------- forgetting
    def forget_fact(self, ns: str, fact_id: int) -> bool:
        check_ns(ns)
        with self.store.tx():
            f = self.store.get_fact(ns, fact_id)
            if not f:
                return False
            self.store.delete_fact(ns, fact_id)
            self._restore_predecessors(ns, fact_id)
        return True

    def forget_episode(self, ns: str, episode_id: int) -> dict:
        """Delete an episode and everything derived only from it. Facts it merely supported keep
        standing on their other sources. A fact that had superseded an older one is removed, and the
        older value is restored."""
        check_ns(ns)
        removed_facts = 0
        with self.store.tx():
            if not self.store.delete_episodes(ns, [episode_id]):
                return {"episode": False, "facts_deleted": 0}
            for f in self.store.facts(ns):
                if episode_id in f.sources:
                    rest = [s for s in f.sources if s != episode_id]
                    if rest:
                        self.store.update_fact(f.id, sources=rest, evidence=len(rest))
                    else:
                        self.store.delete_fact(ns, f.id)
                        self._restore_predecessors(ns, f.id)
                        removed_facts += 1
        return {"episode": True, "facts_deleted": removed_facts}

    def _restore_predecessors(self, ns: str, deleted_id: int) -> None:
        for f in self.store.facts(ns):
            if f.superseded_by == deleted_id:
                self.store.update_fact(f.id, status="active", valid_to=None, superseded_by=None)

    def forget_namespace(self, ns: str) -> dict:
        check_ns(ns)
        self._cache.pop(ns, None)
        return self.store.delete_namespace(ns)

    def export(self, ns: str) -> dict:
        check_ns(ns)
        return {"episodes": [e.model_dump() for e in self.store.episodes(ns, include_archived=True)],
                "facts": [f.model_dump() for f in self.store.facts(ns)]}


def _uniq(xs: list) -> list:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
