"""Turn raw text into candidate facts.

`RuleExtractor` is deterministic and offline (high precision, limited recall: it only
understands the phrasings below). `LLMExtractor` handles free-form language but needs a model
endpoint, and its output is validated strictly before anything reaches the store."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from .schema import PREDICATES, RELATION_WORDS, USER


@dataclass
class FactCandidate:
    op: str               # "assert" | "retract"
    subject: str
    predicate: str
    object: str
    qualifier: str = ""
    confidence: float = 0.9


# --- rule extractor ----------------------------------------------------------
ENT = r"([A-Z][A-Za-z'’\-]*(?:\s+[A-Z][A-Za-z'’\-]*){0,2})"          # capitalised phrase
LOW = r"([A-Za-z][A-Za-z\- ]{1,30}?)(?=\s+(?i:and|but|because|so|too|anymore|any more|any longer)\b|[.,;!?]|$)"  # lowercase phrase
REL = "|".join(sorted(RELATION_WORDS, key=len, reverse=True)) + "|fiancee|fiancé"
NON_ENTITY = set("""I My We The A An It This That Yesterday Today Tomorrow Maybe Thanks Yes No So But And Also He She They You
Our His Her Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August
September October November December Someone Everyone Nobody""".split())
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_SUBJ = r"(?i:(?:I|we)(?:'m| am|'ve| have| are)?)"
_ADV = r"(?i:(?:currently |now |still |just |recently |finally |officially )*)"

_TAIL = re.compile(r"^\s+(?i:(?:now |just |recently )?(lives in|is living in|moved to|relocated to|works at|works for))\s+" + ENT)
_TAIL_PRED = {"lives in": "lives_in", "is living in": "lives_in", "moved to": "lives_in", "relocated to": "lives_in",
              "works at": "works_at", "works for": "works_at"}


def _ok(ent: str) -> bool:
    return ent.split()[0] not in NON_ENTITY


def _clean(s: str) -> str:
    return " ".join(s.split()).strip(" ,.;!?")


# (regex, predicate, object kind, qualifier group or None)
_ASSERT = [
    (re.compile(r"\b(?i:my name is|call me|I(?:'m| am) called)\s+" + ENT), "name", "ent", None),
    (re.compile(r"\b" + _SUBJ + r"\s+" + _ADV + r"(?i:live in|living in|moved to|relocated to|based in)\s+" + ENT), "lives_in", "ent", None),
    (re.compile(r"\b" + _SUBJ + r"\s+" + _ADV + r"(?i:work at|work for|working at|working for|started (?:a new job|working|a job) at|got a job at|got hired at|got hired by)\s+" + ENT), "works_at", "ent", None),
    (re.compile(r"\b(?i:I work as)\s+(?i:an?\s+)?([A-Za-z][A-Za-z\- ]{2,40}?)(?=\s+(?i:at|for|in)\b|[.,;!?]|$)"), "job_title", "low", None),
    (re.compile(r"\b(?i:I)\s+(?i:(?:really |absolutely |truly )?(?:like|love|enjoy|adore))\s+(?!(?i:to|it|you|that|this)\b)" + LOW), "likes", "low", None),
    (re.compile(r"\b(?i:I)\s+(?i:(?:really )?(?:hate|dislike|can't stand|cannot stand))\s+(?!(?i:to|it|you|that|this)\b)" + LOW), "dislikes", "low", None),
    (re.compile(r"\b(?i:I|we)\s+(?i:have|adopted|got|own)\s+(?i:an?|a new)\s+(?i:(dog|cat|parrot|rabbit|hamster|fish|turtle|puppy|kitten))\s+(?i:named|called)\s+" + ENT), "has_pet", "ent", "g1"),
    (re.compile(r"\b(?i:I(?:'m| am) allergic to)\s+" + LOW), "allergic_to", "low", None),
    (re.compile(r"\b" + _SUBJ + r"\s+(?i:study|studying)\s+at\s+" + ENT), "studies_at", "ent", None),
]
_RETRACT_VERB = {"live in": ("lives_in", "ent"), "work at": ("works_at", "ent"), "work for": ("works_at", "ent"),
                 "working at": ("works_at", "ent"), "allergic to": ("allergic_to", "low"),
                 "like": ("likes", "low"), "love": ("likes", "low"), "enjoy": ("likes", "low")}
_RV = "|".join(sorted(_RETRACT_VERB, key=len, reverse=True))
_RETRACT = [
    re.compile(r"\bI(?:'m| am)?\s*(?i:no longer)\s+(?i:(" + _RV + r"))\s+(.+)"),
    re.compile(r"\bI\s+(?i:don't|do not)\s+(?i:(" + _RV + r"))\s+(.+?)\s+(?i:anymore|any more|any longer)\b"),
]
_QUIT = re.compile(r"\bI\s+(?i:quit|left)\s+(?i:my job (?:at|with))\s+" + ENT)
_STOP_LIKING = re.compile(r"\bI\s+(?i:stopped liking)\s+" + LOW)
_REL = re.compile(r"\b(?i:my)\s+(?i:(" + REL + r"))\s+(?:(?i:is\s+)?(?i:named\s+|called\s+)?)" + ENT)
_THIRD = re.compile(r"\b" + ENT + r"\s+(?i:(?:has |have )?(?:now |just |recently )?(lives in|is living in|moved to|relocated to|works at|works for))\s+" + ENT)


class RuleExtractor:
    name = "rules-v1"

    def extract(self, text: str, known_entities=frozenset()) -> list[FactCandidate]:
        out: list[FactCandidate] = []
        for sent in (s.strip() for s in _SENT.split(text)):
            if sent:
                out.extend(self._sentence(sent, known_entities))
        return out

    def _sentence(self, s: str, known) -> list[FactCandidate]:
        out: list[FactCandidate] = []
        # retractions first: "I no longer work at X" must not also assert "I work at X"
        for rx in _RETRACT:
            for m in rx.finditer(s):
                pred, kind = _RETRACT_VERB[m.group(1).lower()]
                obj = _clean(m.group(2))
                if kind == "ent" and not (obj[:1].isupper() and _ok(obj)):
                    continue
                out.append(FactCandidate("retract", USER, pred, obj if kind == "ent" else obj.lower()))
        for rx, pred, obj in ((_QUIT, "works_at", 1), (_STOP_LIKING, "likes", 1)):
            for m in rx.finditer(s):
                o = _clean(m.group(obj))
                out.append(FactCandidate("retract", USER, pred, o if pred == "works_at" else o.lower()))
        if out:
            return out
        for rx, pred, kind, qual in _ASSERT:
            for m in rx.finditer(s):
                if pred == "has_pet":
                    o, q = _clean(m.group(2)), m.group(1).lower()
                    q = {"puppy": "dog", "kitten": "cat"}.get(q, q)
                else:
                    o, q = _clean(m.group(1)), ""
                if kind == "ent" and not _ok(o):
                    continue
                if len(o) > 60:
                    continue
                out.append(FactCandidate("assert", USER, pred, o if kind == "ent" else o.lower(), q))
        for m in _REL.finditer(s):
            word, name = m.group(1).lower(), _clean(m.group(2))
            if not _ok(name):
                continue
            word = "partner" if word.startswith("fianc") else word
            pred, qual = RELATION_WORDS.get(word, ("spouse", "partner"))
            out.append(FactCandidate("assert", USER, pred, name, qual))
            tail = _TAIL.match(s[m.end():])
            if tail and _ok(tail.group(2)):
                out.append(FactCandidate("assert", name, _TAIL_PRED[tail.group(1).lower()], _clean(tail.group(2))))
        for m in _THIRD.finditer(s):
            subj = _clean(m.group(1))
            if subj in known and _ok(subj) and _ok(m.group(3)):
                out.append(FactCandidate("assert", subj, _TAIL_PRED.get(m.group(2).lower(), "works_at"), _clean(m.group(3))))
        return _dedupe(out)


def _dedupe(c: list[FactCandidate]) -> list[FactCandidate]:
    seen, out = set(), []
    for f in c:
        k = (f.op, f.subject, f.predicate, f.object.casefold(), f.qualifier)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


# --- LLM extractor -----------------------------------------------------------
PROMPT = """Extract durable facts about the speaker from the message. Reply with ONLY a JSON array.
Each item: {{"op": "assert"|"retract", "subject": "user" or a person's name, "predicate": one of {preds},
"object": short string, "qualifier": "" or e.g. "sister"/"dog"}}.
Use "retract" when the speaker says something is no longer true. Skip opinions about third parties, hypotheticals and
questions. If there is nothing durable, reply [].

Message: {text}"""


class LLMExtractor:
    """Calls an OpenAI-compatible chat endpoint (OPENAI_API_KEY / OPENAI_BASE_URL / MEMORA_LLM_MODEL).
    Output is validated: unknown predicates, oversized strings and malformed JSON are dropped."""
    name = "llm-v1"

    def __init__(self, complete=None, model: str | None = None, confidence: float = 0.7):
        self.model = model or os.environ.get("MEMORA_LLM_MODEL", "gpt-4o-mini")
        self.confidence = confidence
        self._complete = complete or self._http_complete

    def _http_complete(self, prompt: str) -> str:
        import httpx

        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key and "api.openai.com" in base:
            raise RuntimeError("OPENAI_API_KEY is not set")
        r = httpx.post(f"{base}/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {key}"} if key else {},
                       json={"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    def extract(self, text: str, known_entities=frozenset()) -> list[FactCandidate]:
        prompt = PROMPT.format(preds=sorted(PREDICATES), text=text.replace("{", "(").replace("}", ")"))
        try:
            raw = self._complete(prompt)
        except Exception:
            return []  # extraction failure must never block storing the episode
        return parse_llm_output(raw, self.confidence)


def parse_llm_output(raw: str, confidence: float = 0.7) -> list[FactCandidate]:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for it in data if isinstance(data, list) else []:
        if not isinstance(it, dict):
            continue
        op, subj, pred, obj, qual = (it.get("op", "assert"), it.get("subject", ""), it.get("predicate", ""),
                                     it.get("object", ""), it.get("qualifier", "") or "")
        if op not in ("assert", "retract") or pred not in PREDICATES:
            continue
        if not all(isinstance(x, str) for x in (subj, obj, qual)):
            continue
        subj, obj, qual = _clean(subj), _clean(obj), _clean(qual).lower()
        if not subj or not obj or max(len(subj), len(obj), len(qual)) > 80:
            continue
        subj = USER if subj.lower() in ("user", "i", "me", "speaker") else subj
        out.append(FactCandidate(op, subj, pred, obj, qual, confidence))
    return _dedupe(out)
