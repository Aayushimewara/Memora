"""Tokenisation, a light stemmer, and a token-count estimate."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9][a-z0-9'\-]*")

STOP = set("""a an the is are was were be been am i me my mine we our you your it its this that these those of in on at to for
from by with and or as which who whom whose has have had do does did not no also then than so such can could may might
will would what where when how why now currently today these days still just really very there here about into up out
if but any some all""".split())


def count_tokens(text: str) -> int:
    """Rough LLM-token estimate (~1.3 tokens per word). Used for budgets and for reporting."""
    return max(1, round(len(text.split()) * 1.3))


def stem(w: str) -> str:
    """Deliberately tiny stemmer: live/lives/living -> liv, work/works/working -> work."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_stems(text: str) -> list[str]:
    return [stem(t.strip("'-")) for t in tokenize(text) if t not in STOP and t.strip("'-")]
