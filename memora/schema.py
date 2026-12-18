"""The predicate vocabulary and how facts are rendered as text."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

USER = "user"


@dataclass(frozen=True)
class PredDef:
    single: bool                    # single-valued: a new value supersedes the old one
    template: str                   # rendered with {s} {o} {q}
    entity_object: bool = False     # object is an entity (creates a graph edge)
    conflicts: tuple[str, ...] = () # predicates this one contradicts for the same object


PREDICATES: dict[str, PredDef] = {
    "name":       PredDef(True,  "{s}'s name is {o}"),
    "lives_in":   PredDef(True,  "{s} lives in {o}", entity_object=True),
    "works_at":   PredDef(True,  "{s} works at {o}", entity_object=True),
    "job_title":  PredDef(True,  "{s} works as a {o}"),
    "studies_at": PredDef(True,  "{s} studies at {o}", entity_object=True),
    "likes":      PredDef(False, "{s} likes {o}", conflicts=("dislikes",)),
    "dislikes":   PredDef(False, "{s} dislikes {o}", conflicts=("likes",)),
    "allergic_to": PredDef(False, "{s} is allergic to {o}"),
    "has_pet":    PredDef(False, "{s} has a {q} named {o}"),
    "sibling":    PredDef(False, "{o} is {s}'s {q}", entity_object=True),
    "spouse":     PredDef(True,  "{o} is {s}'s {q}", entity_object=True),
    "knows":      PredDef(False, "{o} is {s}'s {q}", entity_object=True),
}

# Words in a question that point at a predicate (see retrieval.analyze).
LEXICON: dict[str, tuple[str, ...]] = {
    "name": ("name", "called"),
    "lives_in": ("live", "lives", "living", "city", "home", "moved", "reside", "address", "town"),
    "works_at": ("work", "works", "working", "employer", "company", "office"),
    "job_title": ("job", "role", "title", "position", "profession"),
    "studies_at": ("study", "studying", "university", "school", "college"),
    "likes": ("like", "likes", "love", "enjoy", "favorite", "favourite", "prefer"),
    "dislikes": ("dislike", "dislikes", "hate"),
    "allergic_to": ("allergic", "allergy", "allergies"),
    "has_pet": ("pet", "pets", "dog", "cat", "puppy", "kitten", "parrot", "rabbit", "hamster", "fish", "turtle"),
}

# Relation words: word -> (predicate, qualifier). Used for multi-hop questions ("my sister's city").
RELATION_WORDS: dict[str, tuple[str, str]] = {
    "sister": ("sibling", "sister"), "sis": ("sibling", "sister"),
    "brother": ("sibling", "brother"), "sibling": ("sibling", ""),
    "wife": ("spouse", "wife"), "husband": ("spouse", "husband"), "spouse": ("spouse", ""), "partner": ("spouse", "partner"),
    "friend": ("knows", "friend"), "boss": ("knows", "boss"), "coworker": ("knows", "coworker"),
    "colleague": ("knows", "colleague"), "roommate": ("knows", "roommate"), "neighbor": ("knows", "neighbor"),
    "mentor": ("knows", "mentor"),
}
RELATION_PREDICATES = {"sibling", "spouse", "knows"}


def fmt_date(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def render_fact(f, with_time: bool = True) -> str:
    """Natural-language sentence for a fact, optionally with its validity period."""
    d = PREDICATES[f.predicate]
    s = "User" if f.subject == USER else f.subject
    q = f.qualifier or ("pet" if f.predicate == "has_pet" else "contact")
    text = d.template.format(s=s, o=f.object, q=q)
    if with_time:
        if f.valid_to is None:
            text += f" (since {fmt_date(f.valid_from)})"
        else:
            text += f" ({fmt_date(f.valid_from)} to {fmt_date(f.valid_to)})"
    return text
