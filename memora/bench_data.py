"""Synthetic long-conversation generator with ground truth.

Each persona has facts that change over time (moves, job changes), stable facts, a sibling whose city
changes, and many distractor turns. A fraction of statements (`paraphrase_rate`) are written in phrasing the
rule extractor cannot parse, and a fraction of questions (`hard_query_rate`) avoid the keywords the query
analyzer knows. Both exist so the benchmark does not simply test the extractor on its own templates."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone

DAY = 86400.0
T0 = 1735689600.0  # 2025-01-01 UTC

CITIES = ["Boston", "Austin", "Denver", "Seattle", "Portland", "Chicago", "Miami", "Atlanta", "Dallas", "Phoenix", "Nashville",
          "Detroit", "Pittsburgh", "Cleveland", "Madison", "Raleigh", "Tucson", "Omaha", "Tampa", "Orlando", "Sacramento",
          "Honolulu", "Anchorage", "Boise", "Albany", "Richmond", "Savannah", "Charleston", "Lisbon", "Dublin", "Toronto",
          "Vancouver", "Montreal", "Berlin", "Madrid", "San Diego", "Salt Lake City", "Kansas City", "New Orleans"]
COMPANIES = ["Initech", "Globex", "Hooli", "Umbrella", "Soylent", "Vandelay", "Acme", "Wonka", "Cyberdyne", "Tyrell",
             "Wayne Enterprises", "Pied Piper", "Dunder Mifflin", "Massive Dynamic", "Oscorp", "Aperture", "Black Mesa",
             "Monarch", "Nakatomi", "Bluth Company", "Sterling Cooper", "Rekall", "Weyland", "Oceanic", "Genco", "Stark Industries"]
USER_NAMES = ["Sam", "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Quinn", "Drew", "Harper",
              "Rowan", "Skyler", "Reese", "Emerson", "Finley", "Parker", "Sage", "Blake"]
SIB_NAMES = ["Maya", "Priya", "Noah", "Liam", "Chloe", "Owen", "Zara", "Ethan", "Leah", "Omar", "Nina", "Theo", "Ivy", "Hugo", "Lena"]
PET_NAMES = ["Biscuit", "Pepper", "Mochi", "Waffles", "Ziggy", "Luna", "Cosmo", "Juniper", "Pickle", "Noodle", "Maple", "Bean", "Olive", "Tofu", "Nacho"]
SPECIES = ["dog", "cat", "rabbit", "parrot", "hamster"]
FOODS = ["sushi", "tacos", "ramen", "pizza", "pancakes", "dumplings", "falafel", "curry", "lasagna", "burritos"]
ALLERGENS = ["peanuts", "shellfish", "strawberries", "kiwi", "almonds", "mushrooms"]

T = {  # extractable templates, paraphrases the rules cannot parse
    "lives_in": (["I live in {v}.", "I just moved to {v}.", "I'm living in {v} now.", "We moved to {v} last week."],
                 ["Big news, I've packed up and relocated to {v}.", "Home is officially {v} now.", "Just unpacked my last box here in {v}."]),
    "works_at": (["I work at {v}.", "I started a new job at {v}.", "I'm now working for {v}.", "I got a job at {v}."],
                 ["Monday was my first day over at {v}.", "I signed the offer from {v} today."]),
    "name": (["My name is {v}.", "Call me {v}."], ["Everyone at the gym just calls me {v}."]),
    "has_pet": (["I have a {sp} named {v}.", "I adopted a {sp} named {v}."], ["We brought home a {sp} last week, and {v} already owns the couch."]),
    "likes": (["I love {v}.", "I really enjoy {v}."], ["Nothing beats {v} in my book."]),
    "allergic_to": (["I'm allergic to {v}."], ["{v} makes my throat swell up, my doctor says it's an allergy."]),
    "sib_intro": (["My {rel} {n} lives in {v}."], ["{n} (my {rel}) texted me from {v}, sounds like a good place to be."]),
    "sib_move": (["{n} just moved to {v}.", "{n} relocated to {v}."], ["{n} sent me a photo from {v}; the move is official."]),
}
GENERIC = ["Thanks, that helps.", "Can you recommend a podcast about history?", "What's a good stretching routine for desk workers?",
           "I'm trying to decide what to cook this weekend.", "Remind me how compound interest works.", "That makes sense, thanks!",
           "Can you proofread this sentence for me?", "I'm feeling a bit tired today.", "What's the difference between baking soda and baking powder?",
           "Any tips for staying focused on long tasks?", "Let's continue with that outline.", "Could you summarize that in two lines?"]
HARD_DISTRACTORS = ["I read an article about housing prices in {city}.", "My cousin's company, {co}, just got acquired.",
                    "Thinking about visiting {city} next summer.", "Do you know any good restaurants in {city}?",
                    "I watched a documentary about {co} last night.", "A friend says {food} is overrated.",
                    "Someone I follow online lives in {city}.", "I used to live in {city} as a kid."]
ACKS = ["Got it.", "Sure, happy to help.", "Interesting, tell me more.", "Thanks for sharing that.", "Noted!"]
UNANSWERABLE = ["What is my job title?", "Who is my husband?", "What university do I study at?", "What is my favorite color?"]


@dataclass
class Event:
    kind: str
    facts: list          # [(subject, predicate, object, qualifier)]
    extractable: bool
    text: str = ""


@dataclass
class Turn:
    role: str
    text: str
    ts: float
    event: Event | None = None
    episode_id: int | None = None


@dataclass
class Question:
    id: str
    ns: str
    category: str        # current_changed | current_stable | historical | multihop | unanswerable
    text: str
    gold: list
    stale: list = field(default_factory=list)
    as_of: float | None = None
    hard: bool = False
    evidence: list = field(default_factory=list)   # indices into Persona.turns of the statements that support `gold`


@dataclass
class Persona:
    ns: str
    turns: list
    questions: list


def _month(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%B %Y")


def _distinct(rng, pool, n, exclude=()):
    return rng.sample([x for x in pool if x not in exclude], n)


def gen_persona(idx: int, seed: int = 0, n_turns: int = 150, paraphrase_rate: float = 0.3, hard_query_rate: float = 0.25) -> Persona:
    rng = random.Random(f"{seed}|{idx}")
    ns = f"p{idx:03d}"
    para = lambda: rng.random() < paraphrase_rate

    def stmt(key, **kw):
        ext, pa = T[key]
        extractable = not para()
        return (rng.choice(ext) if extractable else rng.choice(pa)).format(**kw), extractable

    user = rng.choice(USER_NAMES)
    n_city = rng.choices([1, 2, 3], [0.3, 0.5, 0.2])[0]
    cities = _distinct(rng, CITIES, n_city + 1)  # +1: sibling city
    sib_cities = [cities[-1]] + (_distinct(rng, CITIES, 1, exclude=cities)[:1] if rng.random() < 0.5 else [])
    cities = cities[:n_city]
    works = _distinct(rng, COMPANIES, rng.choices([1, 2], [0.5, 0.5])[0])
    sib_name, rel = rng.choice(SIB_NAMES), rng.choice(["sister", "brother"])
    species, pet = rng.choice(SPECIES), rng.choice(PET_NAMES)
    likes = _distinct(rng, FOODS, 2)
    allergen = rng.choice(ALLERGENS)

    def mk(kind, facts, text, ext):
        return Event(kind, facts, ext, text)

    chains: list[list[Event]] = []
    chains.append([mk("lives_in", [(" user", "lives_in", c, "")], *stmt("lives_in", v=c)) for c in cities])
    chains.append([mk("works_at", [("user", "works_at", c, "")], *stmt("works_at", v=c)) for c in works])
    t, e = stmt("sib_intro", rel=rel, n=sib_name, v=sib_cities[0])
    sib = [mk("sib_intro", [("user", "sibling", sib_name, rel), (sib_name, "lives_in", sib_cities[0], "")], t, e)]
    for c in sib_cities[1:]:
        t, e = stmt("sib_move", n=sib_name, v=c)
        sib.append(mk("sib_move", [(sib_name, "lives_in", c, "")], t, e))
    chains.append(sib)
    t, e = stmt("has_pet", sp=species, v=pet)
    chains.append([mk("has_pet", [("user", "has_pet", pet, species)], t, e)])
    for f in likes:
        t, e = stmt("likes", v=f)
        chains.append([mk("likes", [("user", "likes", f, "")], t, e)])
    t, e = stmt("allergic_to", v=allergen)
    chains.append([mk("allergic_to", [("user", "allergic_to", allergen, "")], t, e)])
    for ch in chains:   # fix the stray space I used above in subject strings
        for ev in ch:
            ev.facts = [(s.strip(), p, o, q) for s, p, o, q in ev.facts]

    order: list[Event] = []
    pending = [list(c) for c in chains]
    while any(pending):
        c = rng.choice([c for c in pending if c])
        order.append(c.pop(0))
    slots = sorted(rng.sample(range(1, n_turns - 6), len(order)))
    at = dict(zip(slots, order))

    taken = set(cities + works + sib_cities + likes + [allergen])
    d_city, d_co, d_food = [c for c in CITIES if c not in taken], [c for c in COMPANIES if c not in taken], [f for f in FOODS if f not in taken]
    turns: list[Turn] = []
    ts = T0
    for i in range(n_turns):
        ts += rng.uniform(0.4, 1.6) * DAY
        if i == 0:
            text, ext = stmt("name", v=user)
            ev = Event("name", [("user", "name", user, "")], ext, text)
        elif i in at:
            ev = at[i]
            text = ev.text
        else:
            ev = None
            if rng.random() < 0.3:
                text = rng.choice(HARD_DISTRACTORS).format(city=rng.choice(d_city), co=rng.choice(d_co), food=rng.choice(d_food or FOODS))
            else:
                text = rng.choice(GENERIC)
        turns.append(Turn("user", text, ts, ev))
        reply = f"Noted: {text}" if ev and rng.random() < 0.3 else rng.choice(ACKS)
        turns.append(Turn("assistant", reply, ts + 30))

    # ---------------- questions (ground truth from the event timeline)
    times: dict[tuple, list] = {}
    turn_of: dict[tuple, int] = {}   # (subject, predicate, object) -> index of the turn that stated it
    for ti, tr in enumerate(turns):
        if tr.event:
            for s, p, o, q in tr.event.facts:
                times.setdefault((s, p), []).append((tr.ts, o))
                turn_of[(s, p, o)] = ti
    end = turns[-1].ts
    qs: list[Question] = []

    def add(cat, text, gold, stale=(), as_of=None, hard=False, ev=()):
        qs.append(Question(f"{ns}-q{len(qs):02d}", ns, cat, text, list(gold), list(stale), as_of, hard, sorted(ev)))

    q_text = {
        "lives_in": (["Where do I live now?", "What city do I live in these days?"], ["Where should someone send me a postcard?", "Which town am I settled in at the moment?"]),
        "works_at": (["Where do I work?", "Who is my current employer?"], ["Who signs my paychecks right now?", "Which organisation do I show up for on weekdays?"]),
    }
    h_text = {
        "lives_in": (["Where did I live in {m}?"], ["Which town was I settled in around {m}?"]),
        "works_at": (["Where did I work in {m}?"], ["Which organisation paid me around {m}?"]),
    }
    for pred in ("lives_in", "works_at"):
        seq = times[("user", pred)]
        hard = rng.random() < hard_query_rate
        vals = [v for _, v in seq]
        add("current_changed" if len(seq) > 1 else "current_stable", rng.choice(q_text[pred][hard]), [vals[-1]], vals[:-1], hard=hard,
            ev=[turn_of[("user", pred, vals[-1])]])
        if len(seq) > 1:
            hard = rng.random() < hard_query_rate
            i = rng.randrange(len(seq) - 1)
            mid = (seq[i][0] + seq[i + 1][0]) / 2
            add("historical", rng.choice(h_text[pred][hard]).format(m=_month(mid)), [vals[i]], as_of=mid, hard=hard,
                ev=[turn_of[("user", pred, vals[i])]])
    sc = times[(sib_name, "lives_in")]
    add("multihop", f"Which city does my {rel} live in?", [sib_name, sc[-1][1]], [v for _, v in sc[:-1]],
        ev=[turn_of[("user", "sibling", sib_name)], turn_of[(sib_name, "lives_in", sc[-1][1])]])
    add("current_stable", "What is my name?", [user], ev=[turn_of[("user", "name", user)]])
    add("current_stable", f"What is my {species}'s name?", [pet], ev=[turn_of[("user", "has_pet", pet)]])
    add("current_stable", "What am I allergic to?", [allergen], ev=[turn_of[("user", "allergic_to", allergen)]])
    add("current_stable", "What foods do I like?", likes, ev=[turn_of[("user", "likes", f)] for f in likes])
    for text in rng.sample(UNANSWERABLE, 2):
        add("unanswerable", text, [])
    return Persona(ns, turns, qs)


def gen_dataset(n_personas: int = 40, seed: int = 0, **kw) -> list[Persona]:
    return [gen_persona(i, seed, **kw) for i in range(n_personas)]
