import pytest

from memora.extract import LLMExtractor, RuleExtractor, parse_llm_output

R = RuleExtractor()


def ex(text, known=frozenset()):
    return [(c.op, c.subject, c.predicate, c.object, c.qualifier) for c in R.extract(text, known)]


@pytest.mark.parametrize("text,expected", [
    ("I live in San Francisco.", [("assert", "user", "lives_in", "San Francisco", "")]),
    ("I just moved to Austin and love it.", [("assert", "user", "lives_in", "Austin", "")]),
    ("I'm living in Lisbon now.", [("assert", "user", "lives_in", "Lisbon", "")]),
    ("I started a new job at Globex.", [("assert", "user", "works_at", "Globex", "")]),
    ("I have a dog named Biscuit.", [("assert", "user", "has_pet", "Biscuit", "dog")]),
    ("I'm allergic to peanuts.", [("assert", "user", "allergic_to", "peanuts", "")]),
    ("I love sushi.", [("assert", "user", "likes", "sushi", "")]),
    ("My name is Sam.", [("assert", "user", "name", "Sam", "")]),
    ("I work as a data analyst at Initech.", [("assert", "user", "job_title", "data analyst", "")]),
])
def test_first_person_assertions(text, expected):
    assert ex(text) == expected


@pytest.mark.parametrize("text", [
    "I used to live in Berlin as a kid.", "I read an article about housing in Paris.", "My cousin's company, Acme, got acquired.",
    "I like to run.", "My sister is visiting next week.", "Thinking about visiting Denver next summer.",
    "Big news, I've packed up and relocated to Austin.", "Someone I follow online lives in Boston.", "What city do I live in?",
])
def test_non_facts_are_not_extracted(text):
    assert ex(text) == []


def test_retractions_do_not_also_assert():
    assert ex("I no longer work at Initech.") == [("retract", "user", "works_at", "Initech", "")]
    assert ex("I don't live in Boston anymore.") == [("retract", "user", "lives_in", "Boston", "")]
    assert ex("I quit my job at Initech.") == [("retract", "user", "works_at", "Initech", "")]
    assert ex("I stopped liking jazz.") == [("retract", "user", "likes", "jazz", "")]


def test_relations_and_third_person():
    assert ex("My sister Maya lives in Dallas.") == [("assert", "user", "sibling", "Maya", "sister"),
                                                      ("assert", "Maya", "lives_in", "Dallas", "")]
    assert ex("Maya just moved to Denver.") == []                                   # unknown entity: ignored
    assert ex("Maya just moved to Denver.", {"Maya"}) == [("assert", "Maya", "lives_in", "Denver", "")]


def test_sentence_noise_words_are_not_entities():
    assert ex("I moved to The Hague.") == []        # "The" is excluded as a sentence-start word


def test_llm_output_validation():
    good = '[{"op":"assert","subject":"I","predicate":"lives_in","object":"Paris"}]'
    assert [(c.subject, c.object, c.confidence) for c in parse_llm_output(good)] == [("user", "Paris", 0.7)]
    for bad in ["no json", "[{not json}]", '[{"predicate":"hacks","object":"x","subject":"user"}]',
                '[{"predicate":"lives_in","object":' + '"x"' * 0 + '"' + "a" * 200 + '","subject":"user"}]',
                '[{"predicate":"lives_in","object":5,"subject":"user"}]', '{"predicate":"lives_in"}', "[1,2]"]:
        assert parse_llm_output(bad) == [], bad


def test_llm_extractor_failure_never_raises():
    def boom(prompt):
        raise RuntimeError("down")
    assert LLMExtractor(complete=boom).extract("I live in Paris.") == []
    seen = {}
    LLMExtractor(complete=lambda p: seen.setdefault("p", p) and "[]").extract("hello {x} world")
    assert "{x}" not in seen["p"]      # braces in user text must not break prompt formatting
