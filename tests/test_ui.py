"""Streamlit dashboard, run headlessly with Streamlit's AppTest. Skipped when streamlit is not installed."""
from datetime import date

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

UI = str(__import__("pathlib").Path(__file__).parents[1] / "memora" / "ui.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    for k in ("MEMORA_EXTRACTOR", "MEMORA_EMBEDDER", "MEMORA_LLM_PROVIDER", "MEMORA_LLM_API_KEY", "OPENAI_API_KEY", "MEMORA_ALLOW_REMOTE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MEMORA_DB", str(tmp_path / "ui.db"))
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_renders_all_tabs_with_no_errors(app):
    assert [t.label for t in app.tabs] == ["Add message", "Timeline", "Relationships", "Recall", "Ask", "Maintenance"]
    assert not app.exception and not app.error


def test_add_message_then_timeline_recall_and_supersession(app):
    for msg, d in (("I live in Boston.", date(2025, 1, 1)), ("I just moved to Austin.", date(2025, 2, 1))):
        app.text_area[0].set_value(msg).run()
        app.date_input[0].set_value(d).run()
        button(app, "Add").click().run()
        assert not app.exception and not app.error
    rows = app.dataframe[0].value                       # timeline: history on by default
    got = {(r["object"], r["status"]) for _, r in rows.iterrows()}
    assert ("Austin", "active") in got and ("Boston", "superseded") in got
    app.text_input(key="rq").set_value("Where do I live?").run()
    button(app, "Recall").click().run()
    assert not app.exception and any("Austin" in str(df.value) for df in app.dataframe)


def test_invalid_namespace_stops_with_an_error(app):
    app.sidebar.text_input[0].set_value("bad ns!").run()
    assert app.error and not app.exception


def test_ask_without_an_llm_explains_how_to_enable_it(app):
    app.text_input(key="aq").set_value("Where do I live?").run()
    button(app, "Ask").click().run()
    assert not app.exception and any("MEMORA_LLM_PROVIDER=ollama" in i.value for i in app.info)


def test_ask_answers_relationship_from_facts_without_an_llm(app):
    button(app, "Load example data").click().run()
    app.text_input(key="aq").set_value("Where does my sis live?").run()
    button(app, "Ask").click().run()
    assert not app.exception
    assert any("Maya lives in Denver" in item.value for item in app.success)


def test_load_example_data_populates_relationships(app):
    button(app, "Load example data").click().run()
    assert not app.exception and not app.error
    app.tabs[2].run()
    frames = [str(df.value) for df in app.dataframe]
    assert any("Maya" in frame and "sister" in frame and "Denver" in frame for frame in frames)


def test_compare_strategies_shows_no_answer_messages_without_facts_or_llm(app):
    app.text_input(key="rq").set_value("Where do I live?").run()
    button(app, "Compare all strategies").click().run()
    assert not app.exception
    assert any("Showing answers only when a strategy retrieves structured facts" in item.value for item in app.info)
    assert any("No answer found in this strategy's retrieved facts." in item.value for item in app.caption)


def test_compare_strategies_displays_local_fact_answer(app):
    button(app, "Load example data").click().run()
    app.text_input(key="rq").set_value("Where does my sis live?").run()
    button(app, "Compare all strategies").click().run()
    assert not app.exception
    assert any("Maya lives in Denver" in item.value for item in app.markdown)


def test_hostile_text_is_displayed_as_data(app):
    evil = "I live in <script>alert(1)</script> and work at \"Acme\" -> {x}"
    app.text_area[0].set_value(evil).run()
    button(app, "Add").click().run()
    assert not app.exception
    app.tabs[2].run()                                   # relationships tab renders the graph from stored text
    assert not app.exception
