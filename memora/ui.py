"""Streamlit dashboard for Memora.

    memora ui                      (or:  streamlit run memora/ui.py)

It uses the Memora engine in-process and the same MEMORA_* environment variables as the API
(MEMORA_DB, MEMORA_EXTRACTOR, MEMORA_EMBEDDER, MEMORA_LLM_PROVIDER ...), so both see the same database."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone

import streamlit as st

from memora.answer import answer_from_facts, answerer_from_env
from memora.api import memora_from_env
from memora.retrieval import STRATEGIES
from memora.schema import fmt_date
from memora.store import check_ns

st.set_page_config(page_title="Memora", page_icon="🧠", layout="wide")


@st.cache_resource
def get_mem():
    return memora_from_env()


def day_end(d: date) -> float:
    return datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp()


def fact_rows(facts) -> list[dict]:
    return [{"id": f.id, "subject": f.subject, "predicate": f.predicate, "object": f.object, "qualifier": f.qualifier,
             "from": fmt_date(f.valid_from), "to": fmt_date(f.valid_to) if f.valid_to is not None else "—",
             "status": f.status, "confidence": round(f.confidence, 2), "evidence": f.evidence,
             "extractor": f.extractor or "—", "sources": ", ".join(map(str, f.sources))} for f in facts]


def item_rows(items) -> list[dict]:
    return [{"kind": i.kind, "text": i.text, "score": round(i.score, 4), "tokens": i.tokens} for i in items]


def dot_escape(s: str) -> str:
    return s.replace("\\", "").replace('"', "'")


EXAMPLE_MESSAGES = [
    (90, "I live in Boston."),
    (75, "My sister Maya lives in Dallas."),
    (60, "I work at Acme."),
    (45, "I just moved to Austin."),
    (30, "Maya just moved to Denver."),
    (15, "I have a dog named Biscuit."),
]


mem = get_mem()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🧠 Memora")
    ns = st.text_input("Namespace", value="demo", help="Memories are isolated per namespace (one per user or agent).")
    use_as_of = st.checkbox("View as of a date", help="Time-travel: show what Memora believed on that day.")
    as_of = day_end(st.date_input("As of", value=date.today())) if use_as_of else None
    st.caption(f"extractor: `{mem.extractor.name}`  \nembedder: `{mem.embedder_name}`  \nfact vectors: `{mem.fact_vectors}`")
    st.caption("Add a message, then ask about it in the Recall tab. Change a fact and watch the old one move to history.")

try:
    check_ns(ns)
except ValueError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    if st.button("Load example data"):
        now = datetime.now(timezone.utc)
        for days_ago, message in EXAMPLE_MESSAGES:
            mem.add(ns, message, ts=(now - timedelta(days=days_ago)).timestamp())
        st.success("Example memories added. Explore Timeline, Relationships, and Recall.")

tab_add, tab_time, tab_graph, tab_recall, tab_ask, tab_maint = st.tabs(
    ["Add message", "Timeline", "Relationships", "Recall", "Ask", "Maintenance"])

# ------------------------------------------------------------------ add
with tab_add:
    text = st.text_area("Message", placeholder="I live in Boston and work at Acme.", height=100)
    when = st.date_input("Message date", value=date.today(), help="Back-date a message to build a history.")
    if st.button("Add", type="primary", disabled=not text.strip()):
        try:
            ts = datetime.combine(when, datetime.now(timezone.utc).time(), tzinfo=timezone.utc).timestamp()
            res = mem.add(ns, text, ts=ts)
        except ValueError as e:
            st.error(str(e))
        else:
            if res.extraction and res.extraction.error:
                st.warning(f"{res.extraction.extractor}: {res.extraction.error}"
                           + (" (rule extractor used as fallback)" if res.extraction.fallback_used else ""))
            if res.changes:
                for c in res.changes:
                    st.write(f"**{c.action}** " + (f"`{c.fact.subject} · {c.fact.predicate} · {c.fact.object}`" if c.fact else c.detail))
            else:
                st.info("Stored as an episode. No structured fact found in this message.")

# ------------------------------------------------------------------ timeline
with tab_time:
    history = st.checkbox("Include history (superseded and retracted facts)", value=True, disabled=as_of is not None)
    facts = mem.facts(ns, as_of=as_of, include_history=history and as_of is None)
    if facts:
        st.dataframe(fact_rows(sorted(facts, key=lambda f: (f.subject, f.predicate, f.valid_from))), use_container_width=True, hide_index=True)
        c1, c2 = st.columns([3, 1])
        fid = c1.selectbox("Forget a fact", [None] + [f.id for f in facts],
                           format_func=lambda i: "—" if i is None else next(f"#{f.id} {f.predicate}: {f.object}" for f in facts if f.id == i))
        if c2.button("Forget", disabled=fid is None):
            mem.forget_fact(ns, fid)
            st.rerun()
    else:
        st.info("No facts yet. Add a message first.")

# ------------------------------------------------------------------ graph
with tab_graph:
    g = mem.graph(ns, as_of=as_of)
    if len(g["nodes"]) > 1:
        dot = ["digraph G { rankdir=LR; node [shape=box, style=rounded];"]
        for n in g["nodes"]:
            dot.append(f'"{dot_escape(n["id"])}" [label="{dot_escape(n["label"])}"];')
        for e in g["edges"]:
            dot.append(f'"{dot_escape(e["source"])}" -> "{dot_escape(e["target"])}" [label="{dot_escape(e["label"])}"];')
        st.graphviz_chart("\n".join(dot) + "}")
        labels = {n["id"]: n["label"] for n in g["nodes"]}
        relationships = [
            {"From": labels.get(e["source"], e["source"]), "Relationship": e["label"],
             "To": labels.get(e["target"], e["target"])}
            for e in g["edges"]
        ]
        if relationships:
            st.subheader("Relationships")
            st.dataframe(relationships, use_container_width=True, hide_index=True)
        attrs = [{"entity": n["label"], "attribute": k, "values": ", ".join(v)} for n in g["nodes"] for k, v in n["attributes"].items()]
        if attrs:
            st.dataframe(attrs, use_container_width=True, hide_index=True)
    else:
        st.info("No relationships yet. Try: “My sister Maya lives in Dallas.”")

# ------------------------------------------------------------------ recall
with tab_recall:
    q = st.text_input("Query", placeholder="Where do I live?", key="rq")
    c1, c2 = st.columns(2)
    strategy = c1.selectbox("Strategy", STRATEGIES, index=STRATEGIES.index("hybrid_fresh"))
    budget = c2.slider("Token budget", 50, 1000, 300, step=10)
    b1, b2, _ = st.columns([1, 1, 4])
    run_one = b1.button("Recall", type="primary", disabled=not q.strip())
    run_all = b2.button("Compare all strategies", disabled=not q.strip())
    try:
        if run_one:
            r = mem.recall(ns, q, strategy, budget, as_of)
            st.caption(f"{len(r.items)} items · {r.tokens} tokens · {r.latency_ms:.1f} ms")
            if r.items:
                st.dataframe(item_rows(r.items), use_container_width=True, hide_index=True)
            else:
                st.info("Nothing relevant retrieved.")
        if run_all:
            try:
                answerer = answerer_from_env(mem)
            except (RuntimeError, ValueError) as e:
                st.info(f"LLM answering is unavailable: {e} Showing answers only when a strategy retrieves structured facts.")
                for s in STRATEGIES:
                    with st.expander(s, expanded=s in ("hybrid", "hybrid_fresh")):
                        local_answer = answer_from_facts(
                            mem, ns, q, as_of, strategy=s, budget_tokens=budget,
                        )
                        if local_answer:
                            st.write(local_answer)
                        else:
                            st.caption("No answer found in this strategy's retrieved facts.")
            else:
                for s in STRATEGIES:
                    with st.expander(s, expanded=s in ("hybrid", "hybrid_fresh")):
                        answer = answerer.answer(
                            ns, q, as_of=as_of, today=datetime.now(timezone.utc).timestamp(),
                            strategy=s, budget_tokens=budget,
                        )
                        if answer.status == "answered":
                            st.write(answer.answer)
                        elif answer.status == "abstained":
                            st.caption("No answer found in the retrieved memories.")
                        else:
                            st.error(f"Could not generate an answer: {answer.reason}")
    except ValueError as e:
        st.error(str(e))

# ------------------------------------------------------------------ ask
with tab_ask:
    question = st.text_input("Question", placeholder="Where does my sister live?", key="aq")
    if st.button("Ask", type="primary", disabled=not question.strip()):
        local_answer = answer_from_facts(mem, ns, question, as_of)
        if local_answer:
            st.success(local_answer)
        else:
            try:
                answerer = answerer_from_env(mem)
            except (RuntimeError, ValueError) as e:
                st.info(f"No answer found in your saved facts. {e}\n\nFree and local: install Ollama, run "
                        "`ollama pull llama3.2:3b`, then start with `MEMORA_LLM_PROVIDER=ollama memora ui`.")
            else:
                with st.spinner("Thinking…"):
                    a = answerer.answer(ns, question, as_of=as_of, today=datetime.now(timezone.utc).timestamp())
                if a.status == "answered":
                    st.success(a.answer)
                    st.caption(f"confidence: {a.confidence if a.confidence is not None else 'n/a'}")
                elif a.status == "abstained":
                    st.warning(f"I don't know. ({a.reason})")
                else:
                    st.error(a.reason)
                if a.sources:
                    st.write("Memories used")
                    st.dataframe(item_rows(a.sources), use_container_width=True, hide_index=True)
                tok = f"{a.prompt_tokens}{' (estimated)' if a.tokens_estimated else ''} in / {a.completion_tokens} out" if a.llm_called else "no LLM call"
                st.caption(f"retrieval {a.retrieval_ms:.1f} ms · model {a.llm_ms:.0f} ms · tokens: {tok}")

# ------------------------------------------------------------------ maintenance
with tab_maint:
    st.subheader("Consolidate")
    days = st.number_input("Compact messages older than (days, 0 = only merge duplicate facts)", min_value=0, value=0)
    delete_raw = st.checkbox("Delete the original messages after summarising (irreversible)")
    if st.button("Consolidate"):
        st.json(mem.consolidate(ns, older_than_days=days or None, delete_raw=delete_raw))
    st.subheader("Export")
    st.download_button("Download namespace as JSON", json.dumps(mem.export(ns), indent=2, default=str), file_name=f"{ns}.json", mime="application/json")
    st.subheader("Danger zone")
    if st.checkbox(f"I want to delete everything in “{ns}”") and st.button("Delete namespace"):
        st.write(mem.forget_namespace(ns))
