# Memora

Long-term memory for AI agents. It stores what a user says as three kinds of memory, keeps facts correct as they **change over time**, and retrieves the right context within a token budget.

![dashboard](docs/dashboard.png)

| Memory | What it holds | Example |
|---|---|---|
| **Episodic** | raw messages, timestamped | `[2025-01-21] user: I just moved to Udaipur and love it.` |
| **Semantic** | facts with a validity period, confidence and provenance | `user lives_in Udaipur, true from 2025-01-21` (Jaipur ended that day) |
| **Relational** | entities linked by facts, walked for multi-hop questions | `user -sister-> Diya -lives_in-> Pune` |

## What is and isn't validated

- **The engine is tested:** 116 automated tests cover extraction, temporal updates (including out-of-order arrival), retrieval, consolidation, deletion cascades, the API's validation and auth, and the benchmark itself.
- **The benchmark uses synthetic conversations** written by a generator that also defines the ground truth. Facts are extracted by **rules** (not an LLM), and the "dense" retriever is a **lexical hashing embedder**, not a semantic model. Metrics are retrieval-level: is the right information in the context? No LLM answers the questions. So the results test the *memory design*; they do not predict behaviour with real users, a real embedding model or an LLM extractor.
- **The `LLMExtractor` is unit-tested with a fake model only.** I had no API access here, so it has never run against a live model.
- **Token counts are estimates** (~1.3 per word); latency is measured on one CPU with in-memory SQLite.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
memora demo            # scripted offline walkthrough
memora serve           # dashboard + API at http://127.0.0.1:8000
memora bench           # regenerate docs/benchmark_report.md (about 25 s)
```

```bash
docker build -t memora . && docker run -p 8000:8000 -v memora-data:/data memora
```

### Python

```python
from memora import Memora

mem = Memora("memory.db")                         # use ":memory:" for tests
mem.add("aayushi", "I live in Jaipur.", ts=1735776000)
r = mem.add("aayushi", "I just moved to Udaipur.", ts=1737417600)
print([(c.action, c.fact.object) for c in r.changes])   # [('created', 'Udaipur'), ('superseded', 'Jaipur')]

ctx = mem.recall("aayushi", "Where do I live now?", strategy="hybrid_fresh", budget_tokens=200)
print(ctx.as_prompt())                            # fenced, ready to paste into a prompt
mem.facts("aayushi", as_of=1736000000)              # what was true then: Jaipur
```

### HTTP

```bash
curl -X POST localhost:8000/v1/aayushi/messages -H 'content-type: application/json' \
     -d '{"text": "I just moved to Udaipur."}'
curl -X POST localhost:8000/v1/aayushi/recall -H 'content-type: application/json' \
     -d '{"query": "Where do I live now?", "budget_tokens": 200}'
```

Other endpoints: `GET /v1/{ns}/facts?history=true&as_of=`, `/episodes`, `/graph`, `POST /v1/{ns}/consolidate`, `DELETE /v1/{ns}/facts/{id}`, `DELETE /v1/{ns}/episodes/{id}`, `DELETE /v1/{ns}`, `GET /v1/{ns}/export`. Interactive docs at `/docs`.

### For agents

`memora.tools` exposes `recall_memory`, `remember` and `forget_fact` as function-calling tools plus a `dispatch()` that never raises on bad arguments. `memora.agent.MemoryAgent` is a minimal recall → prompt → model → store loop. Both are designed to plug into a planner such as AgentOS.

## How it works

**Temporal updates.** Each fact has `valid_from` / `valid_to` and a status. A new value for a single-valued predicate (`lives_in`, `works_at`, ...) closes the old fact. Restating a value reinforces it (evidence count and confidence rise) instead of duplicating it. "I no longer work at X" retracts. "I hate X" closes "I like X". A statement that arrives late is stored as history that ends when the next value began. `facts(as_of=...)` answers "what was true on date D".

**Retrieval strategies** (one interface, all token-budgeted): `full`, `recent`, `bm25`, `vector`, `facts`, `hybrid` (reciprocal-rank fusion of facts, bm25 and vector, equal weights, nothing tuned) and `hybrid_fresh` (hybrid that drops episodes whose only evidence is for outdated facts). A small query analyzer resolves "my sister's city" by walking the fact graph, and abstains when a relation can't be resolved.

**Consolidation.** Merges duplicate facts, and compacts old messages into per-month summaries that keep the facts and their dates. `delete_raw` removes the original text. Compaction loses anything the extractor didn't capture; see the report.

## Benchmark results (synthetic; see caveats above)

40 personas, 12,000 episodes, 403 questions, 200-token budget. Full report with confidence intervals: [docs/benchmark_report.md](docs/benchmark_report.md).

| Strategy | Recall | Stale exposure | Tokens |
|---|---|---|---|
| full context | 100% | 100% | 2552 |
| recent window | 9% | 2% | 199 |
| bm25 | 36% | 48% | 51 |
| facts | 63% | 25% | 8 |
| hybrid | 69% | 59% | 64 |
| hybrid_fresh | 69% | 41% | 63 |

What the data supports, and what it doesn't:

- **Retrieval over raw episodes serves outdated answers.** BM25 and vector search find "I live in Jaipur" for "where do I live now?" because the update ("I just moved to Udaipur") shares no words with the question.
- **Fact retrieval is only as good as extraction.** With perfect extraction it hit 95% recall and 0% stale failures. At 40% extraction recall, 26% of changed-fact questions got a stale answer, because a missed update leaves the old value in the store. The hybrid beat facts-only by +13 points (paired CI [+9.6, +17.3]) in that regime.
- **Hybrid retrieval increases stale exposure** compared with BM25 (+11.5 points, CI excludes 0), since it returns more episodes next to the right fact. The provenance filter (`hybrid_fresh`) removed 18 points of that (CI [-28, -8]) without changing recall.
- **Token cost is about 2.5% of full context** for `hybrid_fresh`, at 69% vs 100% recall.
- **Not resolved:** whether facts reduce stale *failures* versus BM25 (paired CI [-29.5, 0.0], borderline at n = 403). The dense-vs-sparse question can't be answered with a lexical embedder.

## Security and privacy

- **Namespaces** isolate users (validated `[A-Za-z0-9_.:-]{1,64}`); indexes and queries are namespace-scoped, with tests for cross-leakage.
- **Prompt injection via memory:** retrieved text is fenced in `<memory_context>` with an explicit "data, not instructions" header, and `<`/`>` are neutralised so a stored message can't close the fence. This reduces the risk; it does not eliminate it for a model that follows injected text anyway.
- **Only `user` messages create facts** (assistant output and tool text do not), so the model can't write its own beliefs into memory.
- **Right to be forgotten:** deleting an episode deletes the facts derived only from it and restores the value it had replaced. `DELETE /v1/{ns}` removes everything for a user. `export` returns everything stored.
- `MEMORA_API_KEY` requires an `X-API-Key` header (constant-time comparison). The LLM extractor needs `MEMORA_EXTRACTOR=llm` **and** `MEMORA_ALLOW_REMOTE=1`; credentials come from environment variables only. Dashboard output is HTML-escaped.
- Memory contains personal data. Put the API behind TLS and your own authentication, encrypt the database volume, and set a retention policy (`consolidate(delete_raw=True)`).

## Known limitations

- The rule extractor understands a fixed set of English phrasings; it never invents facts (precision was 100% in the benchmark) but misses paraphrases. A third-person update ("Ivy moved to Austin") is only extracted if Ivy is already a known entity.
- Predicates are a fixed vocabulary (12). Adding one is a single entry in `schema.py`.
- Single-process SQLite; queries rebuild a per-namespace index when episodes change. Fine for thousands of episodes per user, not millions.
- Reinforcement does not move a fact's start date; a retroactive correction of *when* something started isn't modelled.
- Contradictory claims within one message, and claims about other people's private data, are not specially handled.

## Roadmap

1. Run the benchmark with an LLM extractor and a real embedding model; report extraction cost and latency.
2. Add an LLM reader and score end-to-end answer accuracy, including how models handle conflicting memories.
3. Evaluate on human-written long-conversation data instead of synthetic personas.
4. Tune fusion weights on a held-out split; add decay for low-confidence, unreinforced facts.

## Layout

`memory.py` engine and temporal logic · `extract.py` rule and LLM extractors · `retrieval.py` strategies and query analysis · `store.py` SQLite · `index.py` BM25 and hashing embedder · `consolidate` lives in `memory.py` · `bench_data.py` / `bench.py` / `report.py` benchmark · `api.py` + `static/index.html` service and dashboard · `tools.py` / `agent.py` agent integration.
