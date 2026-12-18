# Memora

Memora helps AI applications remember useful details between conversations. It keeps original messages, extracts facts, tracks when those facts change, and finds relevant memories later.

It stores:

| Type | Meaning | Example |
|---|---|---|
| **Messages** | What the user said, with a timestamp | “I just moved to Udaipur.” |
| **Facts** | Details extracted from messages, including their history | Lives in Udaipur now; previously lived in Jaipur. |
| **Relationships** | Links between people and things | Diya is the user's sister and lives in Pune. |

## Quick Start

```bash
pip install -e ".[dev]"
memora ui       # Dashboard: http://localhost:8501
memora serve    # API: http://127.0.0.1:8000/docs
memora demo     # Offline walkthrough
memora bench    # Generate the retrieval benchmark
memora compare  # Compare baseline and improved configurations
pytest -q
```

The development extra includes the dashboard. Add `,embeddings` to the install command to enable Sentence Transformers. In the dashboard, click **Load example data** to try the timeline and relationship graph.

## Recall, Facts, and Ask

**Recall** is the search screen. Choose a strategy to see the memories it finds. **Facts** is one strategy: it searches details Memora extracted, rather than only matching words in old messages. The default Recall strategy is `hybrid_fresh`, which combines facts and message search while filtering some outdated messages.

**Ask** tries to give a direct answer. Simple questions may be answered locally from saved facts; more open-ended questions need an LLM. If there is not enough supporting information, Memora should say it cannot answer rather than guess.

Example: after “My sister Maya lives in Dallas” and “Maya moved to Denver,” Facts can follow the sister relationship and return Denver as her current city. A message-search strategy may return both statements.

| Strategy | What it searches |
|---|---|
| `full` | All available messages |
| `recent` | Newest messages first |
| `bm25` | Messages sharing important words with the question |
| `vector` | Messages with similar vectors; the default hashing vectors are lightweight, not a language model |
| `facts` | Extracted details such as current locations, jobs, and relationships |
| `hybrid` | Facts, keyword search, and vector search |
| `hybrid_fresh` | Hybrid search with messages supported only by outdated facts filtered out |

## Docker

```bash
docker build -t memora .
docker run -p 8000:8000 -v memora-data:/data memora
```

## Using Memora

### Python

```python
from memora import Memora

mem = Memora("memory.db")  # Use ":memory:" for tests

mem.add("aayushi", "I live in Jaipur.", ts=1735776000)

result = mem.add(
    "aayushi",
    "I just moved to Udaipur.",
    ts=1737417600
)

print([(c.action, c.fact.object) for c in result.changes])
# [('created', 'Udaipur'), ('superseded', 'Jaipur')]

context = mem.recall(
    "aayushi",
    "Where do I live now?",
    strategy="hybrid_fresh",
    budget_tokens=200
)

print(context.as_prompt())

# Retrieve facts that were true at an earlier date
mem.facts("aayushi", as_of=1736000000)
```

Memora preserves previous values as historical facts instead of simply overwriting them. The `as_of` parameter allows retrieval based on a specific date.

### HTTP API

Add a message:

```bash
curl -X POST localhost:8000/v1/aayushi/messages \
  -H 'content-type: application/json' \
  -d '{"text": "I just moved to Udaipur."}'
```

Retrieve relevant memories:

```bash
curl -X POST localhost:8000/v1/aayushi/recall \
  -H 'content-type: application/json' \
  -d '{"query": "Where do I live now?", "budget_tokens": 200}'
```

For grounded question answering:

`POST /v1/{ns}/answer`

Request:

```json
{"question": "Where do I live now?"}
```

The endpoint returns an answer with the memories it cites, or an explicit abstention. It requires an LLM configuration and returns HTTP 503 if one is unavailable. Memory retrieval continues to work without an LLM.

**Other API endpoints:**

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/v1/{ns}/facts?history=true&as_of=` | Retrieve facts and history |
| GET | `/v1/{ns}/episodes` | Retrieve stored episodes |
| GET | `/v1/{ns}/graph` | Retrieve entity relationships |
| POST | `/v1/{ns}/consolidate` | Consolidate memories |
| DELETE | `/v1/{ns}/facts/{id}` | Delete a fact |
| DELETE | `/v1/{ns}/episodes/{id}` | Delete an episode |
| DELETE | `/v1/{ns}` | Delete all namespace data |
| GET | `/v1/{ns}/export` | Export stored information |

Interactive API documentation is available at `/docs`.

### AI Agent Integration

The `memora.tools` module provides function-calling tools:

- `recall_memory` – Retrieve relevant memories.
- `remember` – Store new information.
- `forget_fact` – Remove a stored fact.
- `answer_from_memory` – Return a cited answer or explicit abstention.

Additional functionality:

- `dispatch()` handles tool calls without raising exceptions for invalid arguments.
- `get_tools(answering=True)` includes `answer_from_memory`.
- `memora.agent.MemoryAgent` provides a basic recall → prompt → model → store workflow.

These components are designed to integrate with planners such as AgentOS.

## Configuration

Memora works offline by default using rule-based extraction and lexical hashing. No external model or API key is required for the default setup.

All configuration is handled through environment variables.

| Variable | Default / values | Description |
|---|---|---|
| `MEMORA_DB` | `memora.db` | SQLite database path |
| `MEMORA_EXTRACTOR` | `rules`, `llm`, `llm-only` | Rules are the default. `llm` falls back to rules on errors; `llm-only` does not. |
| `MEMORA_EMBEDDER` | `hashing`, `st`, `st:<model>` | Hashing is the default. `st` uses Sentence Transformers and downloads `all-MiniLM-L6-v2` on first use. |
| `MEMORA_MIN_COSINE` | `0.12` hashing, `0.25` sentence models | Minimum vector similarity; sentence-model threshold is not tuned. |
| `MEMORA_FACT_VECTORS` | unset or `1` | Rank facts by vector similarity in hybrid strategies when set to `1`. |
| `MEMORA_LLM_PROVIDER` | `openai`, `ollama`, `anthropic` | Defaults to `openai`; supports compatible services such as vLLM, LM Studio, and Groq. Ollama runs locally. |
| `MEMORA_LLM_MODEL` | Provider default | Model name |
| `MEMORA_LLM_BASE_URL` | Optional | Custom model endpoint |
| `MEMORA_LLM_API_KEY` | Optional | API key (`OPENAI_API_KEY` and `ANTHROPIC_API_KEY` are also read) |
| `MEMORA_LLM_TIMEOUT`, `MEMORA_LLM_MAX_RETRIES` | Configurable | Request timeout and retry count |
| `MEMORA_ALLOW_REMOTE` | unset or `1` | Must be `1` before sending memories to a non-local LLM. |
| `MEMORA_API_KEY` | Unset or secret | When set, API requests require an `X-API-Key` header. |

### Local LLM Setup

```bash
ollama pull llama3.2:3b
MEMORA_LLM_PROVIDER=ollama MEMORA_EXTRACTOR=llm memora ui
```

This uses Ollama locally, without an external API key. The example model is small; its extraction quality has not been measured.

## How It Works

Facts keep their start and end dates. When a current detail changes—such as moving from Jaipur to Udaipur—the previous value becomes history instead of being erased. Repeated details reinforce existing facts; corrections and retractions can also be recorded. `facts(as_of=...)` looks up what was true on a past date.

The default rule extractor works offline. Optional LLM extraction returns structured facts that are validated individually; invalid items do not discard valid ones. It supports assertions, retractions, and corrections, and falls back to rules when configured to do so. Extracted objects must appear in the original message.

The default hashing embedder is cheap and local, but it is not a semantic language model. Optional Sentence Transformers models provide vector embeddings. Vectors are cached in SQLite per item, model, and text; namespaces do not share them.

Consolidation merges duplicate facts and can compact old messages into monthly summaries. Summaries retain extracted facts and dates, but details the extractor missed may be lost. `delete_raw` removes the original messages after compaction.

## Benchmark Results

The benchmark uses synthetic conversations generated from 40 personas.

| Detail | Value |
|---|---:|
| Personas | 40 |
| Episodes | 12,000 |
| Questions | 403 |
| Token budget | 200 |

Full results and confidence intervals are available in [`docs/benchmark_report.md`](docs/benchmark_report.md).

### Retrieval Performance

| Strategy | Recall | Stale Exposure | Tokens |
|---|---:|---:|---:|
| Full context | 100% | 100% | 2552 |
| Recent window | 9% | 2% | 199 |
| BM25 | 36% | 48% | 51 |
| Facts | 63% | 25% | 8 |
| Hybrid | 69% | 59% | 64 |
| Hybrid Fresh | 69% | 41% | 63 |

### Key Findings

- Message search can return outdated details when an update uses different wording. Facts can help, but only when extraction catches the update.
- With perfect extraction, facts reached 95% recall and 0% stale failures. At 40% extraction recall, 26% of changed-fact questions received stale answers.
- In the 40% extraction scenario, hybrid improved recall over facts by 13 points (paired CI: [+9.6, +17.3]); `hybrid_fresh` reduced stale exposure by 18 points without changing recall (CI: [-28, -8]).
- `hybrid_fresh` used about 2.5% of the full-context tokens while reaching 69% recall.
- Whether facts reduce stale failures compared with BM25 remains uncertain (CI: [-29.5, 0.0]). The benchmark also cannot assess semantic vectors because it uses lexical hashing.

## Baseline vs. Improved Evaluation

`memora compare` runs both configurations on the same synthetic data and writes Markdown and JSON reports to `docs/comparison_report.*`. It measures retrieval, answer accuracy, stale answers, hallucinations, abstention, token use, and latency. It only calls an LLM when `--answer` is supplied.

```bash
memora compare --personas 40
memora compare --embedder st --fact-vectors --personas 40
MEMORA_LLM_PROVIDER=ollama memora compare --extractor llm --embedder st --fact-vectors --answer --personas 5
```

LLM extraction makes about 150 model calls per persona; start small when enabling it.

### Measured Baseline

Results from the baseline configuration (40 personas, 403 questions, 200-token budget):

| Strategy | Recall@1 | Recall@5 | MRR | Budget Recall | Stale Exposure |
|---|---:|---:|---:|---:|---:|
| BM25 | 29% | 35% | 0.36 | 36% | 48% |
| Vector (hashing) | 36% | 39% | 0.41 | 41% | 46% |
| Hybrid | 41% | 60% | 0.59 | 69% | 59% |
| Hybrid Fresh | 41% | 59% | 0.57 | 69% | 41% |

Rule extraction achieved 99% recall on supported patterns, 0% on the 30% of statements that were paraphrased, and 100% precision.

**Improved results have not been measured against live models.** The benchmark is synthetic and uses a small set of templates, so results may not predict performance on real conversations. Reports mark unevaluated configurations as “not run.”

## Security and Privacy

Memories are personal data. Each namespace is validated and isolated; only user messages create facts. Deleting a source message removes facts derived only from it, and the API supports full namespace deletion and export. Set `MEMORA_API_KEY` to require an API key.

Retrieved text is treated as data, not instructions, and is escaped before it is sent to an LLM. This reduces prompt-injection risk but cannot eliminate it. Sending memories to a non-local model requires `MEMORA_ALLOW_REMOTE=1`; credentials come from environment variables.

For production, use TLS and your own authentication, encrypt the database, and set a retention policy. `consolidate(delete_raw=True)` removes original messages after compaction.

## Limitations

- Live LLM extraction quality and fact-vector ranking have not been evaluated. The sentence-model similarity threshold is also untuned.
- Rule extraction supports fixed English patterns and can miss paraphrases or third-person updates for unknown people. The grounding check can reject equivalents such as “NYC” for “New York.”
- Corrections to multi-valued facts depend on the extractor emitting the right retraction. Unknown historical start dates and retroactive changes to start dates are not fully supported.
- The system has 12 predefined predicates. SQLite is single-process and intended for thousands, not millions, of episodes per user.
- Benchmark answer correctness uses string matching, not a judge model. Synthetic results may not reflect real conversations.
- Contradictory claims in one message and claims about other people's private data are not specially handled.

## Roadmap

1. Run the improved configuration with a real LLM extractor, embedding model, and answerer, then publish the measured results.
2. Tune `MEMORA_MIN_COSINE` for different embedding models using held-out data.
3. Evaluate the system on human-written long conversations instead of only synthetic personas.
4. Tune retrieval fusion weights on a held-out dataset.
5. Explore decay mechanisms for low-confidence facts that have not been reinforced.

## Project Structure

Core logic: `memory.py`, `store.py`, `schema.py`. Extraction and retrieval: `extract.py`, `retrieval.py`, `index.py`, `embed.py`. Answering and integrations: `answer.py`, `llm.py`, `api.py`, `ui.py`, `tools.py`, `agent.py`. Benchmarking: `bench_data.py`, `bench.py`, `report.py`, `evals.py`.

---
