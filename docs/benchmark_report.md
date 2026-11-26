# Memora benchmark report

> **Read this first.** All conversations are *synthetic*, written by a generator that also defines the ground truth. Facts are extracted by a rule-based extractor, and the "dense" retriever is a lexical hashing embedder, not a semantic model. Metrics are retrieval-level (is the right information in the context?), with no LLM answering the questions. Token counts are estimates (~1.3 per word). Latency is measured on this machine's CPU with in-memory SQLite. These results test the *memory design*; they do not predict how it behaves with real users, a real embedder or an LLM extractor.

## 1. Hypotheses (written before the runs)
- **H1**: episode-only retrieval (recent / bm25 / vector) fails on facts that changed, and fact-based retrieval with temporal updates reduces those failures.
- **H2**: fact-based retrieval is only as good as extraction. When updates are phrased in ways the extractor misses, the store goes stale, so a hybrid that also searches raw episodes should be more robust.
- **H3**: dropping episodes that only support outdated facts (`hybrid_fresh`) lowers stale exposure compared with `hybrid`, without lowering recall.
- **H4**: fact-based and hybrid retrieval reach useful recall at a small fraction of the tokens of full-context retrieval.

## 2. Dataset and methodology
40 synthetic personas, 12000 episodes (user and assistant turns), 403 questions, seed 0. Each persona has facts that change (moves, job changes, a sibling's city), stable facts, and ~290 distractor turns, some of which mention cities and companies without stating a fact. 30% of statements are paraphrased so the rules cannot parse them; 25% of lives_in/works_at questions avoid the analyzer's keywords. Question categories: `current_changed` (value changed, ask the current one), `current_stable`, `historical` (ask as of a past date), `multihop` ("which city does my sister live in?"), and `unanswerable` (nothing was ever stated).

Metrics: **recall** (all gold strings present in the context), **precision** (share of retrieved items containing a gold string; only when something was retrieved), **stale failure** (context has an outdated value and not the current one), **stale exposure** (context has an outdated value at all). Intervals are 95% bootstrap CIs over questions.

## 3. Baselines
`full` (entire conversation: recall upper bound, token worst case), `recent` (sliding window: the common default), `bm25`.

## 4. Setup
Token budget 200 for every strategy except `full`. Equal-weight reciprocal-rank fusion; no weights were tuned. Hybrid strategies skip episodes already cited by a selected fact.

## 5. Results

### Main comparison

| Strategy | Recall | Precision | Stale failure | Stale exposure | Abstains (no items) | Tokens | Recall per 100 tokens | Latency ms |
|---|---|---|---|---|---|---|---|---|
| full | 100% [100%, 100%] | 1% [1%, 1%] | 0% [0%, 0%] | 100% [100%, 100%] | 0% [0%, 0%] | 2552 | 0.04 | 3.09 |
| recent | 9% [6%, 12%] | 0% [0%, 1%] | 0% [0%, 0%] | 2% [0%, 5%] | 0% [0%, 0%] | 199 | 0.05 | 3.20 |
| bm25 | 36% [31%, 41%] | 30% [25%, 36%] | 39% [26%, 52%] | 48% [34%, 59%] | 31% [27%, 36%] | 51 | 0.71 | 0.13 |
| vector | 41% [35%, 46%] | 33% [28%, 39%] | 38% [25%, 49%] | 46% [33%, 57%] | 24% [20%, 29%] | 57 | 0.71 | 0.31 |
| facts | 63% [58%, 68%] | 88% [84%, 92%] | 25% [15%, 36%] | 25% [15%, 36%] | 28% [23%, 33%] | 8 | 8.31 | 0.19 |
| hybrid | 69% [64%, 74%] | 48% [44%, 53%] | 34% [23%, 48%] | 59% [46%, 70%] | 10% [7%, 13%] | 64 | 1.08 | 0.76 |
| hybrid_fresh | 69% [64%, 74%] | 48% [44%, 53%] | 34% [23%, 48%] | 41% [30%, 54%] | 10% [7%, 13%] | 63 | 1.09 | 0.87 |

Stale metrics are computed over questions whose answer changed (current-mode only). A low stale-failure rate means little if recall is also low (see `recent`); read the two together.

### Recall by question category

| Strategy | current_changed | current_stable | historical | multihop |
|---|---|---|---|---|
| full | 100% [100%, 100%] | 100% [100%, 100%] | 100% [100%, 100%] | 100% [100%, 100%] |
| recent | 14% [5%, 23%] | 2% [1%, 4%] | 44% [30%, 60%] | 0% [0%, 0%] |
| bm25 | 19% [7%, 30%] | 37% [30%, 44%] | 28% [14%, 42%] | 60% [45%, 75%] |
| vector | 19% [7%, 30%] | 45% [38%, 52%] | 28% [14%, 42%] | 57% [42%, 72%] |
| facts | 51% [37%, 67%] | 64% [57%, 71%] | 65% [51%, 79%] | 68% [52%, 82%] |
| hybrid | 49% [35%, 63%] | 72% [65%, 78%] | 65% [51%, 79%] | 80% [68%, 92%] |
| hybrid_fresh | 49% [35%, 63%] | 72% [65%, 78%] | 65% [51%, 79%] | 80% [68%, 92%] |

### Unanswerable questions (nothing was ever stated)

| Strategy | Tokens spent | Returned nothing |
|---|---|---|
| full | 2712 | 0% |
| recent | 199 | 0% |
| bm25 | 1 | 90% |
| vector | 4 | 72% |
| facts | 2 | 82% |
| hybrid | 5 | 55% |
| hybrid_fresh | 5 | 57% |

### Recall vs token budget

| Budget | recent | bm25 | facts | hybrid_fresh |
|---|---|---|---|---|
| 50 | 2% | 35% | 63% | 62% |
| 100 | 3% | 36% | 63% | 63% |
| 200 | 9% | 36% | 63% | 69% |
| 400 | 18% | 36% | 63% | 69% |
| 800 | 32% | 36% | 63% | 69% |

### Effect of paraphrased statements (extraction failure)

Recall by strategy, plus the stale-failure rate of `facts` (an update the extractor missed leaves the old value in the store).

| Paraphrase rate | Extraction recall | bm25 | facts | hybrid | hybrid_fresh | facts stale failure |
|---|---|---|---|---|---|---|
| 0% | 100% | 51% [45%, 56%] | 95% [92%, 97%] | 94% [92%, 97%] | 93% [90%, 96%] | 0% [0%, 0%] |
| 30% | 69% | 36% [31%, 41%] | 63% [58%, 68%] | 69% [64%, 74%] | 69% [64%, 74%] | 25% [15%, 36%] |
| 60% | 40% | 23% [19%, 28%] | 32% [27%, 37%] | 45% [40%, 51%] | 45% [40%, 51%] | 26% [16%, 38%] |

### Extraction quality (rule extractor, main run)

- Recall on statements written in supported phrasing: 99% (n = 300)
- Recall on paraphrased statements: 0% (n = 126)
- Precision of stored facts: 100% (296 facts)
- Pattern-statement recall can fall below 100% through error propagation: a third-person update ("Ivy just moved to Austin") is only extracted when Ivy is already a known entity.

### Consolidation: compacting messages older than 60 days

Raw episodes deleted: 7122; episodes remaining (incl. summaries): 4982 of 12000. `hybrid_fresh` after compaction: recall 65% [60%, 70%] (before: 69% [64%, 74%]), tokens 58 (before: 63).

### Paired comparisons (same questions; mean difference, 95% CI)

| A - B | Recall | Stale failure | Stale exposure |
|---|---|---|---|
| facts - bm25 | 0.269 [0.217, 0.325] | -0.148 [-0.295, 0.000] | -0.230 [-0.393, -0.066] |
| hybrid - bm25 | 0.328 [0.276, 0.381] | -0.049 [-0.180, 0.082] | 0.115 [0.049, 0.197] |
| hybrid_fresh - hybrid | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.180 [-0.279, -0.082] |
| hybrid_fresh - recent | 0.598 [0.536, 0.659] | 0.344 [0.230, 0.475] | 0.393 [0.262, 0.525] |

### Observed (computed from the numbers above)

- **H1** (facts reduce stale failures vs bm25): paired difference -0.148 [-0.295, 0.000] (negative = facts better): borderline (paired CI touches 0 on the favourable side). Facts recall 63% [58%, 68%] vs bm25 36% [31%, 41%]; paired recall difference 0.269 [0.217, 0.325].
  - Caution: `hybrid` raises stale *exposure* relative to bm25 (paired difference 0.115 [0.049, 0.197]), because it retrieves more episodes, including outdated ones, next to the correct fact.
- **H2** (hybrid more robust than facts when extraction fails): hybrid minus facts recall is -0.003 [-0.009, 0.000] at 0% paraphrase and 0.133 [0.096, 0.173] at 60%: supported (paired CI excludes 0) at 60%. Facts stale failure rises from 0% [0%, 0%] to 26% [16%, 38%] as extraction recall falls from 100% to 40%.
- **H3** (fresh filter): stale exposure change -0.180 [-0.279, -0.082], recall change 0.000 [0.000, 0.000]. Exposure fell (CI excludes 0); recall did not change.
- **H4** (token efficiency): `full` uses 2552 tokens per question; `facts` 8 and `hybrid_fresh` 63 (2.5% of full) at recall 63% [58%, 68%] / 69% [64%, 74%] vs 100% [100%, 100%] for `full`.

## 6. Limitations
- Synthetic data with templated language: extraction recall on real conversation will be much lower for rules and different for an LLM extractor.
- The 'dense' retriever is lexical hashing. Conclusions about dense vs sparse retrieval need a real embedding model.
- Retrieval-level metrics: a context containing the answer does not guarantee an LLM answers correctly, especially with conflicting memories.
- Substring matching of gold strings can over-credit a context that mentions a value in an unrelated sentence; precision partly reflects this.
- 403 questions; categories are smaller, so their intervals are wide.
- The paraphrase and keyword-avoidance rates were chosen by the author, not measured from real users.

## 7. Future improvements
- Evaluate with an LLM extractor and a real embedding model, and report extraction cost.
- Add an LLM reader and score end-to-end answer accuracy, including how models handle conflicting memories.
- Replace synthetic conversations with human-written or public long-conversation memory benchmarks.
- Tune fusion weights on a held-out split instead of using equal weights.
