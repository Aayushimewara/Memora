# Memora: baseline vs improved (synthetic benchmark)

> **Read this first.** Every number below comes from a *synthetic* benchmark: conversations generated from a small set of templates and paraphrases, 30% of fact statements paraphrased. It measures whether each component behaves as designed on this data. It does **not** measure real-world accuracy, and an LLM extractor or sentence-embedding model may score differently on real conversations. Intervals are 95% bootstrap CIs over questions; with few personas they are wide.

Dataset: 40 personas, seed 0, 403 questions, 6000 user messages, context budget 200 tokens. Environment: python 3.12.3, platform Linux-6.18.44-fc-v1478-x86_64-with-glibc2.39, numpy 2.5.4.

## Configurations

| name | extractor | embedder | fact vectors | min cosine | build time |
|---|---|---|---|---|---|
| baseline | rules-v1 | hashing-lexical | False | 0.12 | 0.4s |

## Fact extraction (against planted facts)

| config | recall (all) | recall: pattern statements | recall: paraphrased | precision | facts stored |
|---|---|---|---|---|---|
| baseline | 69% | 99% | 0% | 100% | 296 |

Paraphrased statements are 126 of 426 fact statements.

## Retrieval (answerable questions)

Recall@K: all evidence messages are represented in the top K items. MRR: reciprocal rank of the first evidence item. Budget recall: all gold strings inside the token budget. Stale exposure: an outdated value appears in the context.

| config | strategy | Recall@1 | Recall@5 | MRR | budget recall | stale exposure | tokens | ms |
|---|---|---|---|---|---|---|---|---|
| baseline | bm25 | 29% [24%, 34%] | 35% [30%, 41%] | 0.36 [0.31, 0.41] | 36% [31%, 41%] | 48% [34%, 59%] | 51 | 0.2 |
| baseline | vector | 36% [31%, 41%] | 39% [33%, 44%] | 0.41 [0.36, 0.47] | 41% [35%, 46%] | 46% [33%, 57%] | 57 | 0.3 |
| baseline | hybrid | 41% [36%, 47%] | 60% [54%, 65%] | 0.59 [0.54, 0.64] | 69% [64%, 74%] | 59% [46%, 70%] | 64 | 0.6 |
| baseline | hybrid_fresh | 41% [36%, 47%] | 59% [54%, 65%] | 0.57 [0.52, 0.61] | 69% [64%, 74%] | 41% [30%, 54%] | 63 | 0.8 |

## End-to-end answers

_Not run._ Pass `--answer` with an LLM configured (e.g. `MEMORA_LLM_PROVIDER=ollama`) to measure answer accuracy, abstention, hallucination, token use and latency.

## Reading these results

- A difference counts only if the intervals clearly separate; overlapping intervals mean *not resolved*, not *equal*.
- Small local LLMs can be slow and inconsistent; re-run with a larger persona count and a fixed model before drawing conclusions.
- Stale exposure and hallucination are *safety* metrics: lower is better. All others: higher is better.
