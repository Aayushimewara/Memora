"""Markdown report in the 7-part experiment format. Verdict lines are computed from the data."""
from __future__ import annotations

from .bench import ANSWERABLE
from .retrieval import STRATEGIES


def ci(t, pct=True, d=2):
    if t is None or t[0] is None:
        return "n/a"
    f = (lambda v: f"{v * 100:.0f}%") if pct else (lambda v: f"{v:.{d}f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def sep(a, b, lower_is_better=False):
    """Compare two CIs: 'a better', 'a worse' or 'not resolved' (intervals overlap)."""
    if a[0] is None or b[0] is None:
        return "not computable"
    if a[1] > b[2]:
        return "a worse" if lower_is_better else "a better"
    if a[2] < b[1]:
        return "a better" if lower_is_better else "a worse"
    return "not resolved"


def paired_verdict(t, lower_is_better=True, eps=5e-4):
    """Verdict from a paired-difference CI (A - B). Strict: the CI must exclude zero to count."""
    if t is None or t[0] is None:
        return "not computable"
    lo, hi = t[1], t[2]
    better = hi < -eps if lower_is_better else lo > eps
    worse = lo > eps if lower_is_better else hi < -eps
    touching = (abs(hi) <= eps and lo < -eps) if lower_is_better else (abs(lo) <= eps and hi > eps)
    if better:
        return "supported (paired CI excludes 0)"
    if worse:
        return "contradicted (paired CI excludes 0)"
    if touching:
        return "borderline (paired CI touches 0 on the favourable side)"
    return "not resolved (paired CI includes 0)"


def render(r: dict) -> str:
    c, S, ex = r["config"], r["summary"], r["extraction"]
    out = ["# Memora benchmark report", "",
           "> **Read this first.** All conversations are *synthetic*, written by a generator that also defines the ground truth. "
           "Facts are extracted by a rule-based extractor, and the \"dense\" retriever is a lexical hashing embedder, not a semantic model. "
           "Metrics are retrieval-level (is the right information in the context?), with no LLM answering the questions. "
           "Token counts are estimates (~1.3 per word). Latency is measured on this machine's CPU with in-memory SQLite. "
           "These results test the *memory design*; they do not predict how it behaves with real users, a real embedder or an LLM extractor.", "",
           "## 1. Hypotheses (written before the runs)",
           "- **H1**: episode-only retrieval (recent / bm25 / vector) fails on facts that changed, and fact-based retrieval with temporal updates reduces those failures.",
           "- **H2**: fact-based retrieval is only as good as extraction. When updates are phrased in ways the extractor misses, the store goes stale, so a hybrid that also searches raw episodes should be more robust.",
           "- **H3**: dropping episodes that only support outdated facts (`hybrid_fresh`) lowers stale exposure compared with `hybrid`, without lowering recall.",
           "- **H4**: fact-based and hybrid retrieval reach useful recall at a small fraction of the tokens of full-context retrieval.", "",
           "## 2. Dataset and methodology",
           f"{c['n_personas']} synthetic personas, {c['n_episodes']} episodes (user and assistant turns), {c['n_questions']} questions, seed {c['seed']}. "
           "Each persona has facts that change (moves, job changes, a sibling's city), stable facts, and ~290 distractor turns, some of which mention "
           "cities and companies without stating a fact. "
           f"{int(c['paraphrase_rate'] * 100)}% of statements are paraphrased so the rules cannot parse them; 25% of lives_in/works_at questions avoid the analyzer's keywords. "
           "Question categories: `current_changed` (value changed, ask the current one), `current_stable`, `historical` (ask as of a past date), "
           "`multihop` (\"which city does my sister live in?\"), and `unanswerable` (nothing was ever stated).", "",
           "Metrics: **recall** (all gold strings present in the context), **precision** (share of retrieved items containing a gold string; only when something was retrieved), "
           "**stale failure** (context has an outdated value and not the current one), **stale exposure** (context has an outdated value at all). "
           "Intervals are 95% bootstrap CIs over questions.", "",
           "## 3. Baselines",
           "`full` (entire conversation: recall upper bound, token worst case), `recent` (sliding window: the common default), `bm25`.", "",
           f"## 4. Setup\nToken budget {c['budget_tokens']} for every strategy except `full`. Equal-weight reciprocal-rank fusion; no weights were tuned. "
           "Hybrid strategies skip episodes already cited by a selected fact.", "",
           "## 5. Results", "", "### Main comparison", "",
           "| Strategy | Recall | Precision | Stale failure | Stale exposure | Abstains (no items) | Tokens | Recall per 100 tokens | Latency ms |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in STRATEGIES:
        x = S[s]
        out.append(f"| {s} | {ci(x['recall'])} | {ci(x['precision'])} | {ci(x['stale_failure'])} | {ci(x['stale_exposure'])} | "
                   f"{ci(x['empty_rate'])} | {x['tokens']:.0f} | {x['recall_per_100_tokens']:.2f} | {x['latency_ms']:.2f} |")
    out += ["", "Stale metrics are computed over questions whose answer changed (current-mode only). A low stale-failure rate means little if recall is also low (see `recent`); read the two together.", "", "### Recall by question category", "",
            "| Strategy | " + " | ".join(ANSWERABLE) + " |", "|---|" + "---|" * len(ANSWERABLE)]
    for s in STRATEGIES:
        out.append(f"| {s} | " + " | ".join(ci(S[s]["by_category"][k]) for k in ANSWERABLE) + " |")
    out += ["", "### Unanswerable questions (nothing was ever stated)", "", "| Strategy | Tokens spent | Returned nothing |", "|---|---|---|"]
    for s in STRATEGIES:
        out.append(f"| {s} | {S[s]['unanswerable_tokens']:.0f} | {S[s]['unanswerable_abstain'] * 100:.0f}% |")
    out += ["", "### Recall vs token budget", "", "| Budget | " + " | ".join(next(iter(r["budget_sweep"].values()))) + " |",
            "|---|" + "---|" * len(next(iter(r["budget_sweep"].values())))]
    for b, row in r["budget_sweep"].items():
        out.append(f"| {b} | " + " | ".join(f"{v * 100:.0f}%" for v in row.values()) + " |")
    out += ["", "### Effect of paraphrased statements (extraction failure)", "",
            "Recall by strategy, plus the stale-failure rate of `facts` (an update the extractor missed leaves the old value in the store).", "",
            "| Paraphrase rate | Extraction recall | bm25 | facts | hybrid | hybrid_fresh | facts stale failure |", "|---|---|---|---|---|---|---|"]
    for pr, row in r["paraphrase_sweep"].items():
        out.append(f"| {float(pr):.0%} | {row['extraction_recall'] * 100:.0f}% | " + " | ".join(ci(row["recall"][s]) for s in ("bm25", "facts", "hybrid", "hybrid_fresh")) + f" | {ci(row['stale_failure']['facts'])} |")
    out += ["", "### Extraction quality (rule extractor, main run)", "",
            f"- Recall on statements written in supported phrasing: {ci((ex['recall_pattern_statements'],) * 3).split(' ')[0]} (n = {ex['n_pattern']})",
            f"- Recall on paraphrased statements: {ci((ex['recall_paraphrased_statements'],) * 3).split(' ')[0]} (n = {ex['n_paraphrased']})",
            f"- Precision of stored facts: {ex['precision'] * 100:.0f}% ({ex['facts_total']} facts)",
            "- Pattern-statement recall can fall below 100% through error propagation: a third-person update (\"Ivy just moved to Austin\") is only extracted when Ivy is already a known entity.", "",
            f"### Consolidation: compacting messages older than {r['compaction']['days']} days", "",
            f"Raw episodes deleted: {r['compaction']['deleted_episodes']}; episodes remaining (incl. summaries): {r['compaction']['episodes_after']} "
            f"of {c['n_episodes']}. `hybrid_fresh` after compaction: recall {ci(r['compaction']['summary']['recall'])} "
            f"(before: {ci(S['hybrid_fresh']['recall'])}), tokens {r['compaction']['summary']['tokens']:.0f} (before: {S['hybrid_fresh']['tokens']:.0f}).", "",
            "### Paired comparisons (same questions; mean difference, 95% CI)", "",
            "| A - B | Recall | Stale failure | Stale exposure |", "|---|---|---|---|"]
    for k, v in r["paired"].items():
        out.append(f"| {k} | " + " | ".join(ci(v[m], d=3, pct=False) for m in ("recall", "stale_failure", "stale_exposure")) + " |")
    # computed verdicts
    h = lambda s, k: S[s][k]
    out += ["", "### Observed (computed from the numbers above)", ""]
    pf = r["paired"]["facts - bm25"]
    out.append(f"- **H1** (facts reduce stale failures vs bm25): paired difference {ci(pf['stale_failure'], pct=False, d=3)} (negative = facts better): "
               f"{paired_verdict(pf['stale_failure'])}. Facts recall {ci(h('facts', 'recall'))} vs bm25 {ci(h('bm25', 'recall'))}; "
               f"paired recall difference {ci(pf['recall'], pct=False, d=3)}.")
    ph = r["paired"]["hybrid - bm25"]
    out.append(f"  - Caution: `hybrid` raises stale *exposure* relative to bm25 (paired difference {ci(ph['stale_exposure'], pct=False, d=3)}), "
               "because it retrieves more episodes, including outdated ones, next to the correct fact.")
    sw = r["paraphrase_sweep"]
    lo, hi = min(sw, key=float), max(sw, key=float)
    out.append(f"- **H2** (hybrid more robust than facts when extraction fails): hybrid minus facts recall is {ci(sw[lo]['hybrid_minus_facts_recall'], pct=False, d=3)} at {float(lo):.0%} paraphrase "
               f"and {ci(sw[hi]['hybrid_minus_facts_recall'], pct=False, d=3)} at {float(hi):.0%}: "
               f"{paired_verdict(sw[hi]['hybrid_minus_facts_recall'], lower_is_better=False)} at {float(hi):.0%}. "
               f"Facts stale failure rises from {ci(sw[lo]['stale_failure']['facts'])} to {ci(sw[hi]['stale_failure']['facts'])} as extraction recall falls "
               f"from {sw[lo]['extraction_recall'] * 100:.0f}% to {sw[hi]['extraction_recall'] * 100:.0f}%.")
    p = r["paired"]["hybrid_fresh - hybrid"]
    ex_ci, rc_ci = p["stale_exposure"], p["recall"]
    out.append(f"- **H3** (fresh filter): stale exposure change {ci(ex_ci, pct=False, d=3)}, recall change {ci(rc_ci, pct=False, d=3)}. "
               f"{'Exposure fell (CI excludes 0)' if ex_ci[2] is not None and ex_ci[2] < 0 else 'Exposure change not resolved'}; "
               f"{'recall did not change' if rc_ci[1] is not None and rc_ci[1] <= 0 <= rc_ci[2] else 'recall changed'}.")
    full_t = S["full"]["tokens"]
    out.append(f"- **H4** (token efficiency): `full` uses {full_t:.0f} tokens per question; `facts` {S['facts']['tokens']:.0f} and `hybrid_fresh` {S['hybrid_fresh']['tokens']:.0f} "
               f"({S['hybrid_fresh']['tokens'] / full_t * 100:.1f}% of full) at recall {ci(S['facts']['recall'])} / {ci(S['hybrid_fresh']['recall'])} vs {ci(S['full']['recall'])} for `full`.")
    out += ["", "## 6. Limitations",
            "- Synthetic data with templated language: extraction recall on real conversation will be much lower for rules and different for an LLM extractor.",
            "- The 'dense' retriever is lexical hashing. Conclusions about dense vs sparse retrieval need a real embedding model.",
            "- Retrieval-level metrics: a context containing the answer does not guarantee an LLM answers correctly, especially with conflicting memories.",
            "- Substring matching of gold strings can over-credit a context that mentions a value in an unrelated sentence; precision partly reflects this.",
            f"- {c['n_questions']} questions; categories are smaller, so their intervals are wide.",
            "- The paraphrase and keyword-avoidance rates were chosen by the author, not measured from real users.", "",
            "## 7. Future improvements",
            "- Evaluate with an LLM extractor and a real embedding model, and report extraction cost.",
            "- Add an LLM reader and score end-to-end answer accuracy, including how models handle conflicting memories.",
            "- Replace synthetic conversations with human-written or public long-conversation memory benchmarks.",
            "- Tune fusion weights on a held-out split instead of using equal weights.", ""]
    return "\n".join(out)
