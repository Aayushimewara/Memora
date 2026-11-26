"""memora serve | bench | demo | recall"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .bench_data import DAY, T0


def cmd_bench(a):
    from .bench import run_benchmark
    from .report import render

    res = run_benchmark(n_personas=a.personas, seed=a.seed, budget=a.budget)
    md = render(res)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    slim = {k: v for k, v in res.items() if k != "rows"}
    slim["compaction"] = {k: v for k, v in res["compaction"].items() if k != "rows"}
    out.with_suffix(".json").write_text(json.dumps(slim, indent=1, default=str), encoding="utf-8")
    print(md)
    print(f"\nwritten to {out} (raw summary: {out.with_suffix('.json')}) in {res['runtime_s']:.0f}s")


DEMO = [(0, "Hi! My name is Aayushi."), (1, "I live in Jaipur."), (4, "Can you recommend a podcast?"), (10, "My sister Diya lives in Mumbai."),
        (20, "I just moved to Udaipur and love it."), (25, "I work at Infosys."), (40, "Diya just moved to Pune."),
        (60, "I have a dog named Biscuit."), (70, "I no longer work at Infosys."), (80, "I started a new job at TCS.")]
DEMO_QUESTIONS = [("Where do I live now?", None), ("Where did I live in January?", T0 + 5 * DAY),
                  ("Which city does my sister live in?", None), ("Where do I work?", None)]


def cmd_demo(a):
    from .memory import Memora

    mem = Memora()
    for d, text in DEMO:
        r = mem.add("demo", text, ts=T0 + d * DAY)
        for c in r.changes:
            if c.fact:
                print(f"day {d:>3}  {text!r:48} -> {c.action}: {c.fact.subject} {c.fact.predicate} {c.fact.object}")
    print()
    for q, asof in DEMO_QUESTIONS:
        print(f"Q: {q}")
        for s in ("bm25", "hybrid_fresh"):
            r = mem.recall("demo", q, s, 200, asof)
            print(f"  {s:13} ({r.tokens:>3} tokens): " + " | ".join(i.text for i in r.items[:3]))
        print()


def cmd_recall(a):
    from .memory import Memora

    mem = Memora(a.db)
    r = mem.recall(a.ns, a.query, a.strategy, a.budget)
    print(r.as_prompt())


def cmd_serve(a):
    import uvicorn

    uvicorn.run("memora.api:create_app", host=a.host, port=a.port, factory=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="memora", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run the retrieval benchmark and write a report")
    b.add_argument("--personas", type=int, default=40); b.add_argument("--seed", type=int, default=0)
    b.add_argument("--budget", type=int, default=200); b.add_argument("--out", default="docs/benchmark_report.md")
    b.set_defaults(fn=cmd_bench)
    d = sub.add_parser("demo", help="scripted offline demonstration"); d.set_defaults(fn=cmd_demo)
    r = sub.add_parser("recall", help="query a memory database")
    r.add_argument("ns"); r.add_argument("query"); r.add_argument("--db", default=os.environ.get("MEMORA_DB", "memora.db"))
    r.add_argument("--strategy", default="hybrid_fresh"); r.add_argument("--budget", type=int, default=300)
    r.set_defaults(fn=cmd_recall)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except ValueError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
