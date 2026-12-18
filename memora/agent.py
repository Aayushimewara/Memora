"""A minimal memory-backed chat loop: recall -> prompt -> model -> store."""
from __future__ import annotations

import os
from typing import Callable

from .memory import Memora

SYSTEM = ("You are a helpful assistant with long-term memory of the user. Use the memory context when relevant. "
          "If memories conflict, prefer the one with the later date. If you do not know, say so.")


def echo_llm(prompt: str) -> str:
    """Offline stand-in model for demos and tests: shows what the model would have been given."""
    start = prompt.find("<memory_context>")
    end = prompt.find("</memory_context>")
    ctx = prompt[start:end].split("\n")[2:] if start != -1 else []
    return "(demo model) Memories I would use: " + (" ".join(l.strip("- ") for l in ctx) or "none")


def http_llm(prompt: str) -> str:
    import httpx

    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "")
    r = httpx.post(f"{base}/chat/completions", timeout=60, headers={"Authorization": f"Bearer {key}"} if key else {},
                   json={"model": os.environ.get("MEMORA_LLM_MODEL", "gpt-4o-mini"), "temperature": 0.2,
                         "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


class MemoryAgent:
    def __init__(self, mem: Memora, ns: str, llm: Callable[[str], str] = echo_llm, strategy: str = "hybrid_fresh",
                 budget_tokens: int = 300, answerer=None):
        """With an ``answerer`` (memora.answer.Answerer) the reply is a grounded, cited answer that abstains when memory
        has nothing; without one the original single-prompt loop is used (unchanged)."""
        self.mem, self.ns, self.llm, self.strategy, self.budget, self.answerer = mem, ns, llm, strategy, budget_tokens, answerer

    def chat(self, text: str, ts: float | None = None) -> dict:
        if self.answerer is not None:   # answer BEFORE storing, so the question cannot be retrieved as a memory of itself
            a = self.answerer.answer(self.ns, text, today=ts)
            added = self.mem.add(self.ns, text, role="user", ts=ts)
            reply = a.answer or {"abstained": "I don't have that in my memory.", "error": "I couldn't look that up right now."}[a.status]
            self.mem.add(self.ns, reply, role="assistant", ts=ts)
            return {"reply": reply, "memories_used": [i.text for i in a.sources], "memory_tokens": a.memory_tokens,
                    "changes": [(c.action, c.fact.predicate, c.fact.object) for c in added.changes if c.fact], "status": a.status}
        recalled = self.mem.recall(self.ns, text, self.strategy, self.budget)  # before storing, so the turn doesn't retrieve itself
        added = self.mem.add(self.ns, text, role="user", ts=ts)
        prompt = f"{SYSTEM}\n\n{recalled.as_prompt()}\n\nUser: {text}\nAssistant:"
        reply = self.llm(prompt)
        self.mem.add(self.ns, reply, role="assistant", ts=ts)
        return {"reply": reply, "memories_used": [i.text for i in recalled.items], "memory_tokens": recalled.tokens,
                "changes": [(c.action, c.fact.predicate, c.fact.object) for c in added.changes if c.fact]}
