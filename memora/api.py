"""FastAPI service + dashboard.

Environment:
  MEMORA_DB            SQLite path (default ./memora.db)
  MEMORA_API_KEY       if set, /v1 and /api/config require header X-API-Key
  MEMORA_EXTRACTOR     'rules' (default), 'llm' (LLM with rule fallback) or 'llm-only'.
                       A non-local LLM endpoint also needs MEMORA_ALLOW_REMOTE=1.
  MEMORA_LLM_*         provider, model, base URL, key: see memora.llm (MEMORA_LLM_PROVIDER=ollama is free and local)
"""
from __future__ import annotations

import os
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from .answer import Answerer, answerer_from_env
from .embed import embedder_from_env
from .extract import extractor_from_env
from .memory import Memora
from .retrieval import STRATEGIES



class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    role: str = "user"
    ts: float | None = None
    session: str | None = Field(default=None, max_length=64)


class BatchIn(BaseModel):
    messages: list[MessageIn] = Field(min_length=1, max_length=200)


class RecallIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    strategy: str = "hybrid_fresh"
    budget_tokens: int = Field(300, ge=10, le=20000)
    as_of: float | None = None
    k: int = Field(20, ge=1, le=100)


class AnswerIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    as_of: float | None = None
    today: float | None = None
    strategy: str = "hybrid_fresh"
    budget_tokens: int = Field(400, ge=10, le=20000)


class ConsolidateIn(BaseModel):
    older_than_days: float | None = Field(default=None, gt=0)
    delete_raw: bool = False


def memora_from_env() -> Memora:
    """The Memora instance the service and the Streamlit dashboard both use, configured from MEMORA_* variables."""
    return Memora(os.environ.get("MEMORA_DB", "memora.db"), extractor=extractor_from_env(), embedder=embedder_from_env(),
                  fact_vectors=os.environ.get("MEMORA_FACT_VECTORS") == "1")


def create_app(mem: Memora | None = None, answerer: Answerer | None = None) -> FastAPI:
    app = FastAPI(title="Memora", version="0.2.0")
    if mem is None:
        mem = memora_from_env()
    state: dict = {"answerer": answerer}

    def get_answerer() -> Answerer:
        if state["answerer"] is None:       # built lazily: the service starts (and recall works) without any LLM configured
            try:
                state["answerer"] = answerer_from_env(mem)
            except (RuntimeError, ValueError) as e:
                raise HTTPException(503, f"answering is unavailable: {e}")
        return state["answerer"]

    def auth(x_api_key: str | None = Header(default=None)):
        required = os.environ.get("MEMORA_API_KEY")
        if required and not (x_api_key and secrets.compare_digest(x_api_key, required)):
            raise HTTPException(401, "missing or invalid X-API-Key")

    def guard(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config", dependencies=[Depends(auth)])
    def config():
        return {"strategies": list(STRATEGIES), "extractor": mem.extractor.name, "embedder": mem.embedder_name,
                "fact_vectors": mem.fact_vectors, "min_cosine": mem.min_cosine,
                "llm_provider": os.environ.get("MEMORA_LLM_PROVIDER", "openai"), "llm_model": os.environ.get("MEMORA_LLM_MODEL", "")}

    @app.post("/v1/{ns}/messages", dependencies=[Depends(auth)])
    def add_message(ns: str, m: MessageIn):
        return guard(mem.add, ns, m.text, role=m.role, ts=m.ts, session=m.session)

    @app.post("/v1/{ns}/messages/batch", dependencies=[Depends(auth)])
    def add_batch(ns: str, b: BatchIn):
        return guard(mem.add_many, ns, [m.model_dump() for m in b.messages])

    @app.get("/v1/{ns}/facts", dependencies=[Depends(auth)])
    def facts(ns: str, as_of: float | None = None, history: bool = False, subject: str | None = None, predicate: str | None = None):
        return guard(mem.facts, ns, as_of=as_of, include_history=history, subject=subject, predicate=predicate)

    @app.get("/v1/{ns}/episodes", dependencies=[Depends(auth)])
    def episodes(ns: str, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
        return guard(mem.episodes, ns, limit=limit, offset=offset)

    @app.post("/v1/{ns}/recall", dependencies=[Depends(auth)])
    def recall(ns: str, r: RecallIn):
        res = guard(mem.recall, ns, r.query, r.strategy, r.budget_tokens, r.as_of, r.k)
        return {**res.model_dump(), "prompt": res.as_prompt()}

    @app.post("/v1/{ns}/answer", dependencies=[Depends(auth)])
    def answer(ns: str, a: AnswerIn):
        res = guard(get_answerer().answer, ns, a.question, as_of=a.as_of, today=a.today,
                    strategy=a.strategy, budget_tokens=a.budget_tokens)
        if res.status == "error":
            raise HTTPException(502, res.reason or "answer generation failed")
        return res

    @app.get("/v1/{ns}/graph", dependencies=[Depends(auth)])
    def graph(ns: str, as_of: float | None = None):
        return guard(mem.graph, ns, as_of)

    @app.post("/v1/{ns}/consolidate", dependencies=[Depends(auth)])
    def consolidate(ns: str, c: ConsolidateIn):
        return guard(mem.consolidate, ns, older_than_days=c.older_than_days, delete_raw=c.delete_raw)

    @app.delete("/v1/{ns}/facts/{fact_id}", dependencies=[Depends(auth)])
    def del_fact(ns: str, fact_id: int):
        if not guard(mem.forget_fact, ns, fact_id):
            raise HTTPException(404, "fact not found")
        return {"deleted": fact_id}

    @app.delete("/v1/{ns}/episodes/{episode_id}", dependencies=[Depends(auth)])
    def del_episode(ns: str, episode_id: int):
        r = guard(mem.forget_episode, ns, episode_id)
        if not r["episode"]:
            raise HTTPException(404, "episode not found")
        return r

    @app.delete("/v1/{ns}", dependencies=[Depends(auth)])
    def del_ns(ns: str):
        return guard(mem.forget_namespace, ns)

    @app.get("/v1/{ns}/export", dependencies=[Depends(auth)])
    def export(ns: str):
        return guard(mem.export, ns)

    return app


def __getattr__(name):  # `uvicorn memora.api:app` builds the default app lazily
    if name == "app":
        return create_app()
    raise AttributeError(name)
