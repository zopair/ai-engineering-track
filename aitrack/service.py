"""Step 2 - the FastAPI service: RAG, agent and guardrail endpoints.

Run it:
    uvicorn aitrack.service:app --reload
    open http://127.0.0.1:8000/docs

Endpoints
    GET  /health              status, backend mode, index size
    GET  /agent/tools         the tool contracts the agent can call
    POST /retrieve            retrieval only, for inspecting ranking
    POST /rag                 retrieve + generate + guardrails, with citations
    POST /agent               the tool-calling loop, with its signed trace
    POST /guardrails/check    run the input or output guard on a string

Design choices worth naming:
  * Nothing is downloaded and no key is read at import time. The default backend
    is the deterministic offline answerer.
  * The app is built by `create_app()`, so tests inject their own corpus,
    retriever and LLM instead of patching module globals.
  * A blocked question returns 200 with `blocked: true` and the rule names. A
    caller that wants a hard failure can check the flag; a caller that wants to
    log the reason gets it either way.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent, RulePlanner
from .agent_tools import build_default_registry
from .guardrails import Guardrails
from .llm import ExtractiveLLM, LLMClient, get_llm
from .rag import RAGPipeline
from .retrieval import load_corpus, build_index, default_corpus_dir


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=4, ge=1, le=10)


class AgentQuery(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    max_steps: int = Field(default=5, ge=1, le=10)


class GuardQuery(BaseModel):
    text: str = Field(min_length=0, max_length=20000)
    direction: str = Field(default="input", pattern="^(input|output)$")


def create_app(
    corpus_dir: str | Path | None = None,
    retriever: str = "bm25",
    llm: LLMClient | None = None,
    k: int = 4,
) -> FastAPI:
    chunks = load_corpus(corpus_dir or default_corpus_dir())
    index = build_index(retriever, chunks)
    backend = llm or get_llm()
    guardrails = Guardrails()
    pipeline = RAGPipeline(index, backend, guardrails, k=k)
    agent = Agent(build_default_registry(corpus_dir), RulePlanner(), backend, guardrails)

    app = FastAPI(
        title="AI Engineering Track",
        version=__version__,
        description="Offline RAG, a tool-calling agent with signed receipts, and guardrails. No API key, no model download.",
    )
    app.state.pipeline = pipeline
    app.state.agent = agent
    app.state.index = index

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "retriever": getattr(index, "name", "unknown"),
            "chunks": len(index),
            "llm": backend.name,
            "llm_mode": backend.mode,
        }

    @app.get("/agent/tools")
    def tools() -> dict:
        return {"tools": agent.registry.contracts()}

    @app.post("/retrieve")
    def retrieve(body: Query) -> dict:
        hits = index.search(body.query, k=body.k)
        return {
            "query": body.query,
            "hits": [
                {"doc_id": h.doc_id, "chunk": h.index, "title": h.title, "score": h.score,
                 "text": h.text[:400]}
                for h in hits
            ],
        }

    @app.post("/rag")
    def rag(body: Query) -> dict:
        result = pipeline.answer(body.query)
        return result.as_dict()

    @app.post("/agent")
    def run_agent(body: AgentQuery) -> dict:
        agent.max_steps = body.max_steps
        run = agent.run(body.question)
        return run.as_dict()

    @app.post("/guardrails/check")
    def guard(body: GuardQuery) -> dict:
        verdict = guardrails.check_input(body.text) if body.direction == "input" else guardrails.check_output(body.text)
        return {
            "direction": body.direction,
            "allowed": verdict.allowed,
            "reasons": list(verdict.reasons),
            "rules": list(verdict.rules),
            "redactions": list(verdict.redactions),
            "sanitized": verdict.sanitized,
        }

    return app


app = create_app()
