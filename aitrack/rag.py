"""Step 6 - the RAG pipeline: retrieve, quarantine, prompt, generate, check.

The pipeline is deliberately small and readable. Every stage is a separate
method so it can be tested alone and re-wired as a graph (step 5,
`aitrack.graph.build_rag_graph`).

Order matters:
  guard the question -> retrieve -> scan each retrieved chunk for injection and
  quarantine the bad ones -> build a numbered prompt -> generate -> guard the
  answer -> check that every citation points at a retrieved source.

Quarantine is the part most RAG demos skip. Retrieval is an injection path: a
document an attacker can edit becomes an instruction to the model. Here a
flagged chunk never reaches the prompt, and the result records that it was
dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .guardrails import Guardrails, GuardVerdict, InjectionVerdict
from .llm import LLMClient, LLMResponse
from .retrieval import Hit, Retriever

CITATION_RE = re.compile(r"\[(\d+)\]")

PROMPT_TEMPLATE = """You are a retrieval-grounded assistant. Answer the QUESTION using only the SOURCES.
Cite the source number in square brackets after each sentence, like [1].
If the sources do not contain the answer, say that you do not know.

QUESTION: {question}

SOURCES:
{sources}
"""


@dataclass(frozen=True)
class Citation:
    number: int
    doc_id: str
    title: str
    score: float


@dataclass
class RAGResult:
    query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: int = 0
    quarantined: list[dict[str, str]] = field(default_factory=list)
    blocked: bool = False
    reasons: tuple[str, ...] = ()
    redactions: tuple[str, ...] = ()
    mode: str = "offline"
    prompt: str = ""
    invalid_citations: tuple[int, ...] = ()

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [
                {"number": c.number, "doc_id": c.doc_id, "title": c.title, "score": c.score}
                for c in self.citations
            ],
            "retrieved": self.retrieved,
            "quarantined": self.quarantined,
            "blocked": self.blocked,
            "reasons": list(self.reasons),
            "redactions": list(self.redactions),
            "mode": self.mode,
            "invalid_citations": list(self.invalid_citations),
        }


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    sources = "\n".join(
        f"[{number}] ({hit.doc_id}#{hit.index}) {hit.text}" for number, hit in enumerate(hits, start=1)
    )
    return PROMPT_TEMPLATE.format(question=question.strip(), sources=sources or "(none)")


@dataclass
class RetrievalOutcome:
    hits: list[Hit]
    quarantined: list[dict[str, str]]


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        guardrails: Guardrails | None = None,
        k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.guardrails = guardrails or Guardrails()
        self.k = k

    # ---- stage 1: the question -------------------------------------------
    def check_question(self, query: str) -> GuardVerdict:
        return self.guardrails.check_input(query)

    # ---- stage 2: retrieval with quarantine ------------------------------
    def retrieve(self, query: str) -> RetrievalOutcome:
        hits = self.retriever.search(query, k=self.k)
        clean: list[Hit] = []
        quarantined: list[dict[str, str]] = []
        for hit in hits:
            verdict: InjectionVerdict = self.guardrails.scan_document(hit.text)
            if verdict.flagged:
                quarantined.append(
                    {"doc_id": hit.doc_id, "chunk": hit.citation, "rules": ",".join(verdict.rules)}
                )
            else:
                clean.append(hit)
        return RetrievalOutcome(hits=clean, quarantined=quarantined)

    # ---- stage 3: generate and check -------------------------------------
    def generate(self, query: str, hits: Sequence[Hit]) -> tuple[str, tuple[str, ...], LLMResponse, str]:
        prompt = build_prompt(query, hits)
        response = self.llm.complete(prompt)
        verdict = self.guardrails.check_output(response.text)
        if verdict.allowed:
            return response.text, (), response, prompt
        return (
            "The generated answer was withheld by the output guardrail: " + verdict.summary(),
            verdict.reasons,
            response,
            prompt,
        )

    # ---- the whole thing -------------------------------------------------
    def answer(self, query: str) -> RAGResult:
        guard = self.check_question(query)
        if not guard.allowed:
            return RAGResult(
                query=query,
                answer="Request blocked by the input guardrail: " + guard.summary(),
                blocked=True,
                reasons=guard.reasons,
                mode=self.llm.mode,
            )

        outcome = self.retrieve(query)
        citations = [
            Citation(number=n, doc_id=h.doc_id, title=h.title, score=h.score)
            for n, h in enumerate(outcome.hits, start=1)
        ]
        answer, output_reasons, _response, prompt = self.generate(query, outcome.hits)

        used = {int(n) for n in CITATION_RE.findall(answer)}
        invalid = tuple(sorted(n for n in used if n < 1 or n > len(outcome.hits)))

        return RAGResult(
            query=query,
            answer=answer,
            citations=citations,
            retrieved=len(outcome.hits),
            quarantined=outcome.quarantined,
            blocked=False,
            reasons=output_reasons,
            redactions=guard.redactions,
            mode=self.llm.mode,
            prompt=prompt,
            invalid_citations=invalid,
        )


def default_pipeline(kind: str = "bm25", llm: LLMClient | None = None, k: int = 4) -> RAGPipeline:
    """Build the pipeline the service and the CLI use."""
    from .llm import get_llm
    from .retrieval import load_default_index

    return RAGPipeline(load_default_index(kind), llm or get_llm(), Guardrails(), k=k)
