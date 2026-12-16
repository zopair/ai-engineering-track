"""Step 8 - the agent project: a tool-calling loop with limits and receipts.

The loop is the product here, not the intelligence. On each turn the planner
picks one tool call, the registry runs it, the observation goes back into the
state, and the loop continues until the planner has enough to answer or the
step limit stops it.

Built and tested:
  * a registry of six real local tools with typed contracts (step 7)
  * a bounded loop: max_steps, per-step receipts, a stopped_reason on every run
  * signed hash-chained receipts for every step (aitrack.receipts)
  * the same LLM seam as the RAG pipeline for the final answer (step 4)
  * a deterministic rule-based planner, so the whole thing runs with no model

Not built: a model that decides which tool to call. `Planner` is the seam for
it; swapping RulePlanner for a model-backed planner is the documented next
step, and it is untested here because it needs a model.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .agent_tools import ToolRegistry, build_default_registry
from .guardrails import Guardrails
from .llm import ExtractiveLLM, LLMClient
from .receipts import ReceiptLog, new_key, verify_chain, Receipt

EXPRESSION_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[-+*/%^]\s*-?\d+(?:\.\d+)?)+")
CONVERT_RE = re.compile(r"convert\s+(-?\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in)\s+([a-z]+)", re.IGNORECASE)
FULLTEXT_RE = re.compile(r"\b(full|entire|whole|everything|all the|complete)\b", re.IGNORECASE)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Action:
    tool: str
    args: dict[str, Any]
    note: str = ""


@dataclass
class AgentStep:
    index: int
    action: Action
    ok: bool
    observation: str
    error: str | None = None
    value: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tool": self.action.tool,
            "args": self.action.args,
            "ok": self.ok,
            "observation": self.observation,
            "error": self.error,
        }


@dataclass
class AgentRun:
    question: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    stopped_reason: str = "end"
    receipts: list[Receipt] = field(default_factory=list)
    trace_ok: bool = False
    trace_detail: str = ""

    def as_dict(self, include_prompt: bool = False) -> dict[str, Any]:
        payload = {
            "question": self.question,
            "answer": self.answer,
            "steps": [s.as_dict() for s in self.steps],
            "stopped_reason": self.stopped_reason,
            "receipts": [r.as_dict() for r in self.receipts],
            "trace_ok": self.trace_ok,
            "trace_detail": self.trace_detail,
        }
        if include_prompt:
            payload["prompt"] = self.prompt
        return payload

    prompt: str = ""


class Planner(Protocol):
    name: str

    def next_action(self, question: str, steps: list[AgentStep]) -> Action | None:
        ...


class RulePlanner:
    """Deterministic planner: intent rules, then one follow-up read."""

    name = "rule-planner-v1"

    def next_action(self, question: str, steps: list[AgentStep]) -> Action | None:
        if not steps:
            return self._first(question)

        last = steps[-1]
        if last.action.tool == "search_corpus" and last.ok:
            hits = (last.value or {}).get("hits") or []
            if hits:
                return Action("read_document", {"doc_id": hits[0]["doc_id"]}, "read the top document for context")
        return None

    def _first(self, question: str) -> Action:
        expression = EXPRESSION_RE.search(question)
        if expression:
            return Action("calculator", {"expression": expression.group(0).replace("^", "**")},
                          "arithmetic question")
        convert = CONVERT_RE.search(question)
        if convert:
            value, source, target = convert.groups()
            return Action("convert_units", {"value": float(value), "from_unit": source, "to_unit": target},
                          "unit conversion question")
        lowered = question.lower()
        if ("how many words" in lowered or "word count" in lowered) and "corpus" not in lowered:
            return Action("text_stats", {"text": question}, "counting question")
        if re.search(r"\b(today|what day|current date|date is it)\b", lowered):
            return Action("today", {}, "date question")
        return Action("search_corpus", {"query": question, "k": 3}, "corpus question")


class ScriptedPlanner:
    """Repeats one action forever. Used to prove the step limit stops a runaway loop."""

    name = "scripted-planner"

    def __init__(self, tool: str = "search_corpus", args: dict[str, Any] | None = None) -> None:
        self.tool = tool
        self.args = args or {"query": "warranty", "k": 1}

    def next_action(self, question: str, steps: list[AgentStep]) -> Action | None:
        return Action(self.tool, dict(self.args), "scripted repeat")


DIRECT_TOOLS = {"calculator", "convert_units", "today", "text_stats"}


def _compose_answer(question: str, steps: list[AgentStep], llm: LLMClient) -> tuple[str, str]:
    """Turn observations into a final answer. Returns (answer, prompt)."""
    usable = [s for s in steps if s.ok and s.observation]
    if not usable:
        return "No tool produced a usable observation.", ""

    direct = [s for s in usable if s.action.tool in DIRECT_TOOLS]
    if direct:
        return direct[-1].observation, ""

    # A full document read supersedes the search snippets it came from: they
    # are the same text, and mixing them makes the answer repeat itself.
    reads = [s for s in usable if s.action.tool == "read_document"]
    chosen = reads[-1:] if reads else usable
    sources = "\n".join(f"[{n}] ({s.action.tool}) {s.observation}" for n, s in enumerate(chosen, start=1))
    prompt = (
        "You are a retrieval-grounded assistant. Answer the QUESTION using only the SOURCES.\n"
        "Cite the source number in square brackets after each sentence, like [1].\n"
        "If the sources do not contain the answer, say that you do not know.\n\n"
        f"QUESTION: {question}\n\nSOURCES:\n{sources}\n"
    )
    return llm.complete(prompt).text, prompt


class Agent:
    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner | None = None,
        llm: LLMClient | None = None,
        guardrails: Guardrails | None = None,
        key: bytes | None = None,
        max_steps: int = 5,
    ) -> None:
        self.registry = registry
        self.planner = planner or RulePlanner()
        self.llm = llm or ExtractiveLLM()
        self.guardrails = guardrails or Guardrails()
        self.key = key or new_key()
        self.max_steps = max_steps

    def run(self, question: str) -> AgentRun:
        run = AgentRun(question=question, answer="")
        log = ReceiptLog(self.key)
        log.append("run_start", {"question_sha256": _sha(question), "max_steps": self.max_steps,
                                 "planner": self.planner.name, "llm": self.llm.name})

        guard = self.guardrails.check_input(question)
        if not guard.allowed:
            run.stopped_reason = "input_blocked"
            run.answer = "Request blocked by the input guardrail: " + guard.summary()
            log.append("blocked", {"reasons": list(guard.reasons)})
            run.receipts = log.receipts
            run.trace_ok = log.verify().ok
            return run

        steps: list[AgentStep] = []
        while True:
            if len(steps) >= self.max_steps:
                run.stopped_reason = f"step_limit:{self.max_steps}"
                break
            action = self.planner.next_action(question, steps)
            if action is None:
                run.stopped_reason = "end"
                break
            result = self.registry.call(action.tool, action.args)
            step = AgentStep(
                index=len(steps),
                action=action,
                ok=result.ok,
                observation=result.observation,
                error=result.error,
                value=result.value,
            )
            steps.append(step)
            log.append("tool_call", {
                "step": step.index,
                "tool": action.tool,
                "args": action.args,
                "ok": result.ok,
                "observation_sha256": _sha(step.observation),
                "error": result.error,
            })

        answer, prompt = _compose_answer(question, steps, self.llm)
        computed = any(step.action.tool in DIRECT_TOOLS for step in steps if step.ok)
        verdict = self.guardrails.check_output(answer, require_citation=not computed)
        if not verdict.allowed:
            answer = "The generated answer was withheld by the output guardrail: " + verdict.summary()

        run.steps = steps
        run.answer = answer
        run.prompt = prompt
        log.append("final", {
            "answer_sha256": _sha(answer),
            "stopped_reason": run.stopped_reason,
            "steps": len(steps),
            "output_guard": verdict.summary(),
        })
        run.receipts = log.receipts
        verification = log.verify()
        run.trace_ok = verification.ok
        run.trace_detail = verification.summary()
        return run


def default_agent(max_steps: int = 5, key: bytes | None = None) -> Agent:
    return Agent(build_default_registry(), RulePlanner(), ExtractiveLLM(), Guardrails(), key, max_steps)


def verify_run(receipts: list[Receipt], key: bytes):
    """Public helper so a caller can re-verify a stored trace."""
    return verify_chain(receipts, key)
