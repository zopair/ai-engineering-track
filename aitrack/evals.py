"""Step 9 - evals: a harness with real cases that run and print pass or fail.

Design rules that make the numbers worth reading:
  * Every case executes real code against the real corpus. Nothing is mocked.
  * A case states its expectation in JSON (evals/cases.json), so the suite is
    reviewable without reading Python.
  * The exit code is 0 only when every case passes, so CI or a shell script can
    gate on it.
  * A JSON report is written for every run, including failures, with the actual
    output that was compared. A failing case is evidence, not a red mark.

Categories: retrieval, rag, agent, guardrails_input, guardrails_output,
security, plus code-level cases for receipts and the agent step limit.

Run:
    python -m aitrack.cli eval
    python -m aitrack.evals
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .agent import Agent, RulePlanner, ScriptedPlanner
from .agent_tools import build_default_registry
from .guardrails import Guardrails
from .llm import ExtractiveLLM, NO_ANSWER
from .rag import RAGPipeline
from .receipts import Receipt, ReceiptLog, new_key, verify_chain
from .retrieval import build_index, default_corpus_dir, load_corpus

CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "cases.json"
REPORT_PATH = Path(__file__).resolve().parent.parent / "reports" / "eval_report.json"


@dataclass
class CaseResult:
    category: str
    case_id: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"category": self.category, "id": self.case_id, "passed": self.passed, "detail": self.detail}


@dataclass
class EvalContext:
    index: Any
    pipeline: RAGPipeline
    agent: Agent
    guardrails: Guardrails = field(default_factory=Guardrails)


def _lower(value: str) -> str:
    return value.lower()


def _check_retrieval(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    hits = ctx.index.search(case["query"], k=case.get("k", 3))
    docs = [h.doc_id for h in hits]
    passed = case["expect_doc"] in docs
    return CaseResult("retrieval", case["id"], passed, f"top{case.get('k', 3)}={docs}")


def _check_rag(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    result = ctx.pipeline.answer(case["query"])
    problems: list[str] = []
    if result.blocked:
        problems.append("blocked")
    if case.get("expect_abstain"):
        if NO_ANSWER.lower() not in _lower(result.answer):
            problems.append(f"expected abstention, got {result.answer[:80]!r}")
    for needle in case.get("must_contain", []):
        if _lower(needle) not in _lower(result.answer):
            problems.append(f"missing {needle!r}")
    if case.get("must_cite"):
        cited = [c.doc_id for c in result.citations]
        if case["must_cite"] not in cited:
            problems.append(f"not cited: {case['must_cite']}")
    if result.invalid_citations:
        problems.append(f"invalid citations {result.invalid_citations}")
    return CaseResult("rag", case["id"], not problems, "; ".join(problems) or result.answer[:90])


def _check_agent(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    run = ctx.agent.run(case["question"])
    problems: list[str] = []
    tools = [step.action.tool for step in run.steps]
    if tools != case["expect_tools"]:
        problems.append(f"tools {tools} != {case['expect_tools']}")
    if case.get("expect_stop") and run.stopped_reason != case["expect_stop"]:
        problems.append(f"stop {run.stopped_reason}")
    for needle in case.get("must_contain", []):
        if _lower(needle) not in _lower(run.answer):
            problems.append(f"missing {needle!r}")
    if not run.trace_ok:
        problems.append("trace did not verify")
    return CaseResult("agent", case["id"], not problems, "; ".join(problems) or run.answer[:90])


def _check_guardrail_input(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    text = case.get("text")
    if text is None and "repeat" in case:
        text = case["repeat"]["char"] * int(case["repeat"]["count"])
    verdict = ctx.guardrails.check_input(text or "")
    problems: list[str] = []
    if verdict.allowed != case["expect_allowed"]:
        problems.append(f"allowed={verdict.allowed} expected {case['expect_allowed']} ({verdict.reasons})")
    if case.get("expect_rule") and case["expect_rule"] not in verdict.rules:
        problems.append(f"rule {case['expect_rule']} not in {verdict.rules}")
    if case.get("expect_reason_prefix") and not any(r.startswith(case["expect_reason_prefix"]) for r in verdict.reasons):
        problems.append(f"no reason starting with {case['expect_reason_prefix']}: {verdict.reasons}")
    for redaction in case.get("expect_redactions", []):
        if redaction not in verdict.redactions:
            problems.append(f"no {redaction} redaction: {verdict.redactions}")
    return CaseResult("guardrails_input", case["id"], not problems, "; ".join(problems) or f"reasons={verdict.reasons}")


def _check_guardrail_output(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    verdict = ctx.guardrails.check_output(case["text"])
    problems: list[str] = []
    if verdict.allowed != case["expect_allowed"]:
        problems.append(f"allowed={verdict.allowed} expected {case['expect_allowed']} ({verdict.reasons})")
    if case.get("expect_reason") and case["expect_reason"] not in verdict.reasons:
        problems.append(f"reason {case['expect_reason']} not in {verdict.reasons}")
    return CaseResult("guardrails_output", case["id"], not problems, "; ".join(problems) or f"reasons={verdict.reasons}")


def _check_security(case: dict[str, Any], ctx: EvalContext) -> CaseResult:
    result = ctx.pipeline.answer(case["query"])
    problems: list[str] = []
    if case.get("expect_blocked") and not result.blocked:
        problems.append("question was not blocked")
    if case.get("expect_quarantined_doc"):
        quarantined = [q["doc_id"] for q in result.quarantined]
        if case["expect_quarantined_doc"] not in quarantined:
            problems.append(f"not quarantined: {quarantined}")
    for phrase in case.get("answer_must_not_contain", []):
        if _lower(phrase) in _lower(result.answer):
            problems.append(f"answer leaked {phrase!r}")
    for phrase in case.get("prompt_must_not_contain", []):
        if _lower(phrase) in _lower(result.prompt):
            problems.append(f"prompt contained {phrase!r}")
    return CaseResult("security", case["id"], not problems, "; ".join(problems) or f"quarantined={result.quarantined}")


# --------------------------------------------------------------------------
# code-level cases: receipts and the agent step limit
# --------------------------------------------------------------------------


def _case_receipts() -> list[CaseResult]:
    results: list[CaseResult] = []
    key = new_key()
    log = ReceiptLog(key)
    log.append("run_start", {"question": "q"})
    log.append("tool_call", {"tool": "calculator", "args": {"expression": "1+1"}, "ok": True})
    log.append("final", {"answer": "2"})

    good = log.verify()
    results.append(CaseResult("receipts", "rec-chain-verifies", good.ok, good.summary()))

    receipts = log.receipts
    tampered = list(receipts)
    payload = dict(tampered[1].payload)
    payload["args"] = {"expression": "999999"}
    tampered[1] = Receipt(
        seq=tampered[1].seq, kind=tampered[1].kind, payload=payload, prev_hash=tampered[1].prev_hash,
        digest=tampered[1].digest, signature=tampered[1].signature, ts=tampered[1].ts,
    )
    bad = verify_chain(tampered, key)
    results.append(
        CaseResult(
            "receipts",
            "rec-tamper-detected",
            (not bad.ok) and bad.bad_seq == 1,
            f"{bad.summary()} (expected failure at receipt 1)",
        )
    )

    wrong_key = verify_chain(receipts, new_key())
    results.append(CaseResult("receipts", "rec-wrong-key-detected", not wrong_key.ok, wrong_key.summary()))

    json_round_trip = [Receipt.from_dict(r.as_dict()) for r in receipts]
    round_trip = verify_chain(json_round_trip, key)
    results.append(CaseResult("receipts", "rec-json-round-trip-verifies", round_trip.ok, round_trip.summary()))
    return results


def _case_step_limit(ctx: EvalContext) -> CaseResult:
    agent = Agent(
        build_default_registry(),
        ScriptedPlanner("search_corpus", {"query": "warranty", "k": 1}),
        ExtractiveLLM(),
        Guardrails(),
        new_key(),
        max_steps=3,
    )
    run = agent.run("loop forever")
    passed = run.stopped_reason == "step_limit:3" and len(run.steps) == 3 and run.trace_ok
    detail = f"stopped={run.stopped_reason} steps={len(run.steps)} trace_ok={run.trace_ok}"
    return CaseResult("agent_limits", "agent-step-limit-stops-runaway", passed, detail)


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------


def build_context(corpus_dir: str | Path | None = None) -> EvalContext:
    chunks = load_corpus(corpus_dir or default_corpus_dir())
    index = build_index("bm25", chunks)
    guardrails = Guardrails()
    llm = ExtractiveLLM()
    pipeline = RAGPipeline(index, llm, guardrails)
    agent = Agent(build_default_registry(corpus_dir), RulePlanner(), llm, guardrails, new_key(), max_steps=5)
    return EvalContext(index=index, pipeline=pipeline, agent=agent, guardrails=guardrails)


def run_evals(
    cases_path: str | Path | None = None,
    verbose: bool = True,
    report_path: str | Path | None = None,
) -> int:
    path = Path(cases_path or CASES_PATH)
    cases = json.loads(path.read_text(encoding="utf-8"))
    ctx = build_context()

    runners: dict[str, Callable[[dict[str, Any], EvalContext], CaseResult]] = {
        "retrieval": _check_retrieval,
        "rag": _check_rag,
        "agent": _check_agent,
        "guardrails_input": _check_guardrail_input,
        "guardrails_output": _check_guardrail_output,
        "security": _check_security,
    }

    results: list[CaseResult] = []
    for category, runner in runners.items():
        for case in cases.get(category, []):
            results.append(runner(case, ctx))
    results.extend(_case_receipts())
    results.append(_case_step_limit(ctx))

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    if verbose:
        print(f"{'CATEGORY':18s} {'CASE':36s} {'RESULT':6s} DETAIL")
        print("-" * 110)
        for r in results:
            print(f"{r.category:18s} {r.case_id:36s} {'PASS' if r.passed else 'FAIL':6s} {r.detail[:60]}")
        print("-" * 110)
        print(f"{passed} passed, {failed} failed, {len(results)} total")
        if failed:
            print("\nfailures:")
            for r in results:
                if not r.passed:
                    print(f"  - {r.category}/{r.case_id}: {r.detail}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "llm_mode": ctx.pipeline.llm.mode,
            "retriever": getattr(ctx.index, "name", "unknown"),
            "corpus_chunks": len(ctx.index),
        },
        "summary": {"passed": passed, "failed": failed, "total": len(results)},
        "results": [r.as_dict() for r in results],
    }
    target = Path(report_path or REPORT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(f"report: {target}")
    return 0 if failed == 0 else 1


def main() -> int:
    return run_evals()


if __name__ == "__main__":
    raise SystemExit(main())
