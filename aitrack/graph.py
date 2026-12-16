"""Step 5 - LangChain / LangGraph, without the dependency.

LangGraph's model is small: a typed state, nodes that return partial updates,
normal edges, and conditional edges that pick the next node from the state.
That is enough to express a RAG flow, a retry loop, or an agent with a step
limit, and it is ~90 lines of plain Python.

This module implements that model (`StateGraph` -> `CompiledGraph.invoke`) and
builds the RAG flow on top of it (`build_rag_graph`). A test asserts the graph
produces exactly the same answer as the direct pipeline in `aitrack.rag`, so the
wiring is proven, not just drawn.

LangChain and LangGraph themselves are not installed: they pull a large
dependency tree for functionality that is not needed here, and the rules for
this project are free-only, no model downloads, no unvetted dependencies. The
one-to-one mapping to the real API is written out in docs/TRACK_MAP.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

END = "__end__"

NodeFn = Callable[[dict[str, Any]], dict[str, Any] | None]
RouterFn = Callable[[dict[str, Any]], str]


class GraphError(RuntimeError):
    pass


@dataclass
class TraceStep:
    node: str
    keys: tuple[str, ...]


@dataclass
class GraphRun:
    state: dict[str, Any]
    trace: list[TraceStep] = field(default_factory=list)
    stopped_reason: str = "end"

    @property
    def path(self) -> list[str]:
        return [step.node for step in self.trace]


class StateGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._conditional: dict[str, tuple[RouterFn, dict[str, str]]] = {}
        self._entry: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> "StateGraph":
        if name == END:
            raise GraphError("END is reserved")
        self._nodes[name] = fn
        return self

    def add_edge(self, source: str, target: str) -> "StateGraph":
        self._edges[source] = target
        return self

    def add_conditional_edges(self, source: str, router: RouterFn, mapping: dict[str, str]) -> "StateGraph":
        self._conditional[source] = (router, dict(mapping))
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        self._entry = name
        return self

    def compile(self) -> "CompiledGraph":
        if not self._entry:
            raise GraphError("graph has no entry point")
        targets: set[str] = set()
        for source, target in self._edges.items():
            self._check_node(source)
            if target != END:
                self._check_node(target)
            targets.add(target)
        for source, (router, mapping) in self._conditional.items():
            self._check_node(source)
            for key, target in mapping.items():
                if target != END:
                    self._check_node(target)
                targets.add(target)
        for name in self._nodes:
            if name not in targets and name != self._entry:
                raise GraphError(f"node {name!r} is unreachable")
        return CompiledGraph(self._nodes, self._edges, self._conditional, self._entry)

    def _check_node(self, name: str) -> None:
        if name not in self._nodes:
            raise GraphError(f"unknown node {name!r}")


class CompiledGraph:
    def __init__(
        self,
        nodes: dict[str, NodeFn],
        edges: dict[str, str],
        conditional: dict[str, tuple[RouterFn, dict[str, str]]],
        entry: str,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional = conditional
        self._entry = entry

    def invoke(self, state: dict[str, Any], max_steps: int = 20) -> GraphRun:
        current = self._entry
        run = GraphRun(state=dict(state))
        steps = 0
        while True:
            if steps >= max_steps:
                run.stopped_reason = f"step_limit:{max_steps}"
                return run
            steps += 1
            node = self._nodes[current]
            update = node(run.state)
            if update:
                run.state.update(update)
            run.trace.append(TraceStep(current, tuple(sorted((update or {}).keys()))))

            if current in self._conditional:
                router, mapping = self._conditional[current]
                key = router(run.state)
                if key not in mapping:
                    raise GraphError(f"router for {current!r} returned unknown key {key!r}")
                nxt = mapping[key]
            elif current in self._edges:
                nxt = self._edges[current]
            else:
                run.stopped_reason = "end"
                return run

            if nxt == END:
                run.stopped_reason = "end"
                return run
            current = nxt


def build_rag_graph(pipeline) -> CompiledGraph:
    """The RAG flow as a graph, using the pipeline's own stages.

    guard -> (blocked -> refuse) | (ok -> retrieve) -> generate -> validate -> end
    """
    graph = StateGraph()

    def guard(state: dict[str, Any]) -> dict[str, Any]:
        verdict = pipeline.check_question(state["query"])
        return {"guard": verdict}

    def route_after_guard(state: dict[str, Any]) -> str:
        return "ok" if state["guard"].allowed else "blocked"

    def refuse(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "answer": "Request blocked by the input guardrail: " + state["guard"].summary(),
            "blocked": True,
        }

    def retrieve(state: dict[str, Any]) -> dict[str, Any]:
        outcome = pipeline.retrieve(state["query"])
        return {"hits": outcome.hits, "quarantined": outcome.quarantined}

    def generate(state: dict[str, Any]) -> dict[str, Any]:
        answer, reasons, _response, prompt = pipeline.generate(state["query"], state["hits"])
        return {"answer": answer, "reasons": reasons, "prompt": prompt}

    def validate(state: dict[str, Any]) -> dict[str, Any]:
        used = {int(n) for n in re.findall(r"\[(\d+)\]", state["answer"])}
        invalid = tuple(sorted(n for n in used if n < 1 or n > len(state["hits"])))
        return {"invalid_citations": invalid}

    graph.add_node("guard", guard)
    graph.add_node("refuse", refuse)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.set_entry_point("guard")
    graph.add_conditional_edges("guard", route_after_guard, {"ok": "retrieve", "blocked": "refuse"})
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("refuse", END)
    graph.add_edge("validate", END)
    return graph.compile()
