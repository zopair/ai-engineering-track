"""Step 7 - tool calling: a registry of real local tools.

An agent is only as real as the tools behind it. These are not stubs: each one
does actual work on this machine, has a typed parameter contract, validates its
arguments, and returns a structured observation or a structured error.

Tools:
  search_corpus   BM25 search over corpus/            (step 6 retriever)
  read_document   full text of one corpus document
  calculator      arithmetic on a parsed AST, never eval()
  text_stats      characters, words, sentences
  convert_units   length, mass and temperature
  today           current date in the user's timezone

`calculator` is the security-relevant one: it parses the expression and walks
the tree, allowing only arithmetic nodes, so no name lookup, no attribute
access and no call is possible. `read_document` only resolves ids that are
already in the corpus index, so no path traversal.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .retrieval import BM25Index, Chunk, default_corpus_dir, load_corpus, tokenize

MAX_EXPRESSION = 200
MAX_EXPONENT = 12


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]  # name -> "str" | "int" | "float"
    required: tuple[str, ...]
    func: Callable[..., dict[str, Any]]

    def contract(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
            "required": list(self.required),
        }


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    value: dict[str, Any] | None = None
    error: str | None = None

    @property
    def observation(self) -> str:
        if not self.ok:
            return f"error: {self.error}"
        return str((self.value or {}).get("observation", ""))


class ToolError(Exception):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> "ToolRegistry":
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool {spec.name!r}")
        self._tools[spec.name] = spec
        return self

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolError(f"unknown tool {name!r}; available: {', '.join(self.names())}")
        return self._tools[name]

    def contracts(self) -> list[dict[str, Any]]:
        return [self._tools[name].contract() for name in self.names()]

    def _coerce(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        unknown = set(args) - set(spec.parameters)
        if unknown:
            raise ToolError(f"unexpected arguments: {', '.join(sorted(unknown))}")
        missing = [name for name in spec.required if name not in args]
        if missing:
            raise ToolError(f"missing required arguments: {', '.join(missing)}")
        coerced: dict[str, Any] = {}
        for name, kind in spec.parameters.items():
            if name not in args:
                continue
            value = args[name]
            try:
                coerced[name] = int(value) if kind == "int" else float(value) if kind == "float" else str(value)
            except (TypeError, ValueError) as exc:
                raise ToolError(f"argument {name!r} must be {kind}") from exc
        return coerced

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        try:
            spec = self.get(name)
            coerced = self._coerce(spec, args or {})
            value = spec.func(**coerced)
            if not isinstance(value, dict):
                raise ToolError("tool returned a non-dict value")
            return ToolResult(tool=name, ok=True, value=value)
        except ToolError as exc:
            return ToolResult(tool=name, ok=False, error=str(exc))
        except Exception as exc:  # a tool bug must not kill the loop
            return ToolResult(tool=name, ok=False, error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------
# tool implementations
# --------------------------------------------------------------------------

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("only numbers are allowed")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BINOPS.get(type(node.op))
        if op is None:
            raise ToolError("operator not allowed")
        left, right = _eval_node(node.left), _eval_node(node.right)
        if op is operator.pow and abs(right) > MAX_EXPONENT:
            raise ToolError(f"exponent above {MAX_EXPONENT} is not allowed")
        if op in (operator.truediv, operator.floordiv, operator.mod) and right == 0:
            raise ToolError("division by zero")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARY.get(type(node.op))
        if op is None:
            raise ToolError("unary operator not allowed")
        return op(_eval_node(node.operand))
    raise ToolError(f"syntax not allowed: {type(node).__name__}")


def calculator(expression: str) -> dict[str, Any]:
    if len(expression) > MAX_EXPRESSION:
        raise ToolError(f"expression longer than {MAX_EXPRESSION} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid expression: {exc.msg}") from exc
    result = _eval_node(tree)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"value": result, "observation": f"{expression.strip()} = {result}"}


def text_stats(text: str) -> dict[str, Any]:
    words = tokenize(text)
    sentences = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "observation": f"{len(text)} characters, {len(words)} words, {len(sentences)} sentences",
    }


_LENGTH = {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "mi": 1609.344, "ft": 0.3048, "in": 0.0254}
_MASS = {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    source, target = from_unit.lower(), to_unit.lower()
    if source in _LENGTH and target in _LENGTH:
        converted = value * _LENGTH[source] / _LENGTH[target]
    elif source in _MASS and target in _MASS:
        converted = value * _MASS[source] / _MASS[target]
    elif source in {"c", "f", "k"} and target in {"c", "f", "k"}:
        celsius = value if source == "c" else (value - 32) * 5 / 9 if source == "f" else value - 273.15
        converted = celsius if target == "c" else celsius * 9 / 5 + 32 if target == "f" else celsius + 273.15
    else:
        raise ToolError(f"cannot convert {from_unit!r} to {to_unit!r}")
    converted = round(converted, 4)
    return {"value": converted, "observation": f"{value} {source} = {converted} {target}"}


def make_corpus_tools(chunks: list[Chunk]) -> tuple[Callable, Callable]:
    index = BM25Index(chunks)
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk)

    def search_corpus(query: str, k: int = 3) -> dict[str, Any]:
        hits = index.search(query, k=max(1, min(int(k), 10)))
        if not hits:
            return {"hits": [], "observation": "no matching documents in the corpus"}
        observation = " | ".join(f"{h.doc_id}#{h.index}: {h.text}" for h in hits)
        return {
            "hits": [{"doc_id": h.doc_id, "chunk": h.index, "score": h.score} for h in hits],
            "top_doc": hits[0].doc_id,
            "observation": observation,
        }

    def read_document(doc_id: str) -> dict[str, Any]:
        if doc_id not in by_doc:
            raise ToolError(f"unknown document {doc_id!r}; known: {', '.join(sorted(by_doc))}")
        text = " ".join(chunk.text for chunk in sorted(by_doc[doc_id], key=lambda c: c.index))
        return {"doc_id": doc_id, "observation": text}

    return search_corpus, read_document


def today(timezone: str = "Africa/Cairo") -> dict[str, Any]:
    try:
        from zoneinfo import ZoneInfo

        now = datetime.now(ZoneInfo(timezone))
        label = timezone
    except Exception:  # zoneinfo data missing on a bare container
        from datetime import timedelta, timezone as dt_timezone

        now = datetime.now(dt_timezone(timedelta(hours=2)))
        label = "UTC+02:00"
    return {"date": now.date().isoformat(), "time": now.strftime("%H:%M"), "timezone": label,
            "observation": f"today is {now.date().isoformat()} ({label})"}


def build_default_registry(corpus_dir: str | Path | None = None) -> ToolRegistry:
    chunks = load_corpus(corpus_dir or default_corpus_dir())
    search_corpus, read_document = make_corpus_tools(chunks)
    registry = ToolRegistry()
    registry.register(ToolSpec("search_corpus", "Search the local corpus with BM25 and return the best passages.",
                               {"query": "str", "k": "int"}, ("query",), search_corpus))
    registry.register(ToolSpec("read_document", "Return the full text of one corpus document by doc_id.",
                               {"doc_id": "str"}, ("doc_id",), read_document))
    registry.register(ToolSpec("calculator", "Evaluate an arithmetic expression (+ - * / // % ** and parentheses).",
                               {"expression": "str"}, ("expression",), calculator))
    registry.register(ToolSpec("text_stats", "Count characters, words and sentences in a text.",
                               {"text": "str"}, ("text",), text_stats))
    registry.register(ToolSpec("convert_units", "Convert length, mass or temperature units.",
                               {"value": "float", "from_unit": "str", "to_unit": "str"},
                               ("value", "from_unit", "to_unit"), convert_units))
    registry.register(ToolSpec("today", "Current date and time in the configured timezone.",
                               {"timezone": "str"}, (), today))
    return registry
