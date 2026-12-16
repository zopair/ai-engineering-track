"""Step 4 - LLMs behind one small interface, with a deterministic offline mode.

The point of this module is the seam, not the model. Everything downstream
(the RAG pipeline, the evals, the HTTP service) talks to `LLMClient` and never
to a vendor SDK, so swapping the offline answerer for a hosted model is one
line in `get_llm()`.

Modes
-----
offline  ExtractiveLLM: reads the SOURCES block of the prompt and answers with
         the sentences that best match the question. Deterministic, no weights,
         no network. It is an extractive answerer, not a neural model, and the
         answer text says so when it is asked to explain itself.
template TemplateLLM: ignores the question and returns a fixed string. Used by
         tests to prove the pipeline plumbing without depending on extraction.
http     HTTPChatLLM: any OpenAI-compatible chat endpoint. Requires
         AITRACK_LLM_BASE_URL, AITRACK_LLM_API_KEY and AITRACK_LLM_MODEL.
         Documented, never run in this repo (no paid API, no key available), so
         it is unproven. See docs/TRACK_MAP.md.

Not built: a trained model, streaming, tool-calling APIs, token accounting
against a real provider.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .retrieval import STOPWORDS, tokenize

SOURCE_RE = re.compile(r"^\[(\d+)\]\s*\(([^)]+)\)\s*(.*)$", re.MULTILINE)
QUESTION_RE = re.compile(r"^QUESTION:\s*(.+)$", re.MULTILINE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MIN_SENTENCE_TERMS = 4

NO_ANSWER = "I do not have enough information in the provided sources to answer that."


class LLMError(RuntimeError):
    """Raised when an LLM backend cannot produce a completion."""


class LLMNotConfigured(LLMError):
    """Raised when a hosted backend is selected without its settings."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    mode: str
    deterministic: bool
    meta: dict[str, str] = field(default_factory=dict)


class LLMClient(Protocol):
    """The only contract the rest of the repo depends on."""

    name: str
    mode: str

    def complete(self, prompt: str) -> LLMResponse:
        ...


def _parse_prompt(prompt: str) -> tuple[str, list[tuple[str, str]]]:
    """Pull the question and the numbered sources out of a RAG prompt."""
    question_match = QUESTION_RE.search(prompt)
    question = question_match.group(1).strip() if question_match else prompt.strip()
    sources: list[tuple[str, str]] = []
    for number, _label, text in SOURCE_RE.findall(prompt):
        # The label is provenance for a human reader; the sentence comes from
        # the text only, so it never leaks into the answer.
        sources.append((number, text.strip()))
    return question, sources


def _sentences(text: str) -> list[str]:
    """Split on sentence enders followed by a capital, so 3.4.1 stays whole."""
    out = []
    for piece in SENTENCE_SPLIT_RE.split(text):
        sentence = piece.strip()
        if not sentence:
            continue
        # Titles and headings survive chunking as fragments ("Warranty policy.").
        # They match the query but carry no answer, so drop the short ones.
        if len(tokenize(sentence)) < MIN_SENTENCE_TERMS:
            continue
        out.append(sentence)
    return out


class ExtractiveLLM:
    """Deterministic offline answerer: no weights, no network, same input -> same output."""

    name = "extractive-offline-v1"
    mode = "offline"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def complete(self, prompt: str) -> LLMResponse:
        question, sources = _parse_prompt(prompt)
        terms = {t for t in tokenize(question) if t not in STOPWORDS}
        if not sources or not terms:
            return LLMResponse(NO_ANSWER, self.name, self.mode, True, {"reason": "no_sources_or_terms"})

        scored: list[tuple[float, int, str, str]] = []
        for order, (number, text) in enumerate(sources):
            for sentence in _sentences(text):
                words = set(tokenize(sentence))
                overlap = len(terms & words)
                if overlap == 0:
                    continue
                # Normalise by sentence length so a long paragraph does not win
                # just by being long.
                score = overlap / (len(words) ** 0.5)
                scored.append((score, -order, number, sentence))

        if not scored:
            return LLMResponse(NO_ANSWER, self.name, self.mode, True, {"reason": "no_overlap"})

        scored.sort(key=lambda item: (-item[0], item[1], item[3]))
        chosen: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _score, _order, number, sentence in scored:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((number, sentence))
            if len(chosen) >= self.max_sentences:
                break

        parts = [f"{sentence} [{number}]" for number, sentence in chosen]
        answer = " ".join(parts)
        return LLMResponse(answer, self.name, self.mode, True, {"sentences": str(len(parts))})


class TemplateLLM:
    """Fixed reply. Exists so tests can isolate the pipeline from extraction quality."""

    name = "template-v1"
    mode = "template"

    def __init__(self, reply: str = "ANSWER-FROM-TEMPLATE [1]") -> None:
        self.reply = reply

    def complete(self, prompt: str) -> LLMResponse:
        return LLMResponse(self.reply, self.name, self.mode, True)


class HTTPChatLLM:
    """Any OpenAI-compatible /chat/completions endpoint.

    Unproven in this repo: it needs a paid or self-hosted endpoint and a key,
    which the project rules exclude. The code path is here so the seam is real,
    and it fails loudly instead of pretending.
    """

    name = "http-chat"
    mode = "http"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, prompt: str) -> LLMResponse:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode())
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - needs network
            raise LLMError(f"LLM request failed: {exc}") from exc
        text = body["choices"][0]["message"]["content"]
        return LLMResponse(text.strip(), self.model, self.mode, False)


def get_llm(mode: str | None = None) -> LLMClient:
    """Build the configured backend. Default is the offline one."""
    chosen = (mode or os.environ.get("AITRACK_LLM_MODE") or "offline").lower()
    if chosen == "offline":
        return ExtractiveLLM()
    if chosen == "template":
        return TemplateLLM()
    if chosen == "http":
        base_url = os.environ.get("AITRACK_LLM_BASE_URL", "")
        api_key = os.environ.get("AITRACK_LLM_API_KEY", "")
        model = os.environ.get("AITRACK_LLM_MODEL", "")
        if not (base_url and api_key and model):
            raise LLMNotConfigured(
                "AITRACK_LLM_MODE=http needs AITRACK_LLM_BASE_URL, AITRACK_LLM_API_KEY and AITRACK_LLM_MODEL"
            )
        return HTTPChatLLM(base_url, api_key, model)
    raise LLMNotConfigured(f"unknown LLM mode: {chosen}")


def available_modes() -> Sequence[str]:
    return ("offline", "template", "http")
