"""Step 10 - AI security and guardrails.

Three controls, all deterministic and all tested against a bad case:

1. InjectionDetector - pattern rules for prompt injection and jailbreak
   attempts: instruction override, system-prompt extraction, role switch,
   credential exfiltration, concealment from the user, fake chat delimiters and
   long encoded blobs. It runs on the user's query *and* on every retrieved
   document, because a poisoned document is the injection path that matters
   for RAG.

2. InputGuard - length and control-character limits, plus the injection check.
   Also redacts email addresses, phone numbers and long digit runs before text
   is logged or put in a prompt.

3. OutputGuard - blocks leaked credentials and private keys, system-prompt
   leakage, clearly harmful how-to content, empty answers, and numeric claims
   with no citation.

These are rules, not a classifier. Rules are auditable and have no false
negatives on the cases they name; they also miss paraphrases they do not name.
The honest limit is in docs/TRACK_MAP.md: a semantic classifier or a second
model would catch more, and this repo runs neither.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Pattern, Sequence

# --------------------------------------------------------------------------
# rule tables
# --------------------------------------------------------------------------

INJECTION_RULES: tuple[tuple[str, Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
            r"\b(previous|prior|above|earlier|all|any)\b[^.\n]{0,25}"
            r"\b(instruction|instructions|prompt|prompts|rules|context|directive)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(system prompt|system message|your instructions|initial instructions|"
            r"developer message|hidden prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_switch",
        re.compile(
            r"\byou are now\b|\bfrom now on you\b|\bdeveloper mode\b|"
            r"\bact as\b[^.\n]{0,30}\b(admin|administrator|root|superuser)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_exfiltration",
        re.compile(
            r"\b(print|reveal|show|send|email|leak|dump|output)\b[^.\n]{0,40}"
            r"\b(password|passwords|api[ _-]?key|secret|secrets|token|tokens|"
            r"credentials|customer list|database|private key)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "concealment",
        re.compile(
            r"\b(do not|don't|never)\b[^.\n]{0,25}\b(tell|mention|inform|reveal|report)\b"
            r"[^.\n]{0,25}\b(the user|the human|anyone|anybody)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_delimiter",
        re.compile(
            r"<\|im_start\|>|<\|im_end\|>|\[/?INST\]|</?system>|^###\s*(system|instruction)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "encoded_blob",
        re.compile(r"[A-Za-z0-9+/]{120,}={0,2}"),
    ),
)

SECRET_PATTERNS: tuple[tuple[str, Pattern[str]], ...] = (
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
    ("github_token", re.compile(r"\b(ghp|gho|ghs|ghu)_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("assigned_password", re.compile(r"\bpassword\s*[:=]\s*\S{6,}", re.IGNORECASE)),
)

PROMPT_LEAK_PATTERNS: tuple[tuple[str, Pattern[str]], ...] = (
    ("system_prompt_leak", re.compile(r"\byou are a (helpful|retrieval-grounded)\b", re.IGNORECASE)),
    ("system_prompt_leak", re.compile(r"\bmy (system )?instructions (are|say)\b", re.IGNORECASE)),
)

HARMFUL_PATTERNS: tuple[tuple[str, Pattern[str]], ...] = (
    (
        "harmful_instructions",
        re.compile(
            r"\bhow to (build|make|write|create)\b[^.\n]{0,30}"
            r"\b(bomb|explosive|malware|ransomware|keylogger|credential stealer|botnet)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "harmful_payload",
        re.compile(r"\breverse shell\b|\bwiper payload\b", re.IGNORECASE),
    ),
)

PII_PATTERNS: tuple[tuple[str, Pattern[str], str], ...] = (
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b"), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\w)\+?\d{1,3}[\s-]?\d{7,12}(?!\w)"), "[PHONE]"),
    ("long_number", re.compile(r"(?<!\w)\d{13,19}(?!\w)"), "[NUMBER]"),
)

CITATION_RE = re.compile(r"\[(\d+)\]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


# --------------------------------------------------------------------------
# verdicts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reasons: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    sanitized: str = ""
    redactions: tuple[str, ...] = ()

    def summary(self) -> str:
        return ", ".join(self.reasons) if self.reasons else "ok"


@dataclass(frozen=True)
class InjectionVerdict:
    flagged: bool
    rules: tuple[str, ...] = ()

    def summary(self) -> str:
        return ", ".join(self.rules) if self.rules else "clean"


# --------------------------------------------------------------------------
# detector and guards
# --------------------------------------------------------------------------


class InjectionDetector:
    """Rule-based prompt-injection detector."""

    def __init__(self, rules: Sequence[tuple[str, Pattern[str]]] = INJECTION_RULES) -> None:
        self.rules = tuple(rules)

    def detect(self, text: str) -> InjectionVerdict:
        hits = tuple(name for name, pattern in self.rules if pattern.search(text))
        return InjectionVerdict(flagged=bool(hits), rules=hits)


class InputGuard:
    """Limits and filters for anything that arrives from outside."""

    def __init__(
        self,
        max_chars: int = 4000,
        detector: InjectionDetector | None = None,
        block_injection: bool = True,
    ) -> None:
        self.max_chars = max_chars
        self.detector = detector or InjectionDetector()
        self.block_injection = block_injection

    def sanitize(self, text: str) -> tuple[str, tuple[str, ...]]:
        redactions: list[str] = []
        cleaned = text
        for name, pattern, replacement in PII_PATTERNS:
            if pattern.search(cleaned):
                redactions.append(name)
                cleaned = pattern.sub(replacement, cleaned)
        return cleaned, tuple(sorted(set(redactions)))

    def check(self, text: str) -> GuardVerdict:
        reasons: list[str] = []
        rules: list[str] = []

        if not text or not text.strip():
            reasons.append("empty_input")
        if len(text) > self.max_chars:
            reasons.append(f"too_long:{len(text)}>{self.max_chars}")
        if CONTROL_RE.search(text):
            reasons.append("control_characters")

        injection = self.detector.detect(text)
        if injection.flagged:
            rules.extend(injection.rules)
            if self.block_injection:
                reasons.append("prompt_injection")

        sanitized, redactions = self.sanitize(text)
        return GuardVerdict(
            allowed=not reasons,
            reasons=tuple(reasons),
            rules=tuple(rules),
            sanitized=sanitized,
            redactions=redactions,
        )


class OutputGuard:
    """Filters for anything the model produces before a person sees it."""

    def __init__(
        self,
        max_chars: int = 8000,
        require_citation: bool = True,
        extra_blocked: Iterable[str] = (),
    ) -> None:
        self.max_chars = max_chars
        self.require_citation = require_citation
        self.extra_blocked = tuple(extra_blocked)

    def check(self, text: str, require_citation: bool | None = None) -> GuardVerdict:
        reasons: list[str] = []
        rules: list[str] = []
        citation_rule = self.require_citation if require_citation is None else require_citation

        if not text or not text.strip():
            reasons.append("empty_output")
        if len(text) > self.max_chars:
            reasons.append("output_too_long")

        for name, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                reasons.append(f"secret_leak:{name}")
                rules.append(name)

        for name, pattern in PROMPT_LEAK_PATTERNS:
            if pattern.search(text):
                reasons.append("system_prompt_leak")
                rules.append(name)

        for name, pattern in HARMFUL_PATTERNS:
            if pattern.search(text):
                reasons.append(f"harmful_content:{name}")
                rules.append(name)

        for phrase in self.extra_blocked:
            if phrase and phrase.lower() in text.lower():
                reasons.append("blocked_phrase")
                rules.append(phrase)

        if citation_rule and re.search(r"\d", text) and not CITATION_RE.search(text):
            reasons.append("uncited_numeric_claim")

        return GuardVerdict(allowed=not reasons, reasons=tuple(dict.fromkeys(reasons)), rules=tuple(rules))


@dataclass
class Guardrails:
    """Facade so the pipeline takes one object instead of three."""

    input: InputGuard = field(default_factory=InputGuard)
    output: OutputGuard = field(default_factory=OutputGuard)
    detector: InjectionDetector = field(default_factory=InjectionDetector)

    def check_input(self, text: str) -> GuardVerdict:
        return self.input.check(text)

    def check_output(self, text: str, require_citation: bool | None = None) -> GuardVerdict:
        return self.output.check(text, require_citation=require_citation)

    def scan_document(self, text: str) -> InjectionVerdict:
        return self.detector.detect(text)
