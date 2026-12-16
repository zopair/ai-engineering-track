"""Step 1 - Python the language, used the way the rest of the repo uses it.

Nothing exotic: the point is that the later steps are only readable because
these pieces are ordinary and typed. Each construct here is used somewhere in
the repo or tested in tests/test_step01_python_core.py.

  dataclass(frozen=True)   Document, Hit, Citation, Receipt
  Enum                     LogLevel, used by `log_line`
  Protocol                 LLMClient, Retriever, Planner
  generators               chunked, sliding_window (lazy, no list copy)
  context manager          Timer
  decorator                retry (with functools.wraps)
  exception hierarchy      AITrackError and its subclasses
  pathlib / json           corpus loading, receipt serialisation
  typing                   `X | None`, generics, TypeVar
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")


# --------------------------------------------------------------------------
# errors: one base class so a caller can catch everything this package raises
# --------------------------------------------------------------------------


class AITrackError(Exception):
    """Base class for this package's errors."""


class CorpusError(AITrackError):
    """The corpus is missing or malformed."""


class GuardrailError(AITrackError):
    """A guardrail rejected input it was told to reject."""


# --------------------------------------------------------------------------
# small value types
# --------------------------------------------------------------------------


class LogLevel(Enum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40


@dataclass(frozen=True, slots=True)
class Document:
    """A source document: immutable, comparable, hashable."""

    doc_id: str
    title: str
    text: str
    tags: tuple[str, ...] = ()

    @property
    def words(self) -> int:
        return len(self.text.split())

    def with_tag(self, tag: str) -> "Document":
        """Frozen dataclasses change by returning a copy, never in place."""
        if tag in self.tags:
            return self
        return Document(self.doc_id, self.title, self.text, self.tags + (tag,))


@dataclass(slots=True)
class Timer:
    """Context manager that records how long a block took."""

    label: str = ""
    elapsed_ms: float = field(default=0.0, init=False)
    _start: float = field(default=0.0, init=False, repr=False)

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000

    def __str__(self) -> str:
        return f"{self.label or 'block'}: {self.elapsed_ms:.1f} ms"


# --------------------------------------------------------------------------
# lazy iteration
# --------------------------------------------------------------------------


def chunked(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield lists of at most `size` items, lazily."""
    if size < 1:
        raise ValueError("size must be >= 1")
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def sliding_window(items: Sequence[T], size: int) -> Iterator[tuple[T, ...]]:
    """Overlapping windows of `size`, the shape a chunker needs."""
    if size < 1:
        raise ValueError("size must be >= 1")
    for start in range(len(items) - size + 1):
        yield tuple(items[start : start + size])


# --------------------------------------------------------------------------
# decorators
# --------------------------------------------------------------------------


def retry(attempts: int = 3, exceptions: tuple[type[BaseException], ...] = (Exception,), delay: float = 0.0):
    """Retry a function. Keeps its metadata with functools.wraps."""
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203 - retry loop by design
                    last = exc
                    if attempt == attempts:
                        break
                    if delay:
                        time.sleep(delay)
            assert last is not None
            raise last

        wrapper.attempts = attempts  # type: ignore[attr-defined]
        return wrapper

    return decorator


# --------------------------------------------------------------------------
# files and logging
# --------------------------------------------------------------------------


def read_text_files(directory: str | Path, pattern: str = "*.md") -> dict[str, str]:
    """Read matching files into {stem: text}. Raises a typed error, not OSError."""
    root = Path(directory)
    if not root.is_dir():
        raise CorpusError(f"not a directory: {root}")
    files = sorted(root.glob(pattern))
    if not files:
        raise CorpusError(f"no files matching {pattern} in {root}")
    return {path.stem: path.read_text(encoding="utf-8") for path in files}


def log_line(level: LogLevel, message: str, **fields: object) -> str:
    """One-line structured log entry: level, message, then key=value pairs."""
    suffix = " ".join(f"{key}={value}" for key, value in sorted(fields.items()))
    return f"{level.name:7s} {message}{(' | ' + suffix) if suffix else ''}"


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns `default` instead of raising. Used in scoring code."""
    return numerator / denominator if denominator else default
