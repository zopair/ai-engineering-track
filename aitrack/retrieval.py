"""Step 6 - Retrieval: BM25 and TF-IDF over a small local corpus.

No embeddings and no vector database, because both need a model or a service.
Lexical retrieval is the honest offline baseline: it is fast, deterministic and
easy to inspect, and it is what you measure a fancier retriever against.

Two retrievers implement the same `Retriever` protocol so the RAG pipeline does
not care which one it holds:

  BM25Index   Okapi BM25 (k1=1.5, b=0.75). Term-frequency saturation plus
              document-length normalisation.
  TfidfIndex  Cosine similarity over sublinear TF-IDF vectors. Included so the
              two can be compared on the same queries (see the eval harness).

Chunking: documents are split into overlapping word windows so a long document
cannot drown a short precise one, and so a citation points at a passage rather
than a whole file.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
HEADING_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)

STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its of on or our so than that the their them then there
    these they this to was we were what when where which who why will with would you
    your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping dotted and hyphenated forms such as 3.4.1."""
    return TOKEN_RE.findall(text.lower())


def content_terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.index}"


@dataclass(frozen=True)
class Hit:
    doc_id: str
    title: str
    index: int
    score: float
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.index}"


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 4) -> list[Hit]:
        ...

    def __len__(self) -> int:
        ...


def split_document(text: str, max_words: int = 70, overlap: int = 15) -> list[str]:
    """Word-window chunking with overlap, so answers spanning a break survive."""
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max(max_words - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def load_corpus(directory: str | Path, max_words: int = 70, overlap: int = 15) -> list[Chunk]:
    """Read every .md file in a directory and chunk it.

    README.md is skipped: it describes the corpus, it is not part of it.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    chunks: list[Chunk] = []
    for path in sorted(root.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        raw = path.read_text(encoding="utf-8")
        heading = HEADING_RE.search(raw)
        title = heading.group(1).strip() if heading else path.stem
        # Drop the markdown marker but keep the heading words: they carry terms
        # a query is likely to use, and the text then reads as a sentence.
        raw = re.sub(r"^#\s+(.+)$", r"\1.", raw, flags=re.MULTILINE)
        for index, piece in enumerate(split_document(raw, max_words=max_words, overlap=overlap)):
            chunks.append(Chunk(doc_id=path.stem, title=title, index=index, text=piece))
    return chunks


class BM25Index:
    """Okapi BM25."""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25Index needs at least one chunk")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_freqs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()
        for chunk in self.chunks:
            terms = content_terms(chunk.text)
            self._term_freqs.append(Counter(terms))
            self._lengths.append(len(terms))
            self._df.update(set(terms))
        self._avg_len = sum(self._lengths) / len(self._lengths) or 1.0

    def __len__(self) -> int:
        return len(self.chunks)

    def idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, chunk_position: int) -> float:
        terms = content_terms(query)
        if not terms:
            return 0.0
        tf = self._term_freqs[chunk_position]
        length = self._lengths[chunk_position]
        total = 0.0
        for term in terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * length / self._avg_len)
            total += self.idf(term) * (freq * (self.k1 + 1)) / denom
        return total

    def search(self, query: str, k: int = 4) -> list[Hit]:
        scored = [(self.score(query, i), i) for i in range(len(self.chunks))]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            Hit(
                doc_id=self.chunks[i].doc_id,
                title=self.chunks[i].title,
                index=self.chunks[i].index,
                score=round(s, 6),
                text=self.chunks[i].text,
            )
            for s, i in scored[:k]
        ]


class TfidfIndex:
    """Cosine similarity over sublinear TF-IDF vectors."""

    name = "tfidf"

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("TfidfIndex needs at least one chunk")
        self.chunks = list(chunks)
        docs = [Counter(content_terms(c.text)) for c in self.chunks]
        df: Counter[str] = Counter()
        for counts in docs:
            df.update(counts.keys())
        n = len(docs)
        self._idf = {term: math.log((1 + n) / (1 + count)) + 1 for term, count in df.items()}
        self._vectors = [self._vectorise(counts) for counts in docs]

    def __len__(self) -> int:
        return len(self.chunks)

    def _vectorise(self, counts: Counter[str]) -> dict[str, float]:
        vector = {}
        for term, count in counts.items():
            weight = (1 + math.log(count)) * self._idf.get(term, 0.0)
            if weight:
                vector[term] = weight
        norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0
        return {term: weight / norm for term, weight in vector.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        query_vector = self._vectorise(Counter(content_terms(query)))
        scored: list[tuple[float, int]] = []
        for position, vector in enumerate(self._vectors):
            score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if score > 0:
                scored.append((score, position))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            Hit(
                doc_id=self.chunks[i].doc_id,
                title=self.chunks[i].title,
                index=self.chunks[i].index,
                score=round(s, 6),
                text=self.chunks[i].text,
            )
            for s, i in scored[:k]
        ]


def build_index(kind: str, chunks: Iterable[Chunk]) -> Retriever:
    chunks = list(chunks)
    if kind == "bm25":
        return BM25Index(chunks)
    if kind == "tfidf":
        return TfidfIndex(chunks)
    raise ValueError(f"unknown retriever: {kind}")


def default_corpus_dir() -> Path:
    """corpus/ next to the package, so the repo runs from any working directory."""
    return Path(__file__).resolve().parent.parent / "corpus"


def load_default_index(kind: str = "bm25") -> Retriever:
    return build_index(kind, load_corpus(default_corpus_dir()))
