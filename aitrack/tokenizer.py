"""Step 3 - Transformers, the part that runs without a model download.

A transformer never reads text. It reads a sequence of integer token ids, and
the tokenizer is the component that turns text into those ids. Every modern
LLM ships one: BPE (GPT, Llama), WordPiece (BERT) or SentencePiece.

This module trains a real byte-pair-encoding vocabulary on the sample corpus
and uses it to encode text. That is the same merge algorithm real tokenizers
run, scaled down: no pretrained vocabulary, no special tokens, no byte-level
fallback, no model weights.

Not built here, on purpose: attention, embeddings, weights, model loading.
Step 3 is demonstrated for tokenization only; everything above the token ids is
documented in docs/TRACK_MAP.md.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

END = "</w>"

_WORD_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]", re.IGNORECASE)
_SPACE_FIX_RE = re.compile(r"\s+([,.;:!?%)\]])")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, the cheapest form of text cleaning."""
    return " ".join(text.lower().split())


def pre_tokenize(text: str) -> list[str]:
    """Split text into words and single punctuation marks.

    Real tokenizers do this before BPE so that merges never cross a word
    boundary. Punctuation becomes its own symbol, which keeps the vocabulary
    small.
    """
    return _WORD_RE.findall(normalize(text))


def _symbols(word: str) -> tuple[str, ...]:
    return tuple(word) + (END,)


def _merge(symbols: Sequence[str], pair: tuple[str, str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            out.append(pair[0] + pair[1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


@dataclass
class BPETokenizer:
    """A byte-pair-encoding vocabulary learned from text."""

    merges: list[tuple[str, str]] = field(default_factory=list)
    _merge_rank: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._merge_rank = {pair: i for i, pair in enumerate(self.merges)}

    @classmethod
    def train(cls, texts: Iterable[str], num_merges: int = 300) -> "BPETokenizer":
        """Learn merges by repeatedly joining the most frequent adjacent pair."""
        counts: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for word in pre_tokenize(normalize(text)):
                counts[_symbols(word)] += 1

        merges: list[tuple[str, str]] = []
        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for symbols, freq in counts.items():
                for a, b in zip(symbols, symbols[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            # Most frequent pair wins; ties break on the pair itself so training
            # is deterministic across runs and machines.
            best = max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]
            if pair_counts[best] < 2:
                break
            merges.append(best)
            counts = Counter({tuple(_merge(symbols, best)): freq for symbols, freq in counts.items()})
        return cls(merges=merges)

    @property
    def vocab_size(self) -> int:
        return len(self.merges)

    def encode_word(self, word: str) -> list[str]:
        symbols = _symbols(normalize(word))
        if not symbols:
            return []
        # Applying merges in learned order is what makes encoding deterministic.
        for pair in self.merges:
            if pair[0] in symbols:
                symbols = _merge(symbols, pair)
        return list(symbols)

    def encode(self, text: str) -> list[str]:
        tokens: list[str] = []
        for word in pre_tokenize(normalize(text)):
            tokens.extend(self.encode_word(word))
        return tokens

    def decode(self, tokens: Sequence[str]) -> str:
        joined = "".join(tokens).replace(END, " ")
        return _SPACE_FIX_RE.sub(r"\1", joined).strip()


def compression_report(tokenizer: BPETokenizer, text: str) -> dict[str, float]:
    """Characters per token: the number people quote when comparing tokenizers."""
    tokens = tokenizer.encode(text)
    chars = len(normalize(text))
    return {
        "characters": float(chars),
        "tokens": float(len(tokens)),
        "characters_per_token": round(chars / max(len(tokens), 1), 3),
    }
