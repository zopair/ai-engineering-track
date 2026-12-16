"""Step 8 - signed receipts: a tamper-evident record of every agent step.

An agent that acts on its own needs a record a human can audit afterwards. The
format here is a hash chain with an HMAC signature per entry:

    digest_n    = sha256(prev_hash || canonical_json(seq, kind, payload))
    signature_n = HMAC-SHA256(key, digest_n)

Editing any entry breaks its digest, so every later link fails too, and the
signature cannot be recomputed without the key. `verify()` reports the first
entry that fails and why.

What this proves and what it does not: with a shared symmetric key the log is
tamper-evident to anyone who trusts the key holder. It is not third-party
verifiable, because a verifier needs the same key. Upgrading to Ed25519
signatures with a published public key is the documented next step; it is not
built here because it needs a crypto dependency, and the project rules exclude
unvetted dependencies for a demo.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

GENESIS = "0" * 64


def canonical_json(obj: Any) -> bytes:
    """Stable bytes for hashing: sorted keys, no extra whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def new_key() -> bytes:
    return os.urandom(32)


def load_or_create_key(path: str | Path) -> bytes:
    """Local key file, mode 0600. Never committed: .gitignore excludes .keys/."""
    file = Path(path)
    if file.exists():
        return bytes.fromhex(file.read_text().strip())
    file.parent.mkdir(parents=True, exist_ok=True)
    key = new_key()
    file.write_text(key.hex())
    os.chmod(file, 0o600)
    return key


@dataclass(frozen=True)
class Receipt:
    seq: int
    kind: str
    payload: dict[str, Any]
    prev_hash: str
    digest: str
    signature: str
    ts: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "digest": self.digest,
            "signature": self.signature,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Receipt":
        return cls(
            seq=int(data["seq"]),
            kind=str(data["kind"]),
            payload=dict(data["payload"]),
            prev_hash=str(data["prev_hash"]),
            digest=str(data["digest"]),
            signature=str(data["signature"]),
            ts=float(data["ts"]),
        )


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    checked: int
    bad_seq: int | None = None
    reason: str = ""

    def summary(self) -> str:
        if self.ok:
            return f"{self.checked} receipts verified"
        return f"receipt {self.bad_seq} failed: {self.reason}"


class ReceiptLog:
    """Append-only signed log for one agent run."""

    def __init__(self, key: bytes, clock=time.time) -> None:
        if not key:
            raise ValueError("ReceiptLog needs a signing key")
        self._key = key
        self._clock = clock
        self._receipts: list[Receipt] = []

    def __len__(self) -> int:
        return len(self._receipts)

    @property
    def receipts(self) -> list[Receipt]:
        return list(self._receipts)

    def _digest(self, prev_hash: str, seq: int, kind: str, payload: dict[str, Any]) -> str:
        material = prev_hash.encode() + canonical_json({"seq": seq, "kind": kind, "payload": payload})
        return hashlib.sha256(material).hexdigest()

    def append(self, kind: str, payload: dict[str, Any]) -> Receipt:
        prev = self._receipts[-1].digest if self._receipts else GENESIS
        seq = len(self._receipts)
        digest = self._digest(prev, seq, kind, payload)
        signature = hmac.new(self._key, digest.encode(), hashlib.sha256).hexdigest()
        receipt = Receipt(seq=seq, kind=kind, payload=payload, prev_hash=prev, digest=digest,
                          signature=signature, ts=round(self._clock(), 6))
        self._receipts.append(receipt)
        return receipt

    def as_dict(self) -> dict[str, Any]:
        return {"version": 1, "algorithm": "sha256-hmac-chain", "receipts": [r.as_dict() for r in self._receipts]}

    def verify(self) -> VerifyResult:
        return verify_chain(self._receipts, self._key)


def verify_chain(receipts: Sequence[Receipt], key: bytes) -> VerifyResult:
    """Recompute the whole chain. First failure wins."""
    prev = GENESIS
    for position, receipt in enumerate(receipts):
        if receipt.seq != position:
            return VerifyResult(False, position, receipt.seq, "sequence gap")
        if receipt.prev_hash != prev:
            return VerifyResult(False, position, receipt.seq, "prev_hash mismatch")
        expected = hashlib.sha256(
            prev.encode() + canonical_json({"seq": receipt.seq, "kind": receipt.kind, "payload": receipt.payload})
        ).hexdigest()
        if not hmac.compare_digest(expected, receipt.digest):
            return VerifyResult(False, position, receipt.seq, "payload digest mismatch")
        expected_sig = hmac.new(key, expected.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, receipt.signature):
            return VerifyResult(False, position, receipt.seq, "signature mismatch")
        prev = receipt.digest
    return VerifyResult(True, len(receipts))
