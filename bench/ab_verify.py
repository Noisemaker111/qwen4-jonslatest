"""Deterministic A/B output equality verifier for decode & speculative benchmarks.

Prevents non-comparable throughput comparisons (e.g., mistaking easier/shorter
generated text or divergent sampling for a real engine speedup).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ABComparison:
    comparable: bool
    exact_match: bool
    base_tokens: int
    cand_tokens: int
    first_diff_index: int | None
    base_sha256: str
    cand_sha256: str
    reason: str


def verify_identical_output(
    base_text: str,
    cand_text: str,
    *,
    base_tokens: int | None = None,
    cand_tokens: int | None = None,
    forced_tokens: bool = False,
) -> ABComparison:
    """Verify two decode runs produced bit-identical text (or used forced token replay)."""
    b_hash = hashlib.sha256(base_text.encode("utf-8", errors="replace")).hexdigest()[:16]
    c_hash = hashlib.sha256(cand_text.encode("utf-8", errors="replace")).hexdigest()[:16]
    b_tok = int(base_tokens) if base_tokens is not None else len(base_text.split())
    c_tok = int(cand_tokens) if cand_tokens is not None else len(cand_text.split())

    if base_text == cand_text:
        return ABComparison(
            comparable=True,
            exact_match=True,
            base_tokens=b_tok,
            cand_tokens=c_tok,
            first_diff_index=None,
            base_sha256=b_hash,
            cand_sha256=c_hash,
            reason="bit-identical output",
        )

    first_diff = 0
    for i, (ca, cb) in enumerate(zip(base_text, cand_text)):
        if ca != cb:
            first_diff = i
            break
    else:
        first_diff = min(len(base_text), len(cand_text))

    if forced_tokens and b_tok == c_tok:
        return ABComparison(
            comparable=True,
            exact_match=False,
            base_tokens=b_tok,
            cand_tokens=c_tok,
            first_diff_index=first_diff,
            base_sha256=b_hash,
            cand_sha256=c_hash,
            reason="forced-token replay with matching token count",
        )

    return ABComparison(
        comparable=False,
        exact_match=False,
        base_tokens=b_tok,
        cand_tokens=c_tok,
        first_diff_index=first_diff,
        base_sha256=b_hash,
        cand_sha256=c_hash,
        reason=(
            f"NON-COMPARABLE A/B: output diverged at char {first_diff} "
            f"(base={b_tok} tok [{b_hash}] vs cand={c_tok} tok [{c_hash}]); "
            "use forced-token replay or deterministic greedy decode before claiming speedup"
        ),
    )
