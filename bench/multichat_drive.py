"""N concurrent chats against one `strata-poly --serve` process (its --batch slots), timed per token.

No Windows or GPU-lock imports: tools/poly_bench.py (--chats, on the 3070 inside `compute run --need rtx3070`) and
colab/poly_multichat_check.py (cloud correctness) both drive the engine through this.

Protocol (engine/src/poly/main.cpp): `GEN n temperature=0 ids` answers alone (T lines, DONE).  `BGEN slot n
temperature=0 ids` reads the prompt, prints its first token as `T`, then `DONE ...` and `BADM slot 1`; the answer goes
on in the slot with the others, one `BT slot tok` a token, `BDONE slot n reason ms` at its end.  All BGENs are sent at
once, as chats arriving together; the engine admits them in order and steps the admitted ones between prompt pieces.
"""
from __future__ import annotations

import statistics
import subprocess
from time import perf_counter
from typing import Callable


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def solo(proc: subprocess.Popen, ids: list[int], max_new: int) -> dict:
    """One answer alone (GEN): the tokens, time to first token, decode tok/s after it."""
    t0 = perf_counter()
    proc.stdin.write(f"GEN {max_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    toks: list[int] = []
    times: list[float] = []
    for line in proc.stdout:
        p = line.split()
        if not p:
            continue
        if p[0] == "T":
            toks.append(int(p[1]))
            times.append(perf_counter())
        elif p[0] == "ERR":
            raise RuntimeError(line.strip())
        elif p[0] == "DONE":
            break
    ttft = times[0] - t0 if times else None
    dec = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else None
    return {"ids": toks, "ttft_s": round(ttft, 3) if ttft else None, "decode_tps": round(dec, 2) if dec else None,
            "prompt_tps": round(len(ids) / ttft, 1) if ttft else None}


def chats(proc: subprocess.Popen, prompts: list[list[int]], max_new: int,
          sample: Callable[[], dict] | None = None, stagger_tokens: int = 0) -> dict:
    """len(prompts) chats at once in slots 0..N-1.  Returns per-chat tokens and tok/s, the total tok/s while all of
    them wrote, p50/p95 gaps between a chat's tokens, and `sample()`'s readings (VRAM, RAM) at the start and end of
    that window.  stagger_tokens > 0: chat b is sent only once chat b-1 has written that many tokens (chats that
    arrive while the others write, as a gateway sees them), else all at once."""
    n = len(prompts)
    t_sent = perf_counter()

    def send(b: int) -> None:
        proc.stdin.write(f"BGEN {b} {max_new} temperature=0 " + ",".join(map(str, prompts[b])) + "\n")
        proc.stdin.flush()

    sent = n if stagger_tokens <= 0 else 1
    for b in range(sent):
        send(b)
    toks: list[list[int]] = [[] for _ in range(n)]
    times: list[list[float]] = [[] for _ in range(n)]
    admitted: list[float | None] = [None] * n
    done: list[float | None] = [None] * n
    reasons: list[str | None] = [None] * n
    admitting = 0                 # the BGEN whose T / BADM lines come next (the engine admits in order)
    readings: dict = {}
    for line in proc.stdout:
        p = line.split()
        if not p:
            continue
        now = perf_counter()
        if p[0] == "T" and admitting < n:
            toks[admitting].append(int(p[1]))
            times[admitting].append(now)
        elif p[0] == "BADM":
            b = int(p[1])
            admitted[b] = now
            admitting = b + 1
            if p[2] != "1":       # the answer ended with its first token
                done[b] = now
                reasons[b] = "first"
            if all(a is not None for a in admitted) and sample:
                readings["start"] = sample()
        elif p[0] == "BT":
            b = int(p[1])
            toks[b].append(int(p[2]))
            times[b].append(now)
        elif p[0] == "BDONE":
            b = int(p[1])
            done[b] = now
            reasons[b] = p[3] if len(p) > 3 else None
            if sample and "end" not in readings:
                readings["end"] = sample()
        elif p[0] == "ERR":
            raise RuntimeError(line.strip())
        # the next staggered chat once the last one sent has written enough (or already ended)
        while sent < n and (len(toks[sent - 1]) >= stagger_tokens or done[sent - 1] is not None):
            send(sent)
            sent += 1
        if all(d is not None for d in done):
            break
    if not all(d is not None for d in done):  # stdout closed: the engine went (the caller says who stopped it)
        raise RuntimeError(f"engine output ended with chats unfinished: {done.count(None)} of {n}")
    # the window in which every chat wrote: from the last admission to the first end
    w0 = max(a for a in admitted if a is not None)
    w1 = min(d for d in done if d is not None)
    in_window = sum(1 for ts in times for t in ts if w0 < t <= w1)
    gaps = [b - a for ts in times for a, b in zip(ts, ts[1:]) if w0 < a and b <= w1]
    per_chat = []
    for b in range(n):
        ts = [t for t in times[b] if admitted[b] is not None and t > admitted[b]]
        tps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None
        per_chat.append({"slot": b, "tokens": len(toks[b]), "tok_s": round(tps, 2) if tps else None,
                         "ttft_s": round(times[b][0] - t_sent, 3) if times[b] else None, "end": reasons[b],
                         "ids": toks[b]})
    window = w1 - w0
    # From the sends to the last end, every token: what the window leaves out (the reads, and whatever a build does
    # around an admission) counts here, so builds that move work in or out of the window compare on this.
    wall = max(done) - t_sent
    return {
        "chats": n,
        "total_tok_s": round(in_window / window, 2) if window > 0 else None,
        "window_s": round(window, 3),
        "wall_s": round(wall, 3),
        "e2e_tok_s": round(sum(len(ts) for ts in toks) / wall, 2) if wall > 0 else None,
        "per_chat_tok_s": [c["tok_s"] for c in per_chat],
        "per_chat_median_tok_s": statistics.median([c["tok_s"] for c in per_chat if c["tok_s"]]) if any(
            c["tok_s"] for c in per_chat) else None,
        "itl_p50_ms": round(1e3 * _pct(gaps, 0.5), 2) if gaps else None,
        "itl_p95_ms": round(1e3 * _pct(gaps, 0.95), 2) if gaps else None,
        "readings": readings,
        "per_chat": per_chat,
    }


def same_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n
