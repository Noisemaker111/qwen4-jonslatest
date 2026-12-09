#!/usr/bin/env python3
"""A live reply against a long prompt that arrives while it writes, straight on `strata-poly --serve` (no gateway).

Chat 0 (BGEN slot 0) writes; once it has shown --lead tokens, chat 1 (BGEN slot 1) sends a --depth-token prompt.
Reported per arm: chat 0's worst gap between two tokens while chat 1's prompt is read (from its send to its first
token, and to the end), chat 1's time to first token and read speed, both chats' tok/s, and both chats' greedy text
hashes, so arms of two builds or two settings compare text as well as time (`same_text`).  Arms run interleaved,
each in a fresh engine with a scratch copy of latest's expert profile, under the GPU lock and guard.

    python bench/stagger_probe.py --arm base=<exe> --arm new=<exe> --repeat 2
    python bench/stagger_probe.py --arm on=<exe> --arm off=<exe> --arm-env off=STRATA_STEPS_IN_READ=0 --pinned
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))

from ab_unified_poly import CUDA_BIN, DEFAULT_EPROF, DEFAULT_MODEL  # noqa: E402
from engine_proc import Peaks, require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
from poly_bench import build_strata_cmd, make_prompt_tokens  # noqa: E402
from scratch_profile import scratch_eprof  # noqa: E402
import latest_engine  # noqa: E402

# placement that repeats run to run, so two arms' greedy texts compare (as poly_bench --pinned)
PINNED_ARGS = ["--expert-swaps", "0", "--cpu-share", "0"]
PINNED_ENV = {"STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28"}
OUT_DIR = ROOT / "bench" / "logs" / "stagger_probe"


def sha12(ids: list[int]) -> str | None:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12] if ids else None


def drive(proc: subprocess.Popen, lead_ids: list[int], long_ids: list[int], lead_after: int, max_new: int) -> dict:
    """Chat 0 writes; after lead_after of its tokens chat 1's long prompt is sent.  Times every token."""
    t_send0 = perf_counter()
    proc.stdin.write(f"BGEN 0 {max_new} temperature=0 " + ",".join(map(str, lead_ids)) + "\n")
    proc.stdin.flush()
    toks: list[list[int]] = [[], []]
    times: list[list[float]] = [[], []]
    admitting, sent1, done = 0, None, [None, None]
    for line in proc.stdout:
        p = line.split()
        if not p:
            continue
        now = perf_counter()
        if p[0] == "T" and admitting < 2:
            toks[admitting].append(int(p[1]))
            times[admitting].append(now)
        elif p[0] == "BADM":
            b = int(p[1])
            admitting = b + 1
            if p[2] != "1":
                done[b] = now
        elif p[0] == "BT":
            b = int(p[1])
            toks[b].append(int(p[2]))
            times[b].append(now)
        elif p[0] == "BDONE":
            done[int(p[1])] = now
        elif p[0] == "ERR":
            raise RuntimeError(line.strip())
        if sent1 is None and len(times[0]) >= lead_after:
            proc.stdin.write(f"BGEN 1 {max_new} temperature=0 " + ",".join(map(str, long_ids)) + "\n")
            proc.stdin.flush()
            sent1 = perf_counter()
        if sent1 is not None and all(d is not None for d in done):
            break
    if sent1 is None or not all(d is not None for d in done):
        raise RuntimeError("engine output ended before both chats finished")
    first1 = times[1][0] if times[1] else None

    def worst_gap(t_from: float, t_to: float) -> float:
        ts = [t_from] + [t for t in times[0] if t_from < t <= t_to]
        if done[0] is not None and done[0] < t_to:
            t_to = done[0]
        ts.append(t_to if t_to > ts[-1] else ts[-1])
        return max(b - a for a, b in zip(ts, ts[1:]))

    end = max(d for d in done if d is not None)
    lead_ts = [sent1] + [t for t in times[0] if t > sent1]
    long_gaps = [[round(a - sent1, 3), round(b - a, 3)] for a, b in zip(lead_ts, lead_ts[1:]) if b - a > 0.2]
    during = [t for t in times[0] if sent1 < t <= (first1 or end)]
    rate = lambda ts: (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None  # noqa: E731
    return {
        "lead_gap_while_reading_s": round(worst_gap(sent1, first1 or end), 3),
        "lead_gap_to_end_s": round(worst_gap(sent1, end), 3),
        "lead_tokens_while_reading": len(during),
        "second_ttft_s": round(first1 - sent1, 3) if first1 else None,
        "second_prompt_tps": round(len(long_ids) / (first1 - sent1), 1) if first1 else None,
        "lead_ttft_s": round(times[0][0] - t_send0, 3) if times[0] else None,
        "lead_tok_s": round(rate(times[0]), 2) if rate(times[0]) else None,
        "second_tok_s": round(rate(times[1]), 2) if rate(times[1]) else None,
        "wall_s": round(end - t_send0, 3),
        "total_tok_s": round((len(toks[0]) + len(toks[1])) / (end - t_send0), 2),
        "lead_sha12": sha12(toks[0]), "second_sha12": sha12(toks[1]),
        "lead_tokens": len(toks[0]), "second_tokens": len(toks[1]),
        "lead_gaps_over_200ms": long_gaps,   # [seconds after chat 1 was sent, gap]
        "lead_alone_tokens": sum(1 for t in times[0] if first1 is None or t < first1),
        "lead_ids": toks[0], "second_ids": toks[1],
    }


def run_arm(name: str, exe: Path, env_extra: dict, extra_args: list[str], lead_ids, long_ids, args) -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{CUDA_BIN};{env.get('PATH', '')}"
    env.update(latest_engine.env())
    if args.pinned:
        env.update(PINNED_ENV)
    if args.gpu_experts is not None:
        env["STRATA_GPU_EXPERTS"] = str(args.gpu_experts)
    env.update(env_extra)
    eprof = scratch_eprof(Path(args.eprof).resolve())
    cmd = build_strata_cmd(exe, Path(args.model).resolve(), eprof,
                           extra_args + (PINNED_ARGS if args.pinned else []), batch=3)
    log = tempfile.NamedTemporaryFile(prefix=f"stagger_{name}_", suffix=".log", delete=False, mode="w+",
                                      encoding="utf-8")
    require_rtx3070("stagger_probe")
    t0 = perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                            encoding="utf-8", errors="replace", bufsize=1, env=env)
    dog = Peaks(proc)
    try:
        for line in proc.stdout:
            if line.startswith("READY "):
                break
        else:
            raise RuntimeError(f"{name}: exited before READY (rc={proc.poll()}, log={log.name})")
        ready = perf_counter() - t0
        r = drive(proc, lead_ids, long_ids, args.lead, args.max_new)
    except (OSError, RuntimeError) as e:
        if dog.reason:
            raise RuntimeError(f"the GPU guard stopped {name}: {dog.reason}") from e
        raise RuntimeError(f"{name}: {e} (log={log.name})") from e
    finally:
        dog.stop()
        stop_server(proc)
        log.close()
    return {"arm": name, "ready_s": round(ready, 3), **r, "log": log.name}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/strata-poly.exe (repeatable)")
    ap.add_argument("--arm-env", action="append", default=[], help="name=KEY=VAL for one arm (repeatable)")
    ap.add_argument("--arm-extra", action="append", default=[], help="name=--flag value for one arm (repeatable)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--eprof", default=str(DEFAULT_EPROF))
    ap.add_argument("--lead-tokens", type=int, default=2048, help="chat 0's prompt length")
    ap.add_argument("--depth", type=int, default=16384, help="chat 1's prompt length")
    ap.add_argument("--lead", type=int, default=24, help="chat 0's tokens before chat 1 is sent")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--pinned", action="store_true", help="placement that repeats: same greedy text across arms")
    ap.add_argument("--gpu-experts", type=int, default=None,
                    help="STRATA_GPU_EXPERTS=N for every arm: a cache that no read shrinks (with --pinned, for parity)")
    ap.add_argument("--owner", default="stagger_probe")
    args = ap.parse_args()

    arms = [(a.split("=", 1)[0], Path(a.split("=", 1)[1]).resolve()) for a in args.arm]
    arm_env: dict[str, dict] = {}
    for e in args.arm_env:
        n, kv = e.split("=", 1)
        k, v = kv.split("=", 1)
        arm_env.setdefault(n, {})[k] = v
    arm_extra: dict[str, list[str]] = {}
    for e in args.arm_extra:
        n, flags = e.split("=", 1)
        arm_extra.setdefault(n, []).extend(flags.split())
    model = Path(args.model).resolve()
    lead_ids = make_prompt_tokens(model, args.lead_tokens, variant=0)
    long_ids = make_prompt_tokens(model, args.depth, variant=1)
    runs = []
    with rtx3070_lease(args.owner):
        for rep in range(args.repeat):
            for name, exe in arms:
                r = run_arm(name, exe, arm_env.get(name, {}), arm_extra.get(name, []), lead_ids, long_ids, args)
                r["rep"] = rep
                runs.append(r)
                print(json.dumps({k: v for k, v in r.items() if k not in ("log", "lead_ids", "second_ids")}),
                      flush=True)
    texts = {(r["lead_sha12"], r["second_sha12"]) for r in runs}
    # Chat 0's text depends on when chat 1 joins its steps (a step of two rows sums as two, not as one), which is
    # timing, so where the whole texts differ the part every arm wrote alone is compared: chat 0's tokens before
    # chat 1's first in every run, and chat 1's whole text.
    alone = min(r["lead_alone_tokens"] for r in runs)
    same_alone = len({tuple(r["lead_ids"][:alone]) for r in runs}) == 1
    same_second = len({r["second_sha12"] for r in runs}) == 1
    out = {"depth": len(long_ids), "lead_prompt": len(lead_ids), "lead_after": args.lead, "max_new": args.max_new,
           "pinned": args.pinned, "arms": {n: str(e) for n, e in arms}, "arm_env": arm_env, "arm_extra": arm_extra,
           "same_text": len(texts) == 1, "lead_alone_compared": alone, "same_lead_alone": same_alone,
           "same_second": same_second, "runs": runs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("same_text", "lead_alone_compared", "same_lead_alone", "same_second")}
                     | {"saved": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
