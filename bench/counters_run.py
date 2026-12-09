"""Run strata-poly with the work counters on fixed prompts, the same way on the 3070 and on a cloud GPU.

  python bench/counters_run.py --bin <strata-poly> --model <shard1.gguf> --eprof <obl-iq4.eprof> \
      --prompts bench/logs/branch_check/prompt_long.txt:128 bench/logs/branch_check/prompt_short.txt:256 \
      --arm on --arm off [--pool-mib 6000] [--gpu-experts N] [--no-lock] --out bench/logs/hw_counters/<name>.json

Every arm is a fresh `--serve` process with latest's args (tools/qwen4-gateway/polystrata-obliterated-iq4.json),
pinned placement (--expert-swaps 0 --cpu-share 0, fixed draft table), a fresh copy of the expert profile, the VRAM
pool capped to --pool-mib (reserve = free - pool, so a 24 GB card caches what the 3070 does) and, with --gpu-experts,
exactly N experts in VRAM (STRATA_GPU_EXPERTS).  Arms: `on` = STRATA_COUNTERS=1, `off` = without; the tokens of the
two must match bit for bit (the counters change nothing).  Writes tokens, the engine's own timings, its counter lines
and the cached expert set's fingerprint per prompt.  On this PC it runs inside `compute run --need rtx3070`; --no-lock on
a cloud VM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))
import hw_predict  # noqa: E402
import latest_engine  # noqa: E402

CFG = ROOT / "tools/qwen4-gateway/polystrata-obliterated-iq4.json"
LATEST_ENV = {**latest_engine.env(), "STRATA_LOAD_PROFILE": "1"}
PINNED_ARGS = ["--expert-swaps", "0", "--cpu-share", "0"]
PINNED_ENV = {"STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28"}
SERVE = re.compile(r"strata serve:.*?prompt\s+(\d+)\s+tokens.*?read\s+in\s+([\d.]+)\s*ms.*?(\d+)\s+generated\s+in\s+"
                   r"([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)(?:,\s*drafts accepted\s+(\d+)\s+of\s+(\d+))?")
CACHE_SET = re.compile(r"cache set (\d+) experts fnv ([0-9a-f]+)")


def gpu_mib() -> tuple[int, int]:
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return int(q[0]), int(q[1])


def latest_args(model: Path, cfg_path: Path) -> list[str]:
    args, out, i = json.loads(cfg_path.read_text(encoding="utf-8"))["args"], [], 0
    while i < len(args):
        a = args[i]
        if a == "--model":
            out += [a, str(model)]
            i += 2
        elif a in ("--expert-profile", "--vram-reserve-mib"):
            i += 2
        elif a == "--threads":
            out += [a, str(min(12, os.cpu_count() or 12))]
            i += 2
        else:
            out.append(a)
            i += 1
    return out


def run_arm(a: argparse.Namespace, name: str, prompts: list[tuple[str, str, int]], workdir: Path) -> dict:
    """One process per prompt (two long prompts in one process map more of the model than the RAM guard allows on
    this PC); each prompt is that process's first request.  The arm keeps the first process's load counts."""
    res: dict = {"arm": name, "prompts": {}, "counters": [], "procs": []}
    for i, pr in enumerate(prompts):
        r = run_proc(a, name, [pr], workdir, f"{name}{i}")
        res["procs"].append({k: r.get(k) for k in ("reserve_mib", "free_mib_before", "expert_slots", "ready_s",
                                                    "expert_set", "error", "guard_abort", "log_tail")})
        res["prompts"].update(r["prompts"])
        res["counters"] += r["counters"]
        for k in ("reserve_mib", "free_mib_before", "expert_slots", "ready_s", "expert_set"):
            res.setdefault(k, r.get(k))
        for k in ("error", "guard_abort"):
            if r.get(k):
                res[k] = r[k]
    return res


def run_proc(a: argparse.Namespace, name: str, prompts: list[tuple[str, str, int]], workdir: Path, tag: str) -> dict:
    """One engine process: READY (the load's counts), then each prompt in order."""
    prof = workdir / f"{tag}.eprof"
    shutil.copyfile(a.eprof, prof)
    free, _ = gpu_mib()
    reserve = max(640, free - a.pool_mib) if a.pool_mib else 640
    cmd = [str(a.bin)] + latest_args(a.model, a.cfg) + PINNED_ARGS + list(a.extra) + [
        "--vram-reserve-mib", str(reserve), "--expert-profile", str(prof)]
    env = {**os.environ, **LATEST_ENV, **PINNED_ENV}
    if a.cuda_bin:
        env["PATH"] = f"{a.cuda_bin}{os.pathsep}{env.get('PATH', '')}"
    if a.gpu_experts is not None:
        env["STRATA_GPU_EXPERTS"] = str(a.gpu_experts)
    if name == "on":
        env["STRATA_COUNTERS"] = "1"
    else:
        env.pop("STRATA_COUNTERS", None)
    log = workdir / f"{tag}.log"
    res: dict = {"arm": name, "reserve_mib": reserve, "free_mib_before": free, "prompts": {}}
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, env=env,
                             bufsize=1, encoding="utf-8", errors="replace")
        dog = None
        if not a.no_lock:
            from engine_proc import Peaks
            dog = Peaks(p)
        try:
            for line in p.stdout:
                if line.startswith("INFO "):
                    m = re.search(r"expert_slots=(\d+)", line)
                    res["expert_slots"] = int(m.group(1)) if m else None
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError(f"exited before READY rc={p.poll()}")
            res["ready_s"] = round(time.perf_counter() - t0, 3)
            for pname, ids_text, max_new in prompts:
                r: dict = {"max_new": max_new}
                ids: list[int] = []
                t1 = time.perf_counter()
                p.stdin.write(f"GEN {max_new} temperature=0 {ids_text}\n")
                p.stdin.flush()
                for line in p.stdout:
                    parts = line.split()
                    if not parts:
                        continue
                    if parts[0] == "T":
                        if not ids:
                            r["ttft_s"] = round(time.perf_counter() - t1, 3)
                        ids.append(int(parts[1]))
                    elif parts[0] == "ERR":
                        raise RuntimeError(line.strip())
                    elif parts[0] == "DONE":
                        break
                r["gen_wall_s"] = round(time.perf_counter() - t1, 3)
                r["ids"] = ids
                r["ids_sha12"] = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12]
                res["prompts"][pname] = r
        except Exception as e:  # noqa: BLE001 - the arm's failure is a result
            res["error"] = str(e)
        finally:
            if dog is not None:
                dog.stop()
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
            except Exception:  # noqa: BLE001
                pass
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            if dog is not None and dog.reason:
                res["guard_abort"] = dog.reason
    text = log.read_text(encoding="utf-8", errors="replace")
    serves = [{"prompt": int(m.group(1)), "prompt_ms": float(m.group(2)), "generated": int(m.group(3)),
               "decode_ms": float(m.group(4)), "decode_tok_s": float(m.group(5)),
               "drafts_accepted": int(m.group(6) or 0), "drafts_offered": int(m.group(7) or 0)}
              for m in SERVE.finditer(text)]
    events = hw_predict.parse_counters(text)
    reqs = [e for e in events if e.get("event") == "request"]
    for i, pname in enumerate(res["prompts"]):
        res["prompts"][pname]["serve"] = serves[i] if i < len(serves) else None
        res["prompts"][pname]["counters"] = reqs[i] if i < len(reqs) else None
    res["counters"] = events
    cs = CACHE_SET.search(text)
    res["expert_set"] = {"n": int(cs.group(1)), "fnv": cs.group(2)} if cs else None
    res["log_tail"] = text.splitlines()[-4:]
    print(f"[{tag}] ready {res.get('ready_s')} s, slots {res.get('expert_slots')}, set {res['expert_set']}, "
          + "; ".join(f"{k}: {v.get('serve')}" for k, v in res["prompts"].items()) + f" {res.get('error', '')}",
          file=sys.stderr, flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eprof", type=Path, required=True)
    ap.add_argument("--cfg", type=Path, default=CFG)
    ap.add_argument("--prompts", nargs="+", required=True, help="file:max_new (comma-separated token ids)")
    ap.add_argument("--arm", action="append", default=[], help="on | off (repeatable; default on, off)")
    ap.add_argument("--pool-mib", type=int, default=6000, help="VRAM pool cap (0: latest's --vram-reserve-mib 640)")
    ap.add_argument("--gpu-experts", type=int, default=None, help="STRATA_GPU_EXPERTS=N")
    ap.add_argument("--extra", nargs="*", default=[], help="more strata-poly args")
    ap.add_argument("--cuda-bin", default=None, help="prepended to PATH (Windows CUDA DLLs)")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    prompts = []
    for spec in a.prompts:
        f, n = spec.rsplit(":", 1)
        prompts.append((Path(f).stem.replace("prompt_", ""), Path(f).read_text().strip(), int(n)))
    arms = a.arm or ["on", "off"]
    out = {"bin": str(a.bin), "model": str(a.model), "pool_mib": a.pool_mib, "gpu_experts": a.gpu_experts,
           "host": platform.node(), "arms": {}}
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except OSError:
        out["gpu"] = None
    with tempfile.TemporaryDirectory(prefix="counters_run_") as d:
        work = Path(d)
        if a.no_lock:
            for arm in arms:
                out["arms"][arm] = run_arm(a, arm, prompts, work)
        else:
            from engine_proc import rtx3070_lease
            with rtx3070_lease("counters_run"):
                for arm in arms:
                    out["arms"][arm] = run_arm(a, arm, prompts, work)
    if "on" in out["arms"] and "off" in out["arms"]:
        out["bit_exact"] = {p: out["arms"]["on"]["prompts"][p].get("ids") == out["arms"]["off"]["prompts"][p].get("ids")
                            and bool(out["arms"]["on"]["prompts"][p].get("ids"))
                            for p in out["arms"]["on"]["prompts"]}
        print(f"bit-exact on vs off: {out['bit_exact']}", file=sys.stderr)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
