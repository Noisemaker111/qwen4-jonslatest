"""Decode-speed probe for strata-poly: one guarded process, the 14.8K xhigh fixture, greedy GEN turns, per-token
wall-clock timestamps and token-id hashes for bit-exact parity between binaries.

  python bench/decode_probe.py --binary <strata-poly.exe> --tag base [--max-new 512] [--turns 2] [--cupti]
         [--env K=V ...] [--arg-set latest|solo] [--extra "--window 6"]

Writes bench/logs/decode_probe/<tag>-<time>.json (and .log, and .cupti/.cupti.names with --cupti).
Runs on the 3070 only inside `compute run --need rtx3070` (bench/engine_proc.py), which yields to a game or a hot card.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
from engine_proc import Peaks, require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
from scratch_profile import with_scratch_eprof  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402

LOGS = ROOT / "bench/logs"
OUT = LOGS / "decode_probe"
CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
CUPTI_DLL = ROOT / "bench/cupti/cupti_trace.dll"
LATEST_ENV = latest_engine.env()
TURN2_TEXT = ("<|im_end|>\n<|im_start|>user\n<tool_response>\n{\"path\": \"src/llama-adapter.cpp\", \"lines\": 412, "
              "\"status\": \"ok\"}\n</tool_response>\nNow list the three most important functions in that file and "
              "what each one does.<|im_end|>\n<|im_start|>assistant\n<think>\n")


def latest_cmd(binary: str, arg_set: str, extra: list[str] | None = None) -> list[str]:
    """Latest's exact launch (tools/latest_engine.py) on `binary` with a scratch profile; "solo" = the A/B harness's
    single-sequence settings (no --batch, no conversation cache); `extra` flags replace latest's value of the same flag."""
    cmd = latest_engine.command(binary, solo=arg_set == "solo", extra=extra)
    return [cmd[0]] + with_scratch_eprof(cmd[1:])


def read_until_ready(proc, t0):
    for line in proc.stdout:
        if line.startswith("READY "):
            return round(perf_counter() - t0, 3)
        if line.startswith("FATAL") or line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("engine exited before READY")


def gen(proc, ids, max_new):
    started = perf_counter()
    proc.stdin.write(f"GEN {max_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    toks, stamps, pp = [], [], []
    for line in proc.stdout:
        f = line.split()
        if not f:
            continue
        if f[0] == "PP":
            pp.append((round(perf_counter() - started, 4), int(f[1])))
        elif f[0] == "T":
            stamps.append(perf_counter() - started)
            toks.append(int(f[1]))
        elif f[0] == "ERR" or f[0] == "FATAL":
            raise RuntimeError(line.strip())
        elif f[0] == "DONE":
            d = {
                "generated": int(f[1]), "prompt": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
                "finish": f[5], "drafts_accepted": int(f[6]), "drafts_offered": int(f[7]), "reused": int(f[8]),
                "vram_expert_hits": int(f[9]), "experts": int(f[10]),
            }
            d["vram_hit_pct"] = round(100.0 * d["vram_expert_hits"] / d["experts"], 1) if d["experts"] else None
            break
    else:
        raise RuntimeError("engine exited during generation")
    n = len(toks)
    first = stamps[0] if stamps else None
    # steady decode: from the 2nd token to the last (the first token comes with the prompt read)
    steady = (n - 1) / (stamps[-1] - stamps[0]) if n > 2 and stamps[-1] > stamps[0] else None
    gaps = sorted(stamps[i + 1] - stamps[i] for i in range(n - 1))
    return {
        **d,
        "start_perf_counter": started,
        "wall_s": round(perf_counter() - started, 4),
        "first_token_s": round(first, 4) if first is not None else None,
        "steady_tok_s": round(steady, 2) if steady else None,
        "engine_tok_s": round(d["generated"] / (d["decode_ms"] / 1000.0), 2) if d["decode_ms"] > 0 else None,
        "accept_pct": round(100.0 * d["drafts_accepted"] / d["drafts_offered"], 1) if d["drafts_offered"] else None,
        "tokens": toks,
        "token_sha12": hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest()[:12],
        "stamps_s": [round(s, 5) for s in stamps],
        "pp": pp[-3:],
        "gap_p50_ms": round(1000 * gaps[len(gaps) // 2], 2) if gaps else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--arg-set", choices=("latest", "solo"), default="latest")
    ap.add_argument("--extra", default="", help="extra engine flags, each replacing latest's value of that flag")
    ap.add_argument("--env", action="append", default=[], help="K=V on top of latest env")
    ap.add_argument("--cupti", action="store_true", help="record kernels/copies with bench/cupti/cupti_trace.dll")
    ap.add_argument("--cupti-runtime", action="store_true", help="also record runtime API calls (host waits)")
    ap.add_argument("--fixture", type=Path, default=LOGS / "obl-iq4-prefill-request.json")
    ap.add_argument("--check-recall", action="store_true",
                    help="Require a fresh full-length first turn with the fixture's exact three labels in order")
    a = ap.parse_args()
    # Windows CreateProcess does not find a relative path with forward slashes
    a.binary = str(Path(a.binary).resolve())

    fixture =json.loads(a.fixture.read_text(encoding="utf-8"))
    tokens = fixture["tokens"]
    cmd = latest_cmd(a.binary, a.arg_set, shlex.split(a.extra))
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(a.binary)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(LATEST_ENV)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"{a.tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    if a.cupti:
        env["CUDA_INJECTION64_PATH"] = str(CUPTI_DLL)
        env["CUPTI_TRACE_OUT"] = str(OUT / f"{stem}.cupti")
        if a.cupti_runtime:
            env["CUPTI_TRACE_RUNTIME"] = "1"
    require_rtx3070("decode_probe")
    logp = OUT / f"{stem}.log"
    rec = {"tag": a.tag, "binary": a.binary, "cmd": cmd, "env": {k: env[k] for k in LATEST_ENV} | dict(
        kv.split("=", 1) for kv in a.env), "cupti": a.cupti, "turns": []}
    t0 = perf_counter()
    rec["launch_perf_counter"] = t0
    with logp.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
                                text=True, encoding="utf-8", bufsize=1,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        wd = Peaks(proc)
        try:
            rec["ready_s"] = read_until_ready(proc, t0)
            ids = list(tokens)
            for turn in range(a.turns):
                if turn > 0:
                    sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
                    from strata_tokenizer import Tokenizer
                    tk = Tokenizer.from_gguf(cmd[cmd.index("--model") + 1])
                    ids = ids + rec["turns"][-1]["tokens"] + tk.encode(TURN2_TEXT)
                r = gen(proc, ids, a.max_new)
                r["turn"] = turn + 1
                rec["turns"].append(r)
                print(f"[{a.tag}] turn {turn + 1}: prompt {r['prompt']} reused {r['reused']} pp {r['prompt_ms']:.0f} ms, "
                      f"first {r['first_token_s']} s, {r['generated']} tok steady {r['steady_tok_s']} tok/s "
                      f"(engine {r['engine_tok_s']}), accept {r['accept_pct']}%, VRAM hits {r['vram_hit_pct']}%, "
                      f"sha {r['token_sha12']}", flush=True)
            proc.stdin.close()   # the engine ends on EOF: its CUPTI buffers are flushed at exit
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        except Exception as e:
            rec["error"] = wd.reason or str(e)
            print(f"[{a.tag}] ERROR {rec['error']}", flush=True)
        finally:
            wd.stop()
            rec["peak_temp_c"] = wd.peak_temp
            rec["peak_vram_mib"] = wd.peak_vram_mib
            rec["min_free_ram_gib"] = wd.min_free_ram_gib if wd.min_free_ram_gib != float("inf") else None
            rec["peak_rss_gib"] = round(wd.peak_rss_gib, 2) if wd.peak_rss_gib else None
            stop_server(proc)
    rec["log_tail"] = logp.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
    first = next(iter(rec["turns"]), {})
    if a.check_recall and first:
        from ctx256k import CODES
        sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
        from strata_tokenizer import Tokenizer
        tokenizer = Tokenizer.from_gguf(cmd[cmd.index("--model") + 1])
        answer = tokenizer.decode(first["tokens"]).split("</think>")[-1].removesuffix("<|im_end|>")
        expected = fixture.get("expected_labels", CODES)
        first["recall_ok"] = (first["prompt"] == len(tokens) and first["reused"] == 0 and
                              " ".join(answer.split()) == " ".join(expected))
        if not first["recall_ok"]:
            rec.setdefault("error", "full prompt count, cold prefill or exact label recall failed")
    if wd.reason:
        rec["error"] = wd.reason
    artifact = OUT / f"{stem}.json"
    artifact.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[{a.tag}] wrote {artifact}")
    if a.check_recall:
        sys.path.insert(0, str(ROOT / "tools"))
        from telemetry import push_run
        success = bool(first.get("recall_ok") and not rec.get("error"))
        push_run(dict(run_id=stem, ts_ms=int(time.time() * 1000), host="pc", kind="bench",
                      model_id=Path(cmd[cmd.index("--model") + 1]).name, stage="context-recall",
                      status="completed" if success else "failed", artifact_path=artifact.relative_to(ROOT).as_posix(),
                      decode_tps=first.get("engine_tok_s"), notes=rec.get("error") or f"Exact recall on {len(tokens)} tokens"))
        if not success:
            raise SystemExit(1)


if __name__ == "__main__":
    with rtx3070_lease(os.environ.get("GPU_LOCK_OWNER", "decode_probe")):
        main()
