"""Latest's long-context proofs and frontier evals on a Colab GPU (run by colab/job_latest_proof.sh).

  python3 latest_proof.py ctx  [--cases recall16k,recall256k,recall512k,multihop256k,multihop512k]
  python3 latest_proof.py eval [--benches gpqa,aime25,aime26,lcb] [--parallel 3] [--limit N]

ctx: one fresh `strata-poly --serve` per case with latest's exact args and env (latest_launch.json, VM paths) and the
VRAM the engine may take capped to the RTX 3070's (POOL_MIB, default 6300: reserve = free - POOL_MIB), so a fit here
is a fit on the 3070.  Records ready, prefill tok/s, first token, decode tok/s, the engine process's peak VRAM
(nvidia-smi per process, sampled every 0.25 s), its peak RSS (VmHWM) and the VM's lowest MemAvailable, and checks the
answer: the fixture's exact three labels, or every expected multi-hop fact.  Results: $LP/ctx_results.json.
eval: PolyStrata's own OpenAI server (terminal/serve/server.py, as the gateway runs it) on latest's config with the
whole card (quality does not depend on where experts sit), then bench/frontier_eval.py per benchmark.
Timings are L4 timings, never 3070 timings; the VRAM peak is the 3070-relevant number.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import latest_engine  # tools/latest_engine.py, staged next to this script

LP = Path(os.environ.get("LP", "/content/lp"))
# LP_MODEL: another build's shard 1 under the same engine and launch (colab/job_frontier_eval.sh: fast, smart, yardstick)
MODEL = Path(os.environ.get("LP_MODEL") or LP / "model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf")
EXE = LP / "bin/strata-poly"
TERMINAL = LP / "src/terminal"
POOL_MIB = int(os.environ.get("POOL_MIB", "6300"))
# latest's resolved launch, staged by colab/latest_proof_prep.py (tools/latest_engine.py: the gateway's exact args/env)
LATEST = latest_engine.load_record(LP / "latest_launch.json")
LATEST_ENV = {**LATEST["env"], "STRATA_LOAD_PROFILE": "1"}
# name: (fixture, max_new, --max-context)  the slot holds the prompt plus the answer's budget
CASES = {
    "recall16k": ("obl-iq4-16k-request.json", 256, 20480),   # smoke: build + flags + checker in minutes
    "recall256k": ("obl-iq4-256k-request.json", 256, 266240),
    "recall512k": ("obl-iq4-512k-request.json", 1024, 528384),
    "multihop256k": ("obl-iq4-256k-multihop-request.json", 8192, 270336 + 8192),
    "multihop512k": ("obl-iq4-512k-multihop-request.json", 8192, 524288 + 8192 + 64),
}
CODES = ("BLUE HERON 4471", "COPPER FINCH 5823", "SILVER OTTER 6914")


def log(msg):
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def gpu_free_used():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return int(q[0]), int(q[1])


def latest_args(max_context=None, reserve=None, batch=None):
    """Latest's args on the VM: its model and a fresh copy of its expert profile (the engine writes its uses back),
    this VM's cores, and this case's context / reserve / slots when given."""
    prof = LP / "run.eprof"
    shutil.copyfile(LP / "obl-iq4.eprof", prof)
    extra = ["--threads", str(min(12, os.cpu_count() or 12))]
    for flag, val in (("--max-context", max_context or None), ("--vram-reserve-mib", reserve), ("--batch", batch)):
        if val is not None:
            extra += [flag, str(val)]
    return latest_engine.shape(LATEST["args"], model=MODEL, expert_profile=prof, extra=extra)


class Sampler(threading.Thread):
    """Peak VRAM of one process (nvidia-smi per-process), its VmHWM, and the VM's lowest MemAvailable."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop, self.peak_vram, self.peak_card, self.min_avail_gib = pid, threading.Event(), 0, 0, 1e9
        self.hwm = None   # read while the process lives: /proc/<pid> is gone once it exits

    def run(self):
        while not self.stop.is_set():
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout
            for line in q.splitlines():
                p, m = (x.strip() for x in line.split(","))
                if p == str(self.pid):
                    self.peak_vram = max(self.peak_vram, int(m))
            self.peak_card = max(self.peak_card, gpu_free_used()[1])
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    self.min_avail_gib = min(self.min_avail_gib, int(line.split()[1]) / 2**20)
            try:
                for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        self.hwm = round(int(line.split()[1]) / 2**20, 2)
            except OSError:
                pass
            self.stop.wait(0.25)


def tokenizer():
    sys.path.insert(0, str(TERMINAL / "tools"))
    from strata_tokenizer import Tokenizer
    return Tokenizer.from_gguf(str(MODEL))


def run_case(name, tok):
    fixture, max_new, max_ctx = CASES[name]
    fx = json.loads((LP / fixture).read_text())
    ids = fx["tokens"]
    free, _ = gpu_free_used()
    reserve = max(640, free - POOL_MIB)
    cmd = [str(EXE)] + latest_args(max_ctx, reserve)
    r = {"case": name, "fixture": fixture, "prompt_tokens": len(ids), "max_new": max_new, "max_context": max_ctx,
         "pool_mib": POOL_MIB, "reserve_mib": reserve, "free_mib_before": free, "cmd": " ".join(cmd)}
    logp = LP / f"logs/ctx_{name}.log"
    t0 = time.perf_counter()
    with logp.open("w") as lf:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, bufsize=1,
                             env={**os.environ, **LATEST_ENV})
        s = Sampler(p.pid)
        s.start()
        try:
            for line in p.stdout:
                if line.startswith("READY"):
                    break
                if line.startswith(("FATAL", "ERR")):
                    raise RuntimeError(line.strip())
            else:
                raise RuntimeError(f"exited before READY rc={p.poll()}")
            r["ready_s"] = round(time.perf_counter() - t0, 2)
            t1 = time.perf_counter()
            p.stdin.write(f"GEN {max_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
            p.stdin.flush()
            toks, stamps, last_pp = [], [], 0
            for line in p.stdout:
                f = line.split()
                if not f:
                    continue
                if f[0] == "PP":
                    pp = int(f[1])
                    if pp - last_pp >= 65536:
                        log(f"{name}: read {pp} of {len(ids)} in {time.perf_counter() - t1:.0f} s")
                        last_pp = pp
                elif f[0] == "T":
                    stamps.append(time.perf_counter() - t1)
                    toks.append(int(f[1]))
                elif f[0] in ("ERR", "FATAL"):
                    raise RuntimeError(line.strip())
                elif f[0] == "DONE":
                    r.update(generated=int(f[1]), prompt=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]),
                             finish=f[5], drafts=[int(f[6]), int(f[7])], reused=int(f[8]))
                    break
            else:
                raise RuntimeError(f"engine exited during generation rc={p.poll()}")
            r["wall_s"] = round(time.perf_counter() - t1, 2)
            r["first_token_s"] = round(stamps[0], 2) if stamps else None
            r["prefill_tok_s"] = round(r["prompt"] / (r["prompt_ms"] / 1000), 1) if r.get("prompt_ms") else None
            r["decode_tok_s"] = round(r["generated"] / (r["decode_ms"] / 1000), 2) if r.get("decode_ms") else None
            if len(stamps) > 2:
                r["steady_tok_s"] = round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2)
            text = tok.decode(toks)
            answer = text.split("</think>")[-1].removesuffix("<|im_end|>").strip()
            r["answer"] = answer[-600:]
            r["thinking_tokens"] = len(toks)
            if "expected_facts" in fx:
                r["expected"] = fx["expected_facts"]
                r["facts_found"] = [x for x in fx["expected_facts"] if x.lower() in answer.lower()]
                r["ok"] = len(r["facts_found"]) == len(fx["expected_facts"]) and r["prompt"] == len(ids)
            else:
                r["expected"] = fx.get("expected_labels", list(CODES))
                r["ok"] = r["prompt"] == len(ids) and r["reused"] == 0 and " ".join(answer.split()) == " ".join(r["expected"])
            p.stdin.close()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        except Exception as e:  # the record keeps the failure and the log tail; the next case still runs
            r["error"] = str(e)
            r["ok"] = False
        finally:
            s.stop.set()
            s.join(2)
            if p.poll() is None:
                p.kill()
                p.wait()
    r["peak_vram_mib"] = s.peak_vram
    r["peak_rss_gib"] = s.hwm
    r["peak_card_used_mib"] = s.peak_card
    r["min_mem_available_gib"] = round(s.min_avail_gib, 2)
    r["fits_3070_6800mib"] = bool(s.peak_vram and s.peak_vram <= 6800 and r.get("ok"))
    text = logp.read_text(errors="replace")
    r["serve_line"] = (re.findall(r"strata serve:.*", text) or [None])[-1]
    r["log_tail"] = text.splitlines()[-25:]
    return r


def ctx(a):
    out = LP / "ctx_results.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    tok = tokenizer()
    for name in a.cases.split(","):
        log(f"case {name}")
        results[name] = run_case(name, tok)
        out.write_text(json.dumps(results, indent=1))
        log(json.dumps({k: v for k, v in results[name].items() if k not in ("cmd", "log_tail")}))


def eval_(a):
    cfg = dict(LATEST["config"])
    cfg.update(exe=str(EXE), cwd=str(LP), log=str(LP / "logs/engine.log"), tokenizer=str(LP / "tokenizer"),
               model_name="qwen4-jonslatest", warm_start=False, args=latest_args(reserve=a.reserve, batch=a.batch))
    cfg_path = LP / "serve_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1))
    env = {**os.environ, **LATEST_ENV, "PYTHONPATH": str(TERMINAL)}
    port = 8095
    srv_log = (LP / "logs/server.log").open("w")
    srv = subprocess.Popen([sys.executable, str(TERMINAL / "serve/server.py"), "--engine", "strata", "--config",
                            str(cfg_path), "--port", str(port), "--offline", "--no-api-key"], cwd=str(LP), env=env,
                           stdout=srv_log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited rc={srv.returncode}; see logs/server.log")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=5) as h:
                    if h.status == 200 and json.load(h).get("status") in ("ok", "ready", None):
                        break
            except OSError:
                pass
            if time.perf_counter() - t0 > 900:
                raise RuntimeError("server not healthy after 900 s")
            time.sleep(2)
        log(f"server healthy in {time.perf_counter() - t0:.1f} s")
        for bench in a.benches.split(","):
            cmd = [sys.executable, str(LP / "frontier_eval.py"), bench, "--url", url, "--parallel", str(a.parallel),
                   "--out", os.environ.get("EVAL_OUT", str(LP / "evals")), "--data", str(LP / "data"), "--max-tokens", str(a.max_tokens)]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            if bench == "lcb" and a.lcb_since:
                cmd += ["--since", a.lcb_since]
            cmd += shlex.split(os.environ.get("EVAL_EXTRA", ""))   # e.g. --echo --tag smart-34a6698 --redo-errors
            log("RUN " + " ".join(cmd))
            subprocess.run(cmd, check=False)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
        subprocess.run(["pkill", "-f", "strata-poly"], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("ctx", "eval"))
    ap.add_argument("--cases", default="recall256k,recall512k,multihop256k,multihop512k")
    ap.add_argument("--benches", default="gpqa,aime25,aime26,lcb")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--batch", type=int, default=None, help="engine --batch slots (default latest's 3)")
    ap.add_argument("--reserve", type=int, default=None, help="eval: --vram-reserve-mib (default latest's 640: whole card)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--lcb-since", default=None)
    a = ap.parse_args()
    (LP / "logs").mkdir(parents=True, exist_ok=True)
    ctx(a) if a.phase == "ctx" else eval_(a)


if __name__ == "__main__":
    main()
