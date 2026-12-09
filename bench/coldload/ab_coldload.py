"""Matched cold-load A/B for strata-poly: latest's exact args and env, process-cold each run, arms alternated.

Per run: spawn -> READY (what /v1/load waits for), the engine's load_profile, then one 14.8K-token greedy request
(first token, prefill, decode tok/s, generated token ids) and peak VRAM / RAM.  On the 3070 every run is inside `compute run --need rtx3070` (bench/engine_proc.py).
Usage: python bench/coldload/ab_coldload.py --arm base=<exe> --arm new=<exe> [--rounds 2] [--out file.jsonl]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT / "tools"))
import psutil  # noqa: E402
import latest_engine  # noqa: E402

from compare_prefill import LOGS, poly_chat  # noqa: E402
from engine_proc import Peaks, require_rtx3070, stop_server  # noqa: E402
from scratch_profile import with_scratch_eprof  # noqa: E402

CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
ENV = {"STRATA_LOAD_PROFILE": "1", **latest_engine.env()}   # latest's env (tools/latest_engine.py) + stage times


def latest_args() -> list[str]:
    """Latest's exact args (tools/latest_engine.py) on a scratch copy of its expert profile."""
    return with_scratch_eprof(latest_engine.args())


def vram_used_mib() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  text=True, creationflags=0x08000000)
    return int(out.strip().splitlines()[0])


class Peak:
    def __init__(self, pid):
        self.pid, self.vram, self.ram, self.stop = pid, 0, 0, threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        p = psutil.Process(self.pid)
        while not self.stop.is_set():
            try:
                self.vram = max(self.vram, vram_used_mib())
                self.ram = max(self.ram, p.memory_info().private >> 20)
            except Exception:
                return
            self.stop.wait(0.25)


def run(name: str, exe: str, extra_env: dict, gen: bool, log_dir: Path) -> dict:
    fixture = json.loads((LOGS / "obl-iq4-prefill-request.json").read_text(encoding="utf-8"))
    tokens = fixture["tokens"]
    model = Path(latest_engine.flag_value(latest_engine.args(), "--model"))
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(exe)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(ENV)
    env.update(extra_env)
    require_rtx3070("ab_coldload")
    idle_vram = vram_used_mib()
    logp = log_dir / f"{name}-{time.strftime('%H%M%S')}.log"
    t0 = perf_counter()
    with logp.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen([exe, *latest_args()], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=lf, text=True, encoding="utf-8",
                                creationflags=subprocess.CREATE_NO_WINDOW)
        wd, peak = Peaks(proc), Peak(proc.pid)
        res = {}
        try:
            if gen:
                res = poly_chat(proc, tokens, model, fixture["body"]["chat_template_kwargs"]["enable_thinking"])
                res["ready_s"] = round(perf_counter() - t0 - res["wall_s"], 3)
            else:
                for line in proc.stdout:
                    if line.startswith("READY "):
                        break
                res["ready_s"] = round(perf_counter() - t0, 3)
        except Exception as e:  # noqa: BLE001
            res = {"error": wd.reason or str(e)}
        finally:
            peak.stop.set()
            wd.stop()
            stop_server(proc)
    log = logp.read_text(encoding="utf-8", errors="replace")
    prof = {}
    for line in log.splitlines():
        if "load_profile(ms):" in line:
            for tok in line.split("load_profile(ms):", 1)[1].split():
                k, _, v = tok.partition("=")
                prof[k] = float(v)
    ids = res.pop("generated_token_ids", None)
    out = {"name": name, "exe": exe, "env": extra_env, "log": str(logp), "idle_vram_mib": idle_vram,
           "peak_vram_mib": peak.vram, "peak_private_ram_mib": peak.ram, "load_profile_ms": prof,
           **{k: v for k, v in res.items() if k != "answer"}}
    if ids:
        out["token_ids_sha12"] = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12]
        out["answer_sha12"] = hashlib.sha256(res.get("answer", "").encode()).hexdigest()[:12]
        out["decode_tps"] = round(len(ids) / (res["decode_ms"] / 1000), 2) if res.get("decode_ms") else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=exe[;ENV=V,ENV=V]")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--no-gen", action="store_true", help="load only (READY), no request")
    ap.add_argument("--out", type=Path, default=ROOT / "bench/coldload/runs.jsonl")
    a = ap.parse_args()
    log_dir = ROOT / "bench/coldload/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    arms = []
    for spec in a.arm:
        name, _, rest = spec.partition("=")
        exe, _, envs = rest.partition(";")
        arms.append((name, exe, dict(kv.split("=", 1) for kv in envs.split(",") if kv)))
    for r in range(a.rounds):
        for name, exe, extra in arms:
            rec = run(name, exe, extra, not a.no_gen, log_dir)
            rec["round"] = r
            print(json.dumps(rec), flush=True)
            with a.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
