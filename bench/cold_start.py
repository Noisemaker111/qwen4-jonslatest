"""Cold-start A/B for strata-poly builds: READY, the 14.8K fixture's prefill, first token and decode, with the
disk bytes each phase really read.

`--cache warm` is a process-cold start with the model files still in Windows' file cache (what a second launch
sees); `--cache cold` first drops both model shards from that cache (an unbuffered open purges a file's cached
pages, no admin needed), which is what a launch after a reboot or a game sees. Disk bytes are system-wide reads
between launch, READY, first token and DONE. Arms interleave; each run holds the GPU lock and the guard.

  python bench/cold_start.py --arm base=<exe> --arm new=<exe> --cache cold --repeat 3
"""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))

from ab_unified_poly import CUDA_BIN, DEFAULT_EPROF, DEFAULT_MODEL, parse_load_profile, parse_serve_stats
from engine_proc import Peaks, rtx3070_lease, stop_server
from poly_bench import build_strata_cmd, check_gateway_idle, ids_sha12
from scratch_profile import scratch_eprof
import latest_engine

FIXTURE = ROOT / "bench/logs/obl-iq4-prefill-request.json"
ENGINE_ENV = {"STRATA_LOAD_PROFILE": "1", **latest_engine.env()}   # latest's env (tools/latest_engine.py) + stage times


def drop_from_file_cache(path: Path) -> None:
    """NTFS flushes and purges a file's cached pages when a non-cached handle opens it and no view maps it."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                              ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    h = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)  # GENERIC_READ, OPEN_EXISTING, NO_BUFFERING
    if h in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_last_error(), f"cannot open {path} unbuffered")
    k.CloseHandle(ctypes.c_void_p(h))


def disk_read() -> int:
    return psutil.disk_io_counters().read_bytes


def run_once(name: str, exe: Path, tokens: list[int], args: argparse.Namespace) -> dict:
    model = Path(args.model).resolve()
    if args.cache == "cold":
        for shard in sorted(model.parent.glob(model.name.replace("00001-of", "*-of"))):
            drop_from_file_cache(shard)
    env = dict(__import__("os").environ)
    env["PATH"] = f"{CUDA_BIN};{env.get('PATH', '')}"
    for k, v in ENGINE_ENV.items():
        env.setdefault(k, v)
    for pair in args.env + [p.split("=", 1)[1] for p in args.arm_env if p.split("=", 1)[0] == name]:
        k, _, v = pair.partition("=")
        env[k] = v
    cmd = build_strata_cmd(exe, model, scratch_eprof(Path(DEFAULT_EPROF).resolve()), list(args.extra_arg))
    log = tempfile.NamedTemporaryFile(prefix=f"cold_{name}_", suffix=".log", delete=False, mode="w+", encoding="utf-8")
    marks: dict[str, float] = {}
    disk: dict[str, int] = {}
    ids: list[int] = []
    proc = dog = None
    peak_wset = cpu_s = None
    try:
        disk["launch"] = disk_read()
        t0 = perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                encoding="utf-8", errors="replace", bufsize=1, env=env)
        dog = Peaks(proc)
        for line in proc.stdout:
            if line.startswith("READY "):
                break
        else:
            raise RuntimeError(f"{name}: exited before READY (rc={proc.poll()}, log={log.name})")
        marks["ready_s"] = perf_counter() - t0
        disk["ready"] = disk_read()
        t1 = perf_counter()
        proc.stdin.write(f"GEN {args.max_new} temperature=0 " + ",".join(map(str, tokens)) + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "T":
                if not ids:
                    marks["first_token_s"] = perf_counter() - t1
                    disk["first_token"] = disk_read()
                ids.append(int(parts[1]))
            elif parts[0] == "ERR":
                raise RuntimeError(line.strip())
            elif parts[0] == "DONE":
                marks["done_s"] = perf_counter() - t1
                disk["done"] = disk_read()
                break
        p = psutil.Process(proc.pid)
        peak_wset = getattr(p.memory_info(), "peak_wset", None)
        cpu_s = sum(p.cpu_times()[:2])
    finally:
        if dog is not None:
            dog.stop()
        stop_server(proc)
        log.close()
    text = Path(log.name).read_text(encoding="utf-8", errors="replace")
    serve = parse_serve_stats(text)
    mib = lambda a, b: round((disk[b] - disk[a]) / 2**20, 1) if a in disk and b in disk else None
    out = dict(arm=name, cache=args.cache, ready_s=round(marks["ready_s"], 3),
               first_token_s=round(marks.get("first_token_s", float("nan")), 3),
               done_s=round(marks.get("done_s", float("nan")), 3),
               prefill_ms=serve.get("prefill_ms"), decode_tps=serve.get("serve_decode_tps"),
               disk_mib_to_ready=mib("launch", "ready"), disk_mib_prefill=mib("ready", "first_token"),
               disk_mib_decode=mib("first_token", "done"), disk_mib_total=mib("launch", "done"),
               peak_wset_gib=round(peak_wset / 2**30, 2) if peak_wset else None,
               cpu_s=round(cpu_s, 1) if cpu_s else None, tokens=len(ids), ids_sha12=ids_sha12(ids),
               load_profile_ms=parse_load_profile(text), dog=dog.reason if dog else None)
    if dog is not None and dog.reason:
        out["log"] = log.name
    else:
        Path(log.name).unlink(missing_ok=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/strata-poly.exe (repeatable)")
    ap.add_argument("--cache", choices=["warm", "cold"], default="warm")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL for every arm")
    ap.add_argument("--arm-env", action="append", default=[], help="name=KEY=VAL for one arm (repeatable)")
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--out", type=Path, help="write all runs as JSON")
    args = ap.parse_args()
    arms = [(a.split("=", 1)[0], Path(a.split("=", 1)[1]).resolve()) for a in args.arm]
    tokens = json.loads(args.fixture.read_text(encoding="utf-8"))["tokens"]
    runs = []
    for r in range(args.repeat):
        for name, exe in arms:
            with rtx3070_lease(f"cold_start:{name}"):
                check_gateway_idle()
                res = run_once(name, exe, tokens, args)
            runs.append(res)
            print(json.dumps({k: v for k, v in res.items() if k != "load_profile_ms"}), flush=True)
    summary = {}
    for name, _ in arms:
        mine = [r for r in runs if r["arm"] == name]
        summary[name] = {k: round(statistics.median(r[k] for r in mine), 3)
                         for k in ("ready_s", "first_token_s", "prefill_ms", "decode_tps", "disk_mib_to_ready",
                                   "disk_mib_prefill", "disk_mib_decode", "disk_mib_total", "peak_wset_gib", "cpu_s")
                         if all(isinstance(r.get(k), (int, float)) for r in mine)}
        summary[name]["ids_sha12"] = sorted({r["ids_sha12"] for r in mine})
    print(json.dumps(dict(cache=args.cache, median=summary), indent=2))
    if args.out:
        args.out.write_text(json.dumps(dict(cache=args.cache, runs=runs, median=summary), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
