"""Measure the hardware constants tools/hw_predict.py turns engine counters into time with, on this machine.

  python bench/hw_consts.py [--write tools/hw_specs/rtx3070_3900x.json] [--no-lock] [--threads 6,12,24]

Builds bench/hw_consts.cu with nvcc (the repo's MSVC on Windows, the system compiler on Linux) and runs it once:
eager launch cost, launch+sync round trip, event sync/query, graph replay per graph and per node, PCIe each way
(pinned/pageable), small-copy latency, VRAM read bandwidth, mapped-host read, fp32 / dp4a / int8-mma / fp16-mma peaks.
Then the RAM's read bandwidth at several thread counts (bench/mem_read_bw.cpp).  On this PC it takes the GPU lock and
the guard's launch check (a few seconds of GPU); on a cloud VM pass --no-lock.  --write merges the numbers into a spec
file's "measured" block (the predictor prefers measured values over the datasheet's).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))
SRC = ROOT / "bench" / "hw_consts.cu"
MEM_SRC = ROOT / "bench" / "mem_read_bw.cpp"


def _build_and_run_gpu(workdir: Path) -> dict:
    exe = workdir / ("hw_consts.exe" if os.name == "nt" else "hw_consts")
    if os.name == "nt":
        from build_poly import build_msvc_cuda_env
        env, _ = build_msvc_cuda_env(use_sccache=False)
        nvcc = Path(env["CUDA_PATH"]) / "bin" / "nvcc.exe"
    else:
        env = os.environ.copy()
        nvcc = Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    subprocess.run([str(nvcc), "-O3", "-std=c++17", "-arch=native", "-o", str(exe), str(SRC)], env=env, check=True,
                   capture_output=True, text=True, cwd=workdir)
    run_env = env.copy()
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True, env=run_env, timeout=300).stdout
    return json.loads(out[out.index("{"):])


def _ram_bw(threads: list[int], workdir: Path) -> dict[str, float]:
    if os.name == "nt":
        import mem_read_bw
        return {str(t): v for t, v in mem_read_bw.measure(threads).items()}
    exe = workdir / "mem_read_bw"
    subprocess.run(["g++", "-O2", "-mavx2", "-pthread", str(MEM_SRC), "-o", str(exe)], check=True)
    import re
    out = {}
    for t in threads:
        text = subprocess.run([str(exe), str(t), "2048"], capture_output=True, text=True, check=True).stdout
        out[str(t)] = float(re.search(r"([\d.]+) GB/s", text).group(1))
    return out


def measure(threads: list[int], lock: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="hw_consts_") as d:
        work = Path(d)
        if lock:
            from engine_proc import rtx3070_lease
            with rtx3070_lease("hw_consts"):
                gpu = _build_and_run_gpu(work)
        else:
            gpu = _build_and_run_gpu(work)
        ram = _ram_bw(threads, work)
    return {"gpu": gpu, "ram_read_gbs": ram, "cpu": platform.processor() or platform.machine(),
            "cpu_threads": os.cpu_count(), "host": platform.node(), "os": platform.platform(),
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def merge_into(spec_path: Path, m: dict) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    spec["measured"] = m
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", default="6,12,24")
    ap.add_argument("--write", type=Path, help="spec file to merge the measurements into")
    ap.add_argument("--no-lock", action="store_true", help="skip the compute-lease check (cloud VMs)")
    a = ap.parse_args()
    m = measure([int(x) for x in a.threads.split(",")], lock=not a.no_lock)
    if a.write:
        merge_into(a.write, m)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
