"""The 3900X's real RAM read bandwidth: what the CPU routed experts can reach at best (docs/MULTICHAT_THROUGHPUT.md).

  python bench/mem_read_bw.py [--threads 6,12,24] [--mib 2048] [--json]
  python bench/mem_read_bw.py --build <exe> [--src <cpp>]   # only build it (bench/ram_slope.ts runs its `hog` mode
                                                              # beside an engine; --src bench/disk_read_bw.cpp: the drive)

Builds bench/mem_read_bw.cpp with the repo's MSVC (tools/build_poly.py's toolchain) into a temp folder and runs it once
per thread count (best of 5 passes over a buffer far larger than L3).  Run it with nothing else heavy on the PC:
tools/poly_bench.py --chats does, inside the GPU lock.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SRC = ROOT / "bench" / "mem_read_bw.cpp"
LINE = re.compile(r"mem_read_bw: (\d+) threads, \d+ MiB: ([\d.]+) GB/s")


def build(exe: Path, src: Path = SRC) -> Path:
    from build_poly import MSVC_VER, build_msvc_cuda_env
    env, _ = build_msvc_cuda_env(use_sccache=False)
    exe = exe.resolve()
    exe.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mem_read_bw_") as d:
        cl = ROOT / "tools/msvc/VC/Tools/MSVC" / MSVC_VER / "bin/Hostx64/x64/cl.exe"
        r = subprocess.run([str(cl), "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++20", str(src), f"/Fe{exe}", f"/Fo{d}\\"],
                           env=env, capture_output=True, text=True, cwd=d)
        if r.returncode != 0:   # the compiler's own errors, not a bare CalledProcessError
            raise SystemExit(f"cl.exe failed ({r.returncode}) on {src}:\n{r.stdout}{r.stderr}")
    return exe


def measure(threads: list[int], mib: int = 2048) -> dict[int, float]:
    with tempfile.TemporaryDirectory(prefix="mem_read_bw_") as d:
        exe = build(Path(d) / "mem_read_bw.exe")
        out = {}
        for t in threads:
            text = subprocess.run([str(exe), str(t), str(mib)], capture_output=True, text=True, check=True).stdout
            m = LINE.search(text)
            out[t] = float(m.group(2))
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", default="6,12,24")
    ap.add_argument("--mib", type=int, default=2048)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--build", type=Path, help="only build the exe at this path")
    ap.add_argument("--src", type=Path, default=SRC, help="--build: the C++ source (default bench/mem_read_bw.cpp)")
    a = ap.parse_args()
    if a.build:
        print(build(a.build, a.src.resolve()))
        return 0
    r = measure([int(x) for x in a.threads.split(",")], a.mib)
    print(json.dumps(r) if a.json else "\n".join(f"{t:>3} threads: {gb:.1f} GB/s" for t, gb in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
