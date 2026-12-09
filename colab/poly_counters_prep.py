"""Stage colab/job_poly_counters.sh's inputs in bench/logs/hw_counters/stage/ (LF archive + diff + tools tar).

  python colab/poly_counters_prep.py [--base jonslatest] [--rev opt/hw-counters]
  python colab/job.py pack-run <session> colab/job_poly_counters.sh bench/logs/hw_counters/stage/hwc_base.tar.gz \
      bench/logs/hw_counters/stage/hwc.diff.tar bench/logs/hw_counters/stage/hwc_tools.tar --env GPU_EXPERTS=<N>
"""
from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLY = ROOT / "research/external/PolyStrata"
OUT = ROOT / "bench/logs/hw_counters/stage"
TOOLS = ["bench/counters_run.py", "bench/hw_consts.py", "bench/hw_consts.cu", "bench/mem_read_bw.cpp",
         "tools/hw_predict.py", "tools/latest_engine.py", "tools/qwen4-gateway/checkpoints.json", "tools/qwen4-gateway/polystrata-obliterated-iq4.json", "tools/qwen4-gateway/obl-iq4.eprof",
         "bench/logs/branch_check/prompt_long.txt", "bench/logs/branch_check/prompt_short.txt"]


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(POLY), "-c", "core.autocrlf=false", *args], check=True,
                          capture_output=True).stdout


def add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="jonslatest")
    ap.add_argument("--rev", default="opt/hw-counters")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hwc_base.tar.gz").write_bytes(git("archive", "--format=tar.gz", a.base, "engine"))
    diff = git("diff", "--binary", a.base, a.rev, "--", "engine")
    with tarfile.open(OUT / "hwc.diff.tar", "w") as tf:
        add_bytes(tf, "diffs/hwcounters.diff", diff)
    with tarfile.open(OUT / "hwc_tools.tar", "w") as tf:
        for rel in TOOLS:
            data = (ROOT / rel).read_bytes()
            if not rel.endswith((".eprof",)):
                data = data.replace(b"\r\n", b"\n")
            add_bytes(tf, rel, data)
    base_sha = git("rev-parse", "--short", a.base).decode().strip()
    rev_sha = git("rev-parse", "--short", a.rev).decode().strip()
    print(f"staged {OUT}: base {a.base} {base_sha}, rev {a.rev} {rev_sha}, diff {len(diff)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
