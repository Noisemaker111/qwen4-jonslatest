#!/usr/bin/env python3
"""Structural architectural invariants for Qwen4 tooling & compute orchestration.

Every failure class we hit in production is encoded here as a fast (<1s) static or
runtime invariant wired into `tools/test_tooling.py`, so it cannot silently regress:
  1. Colab job scripts: strict bash mode (`set -euo pipefail`) + upfront preflight check
     before multi-GB downloads or multi-hour GPU runs.
  2. Colab allocation: CLI-backed `colab start` preferred over fragile browser tabs.
  3. Local GPU safety: no local lock/queue/pause file; benches run inside `compute run --need rtx3070`
     (bench/engine_proc.py), the gateway's engine_guard.py covers every local inference/quant binary.
  4. Python environment unity: core packages (`psutil`, `numpy`, `requests`, `gguf`,
     `huggingface_hub`) import cleanly in the active Python environment.
  5. Build safety: PolyStrata `engine/CMakeLists.txt` uses `/Z7` under `sccache` to
     prevent parallel MSVC `C1041` PDB lock errors.
  6. Observability: `tools/remote_status.py` probes Colab sessions concurrently and
     always preserves exception class names (never blank `TimeoutError` strings).
  7. Docs sync: `tools/check_docs_sync.py` passes with zero stale paths or flags.

Run directly:
  python tools/check_invariants.py
"""
from __future__ import annotations

import importlib
import subprocess
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_PYTHON_MODULES = ("psutil", "numpy", "requests", "gguf", "huggingface_hub")
# the gateway decides who holds the 3070 by measuring each process on the card, never by a list of names (2026-12-09)
REQUIRED_GUARD_MEASURES = ("measured_holder", "BUSY_PCT", "HOLD_MIB", "_is_rtx3070_lease")


def check_colab_scripts(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    colab_dir = root / "colab"
    scripts = sorted(colab_dir.glob("job_*.sh"))
    if not scripts:
        errors.append("colab/: no job_*.sh scripts found")
        return errors
    for p in scripts:
        txt = p.read_text(encoding="utf-8", errors="replace")
        low = txt.lower()
        if "set -euo pipefail" not in txt:
            errors.append(f"colab/{p.name}: missing `set -euo pipefail`")
        if not any(tok in low for tok in ("preflight", "import xgrammar", "import torch", "import gguf")):
            errors.append(
                f"colab/{p.name}: missing upfront preflight dependency check before heavy downloads/compute"
            )
    job_py = colab_dir / "job.py"
    if job_py.is_file():
        jtxt = job_py.read_text(encoding="utf-8", errors="replace")
        if "_try_cli_allocate" not in jtxt:
            errors.append("colab/job.py: missing CLI-first allocation `_try_cli_allocate` (browser-only sessions disconnect)")
        if "_wait_via_file_api" not in jtxt:
            errors.append("colab/job.py: cmd_wait must use stateless `_wait_via_file_api` (infinite WebSocket `colab exec --timeout 0` hangs and prunes live sessions)")
        if "_send_kernel_keepalive" not in jtxt:
            errors.append("colab/job.py: missing `_send_kernel_keepalive` — Colab idle-reaper reclaims VMs running detached GPU jobs when the Jupyter kernel is quiet")
        if "timeout=None, colab_timeout=0.0" in jtxt:
            errors.append("colab/job.py: forbidden infinite `colab exec` wait (`timeout=None, colab_timeout=0.0`) still present")
    return errors


RETIRED_GPU_QUEUE = re.compile(r"\bgpu_guard\b|\bgpu_lock\b|\.gpu_pause\b")


def check_gpu_safety(root: Path = ROOT) -> list[str]:
    """The 3070 has no local lock, queue or pause file (removed 2026-12-07, Track I): benches run inside
    `compute run --need rtx3070` (bench/engine_proc.py), the live gateway supervises its own engine
    (tools/qwen4-gateway/engine_guard.py)."""
    errors: list[str] = []
    guard_py = root / "tools" / "qwen4-gateway" / "engine_guard.py"
    if not guard_py.is_file():
        return ["tools/qwen4-gateway/engine_guard.py missing (the gateway's game/temperature/RAM yield)"]
    gtxt = guard_py.read_text(encoding="utf-8", errors="replace")
    for need in REQUIRED_GUARD_MEASURES:
        if need not in gtxt:
            errors.append(f"tools/qwen4-gateway/engine_guard.py: `{need}` missing (who holds the card is measured per "
                          "process: gpu_tenants.py, BUSY_PCT/HOLD_MIB, or the compute rtx3070 lease)")
    if re.search(r"^(GAMES|ENGINES)\s*=", gtxt, re.M):
        errors.append("tools/qwen4-gateway/engine_guard.py: a list of process names is back; decide by what a process "
                      "does on the card (engine_guard.card_users), not what it is called")
    if not (root / "bench" / "engine_proc.py").is_file():
        errors.append("bench/engine_proc.py missing (require_rtx3070: benches run only inside a compute rtx3070 lease)")
    for gone in ("bench/gpu_guard.py", "bench/gpu_lock.py", "bench/.gpu_pause"):
        if (root / gone).exists():
            errors.append(f"{gone} is back: the 3070's lease is `compute run --need rtx3070` (bench/engine_proc.py), "
                          "not a local lock, queue or pause file")
    try:
        files = subprocess.run(["git", "ls-files", "bench", "tools", "colab"], cwd=root, capture_output=True, text=True,
                               check=True).stdout.split()
    except (OSError, subprocess.SubprocessError):
        files = []
    for rel in files:
        if rel in ("tools/check_invariants.py", "tools/test_tooling.py") or not rel.endswith((".py", ".sh", ".ps1")):
            continue
        path = root / rel
        if not path.is_file():
            continue
        m = RETIRED_GPU_QUEUE.search(path.read_text(encoding="utf-8", errors="replace"))
        if m:
            errors.append(f"{rel}: uses `{m.group(0)}`; run on the 3070 inside `compute run --need rtx3070` with "
                          "bench/engine_proc.py (require_rtx3070 / rtx3070_lease / Peaks / stop_server)")
    return errors


def check_python_env_unity() -> list[str]:
    errors: list[str] = []
    for mod in REQUIRED_PYTHON_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            errors.append(f"Python env ({sys.executable}): cannot import `{mod}` ({type(exc).__name__}: {exc})")
    return errors


def check_build_safety(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    cmake = root / "research" / "external" / "PolyStrata" / "engine" / "CMakeLists.txt"
    if cmake.is_file():
        ctxt = cmake.read_text(encoding="utf-8", errors="replace")
        if "/Z7" not in ctxt:
            errors.append(
                "research/external/PolyStrata/engine/CMakeLists.txt: missing `/Z7` embedded debug info for sccache (prevents MSVC C1041 PDB lock failures)"
            )
    return errors


def check_remote_status_observability(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    rs = root / "tools" / "remote_status.py"
    if not rs.is_file():
        return ["tools/remote_status.py missing"]
    txt = rs.read_text(encoding="utf-8", errors="replace")
    if "ThreadPoolExecutor" not in txt or "spool.map" not in txt:
        errors.append("tools/remote_status.py: Colab session probes must run concurrently to avoid TimeoutError across 3+ GPUs")
    if "type(exc).__name__" not in txt:
        errors.append("tools/remote_status.py: exception formatting must include `type(exc).__name__` so TimeoutError never prints an empty string")
    if "fan.speed" not in txt:
        errors.append("tools/remote_status.py: missing `fan.speed` in local GPU telemetry")
    if "stale_files" not in txt or "leftover_entries" not in txt:
        errors.append("tools/remote_status.py: missing VPS leftover-files check (`stale_files` / `leftover_entries`)")
    cpu_kld = root / "tools" / "cpu_kld.ts"
    if not cpu_kld.is_file():
        errors.append("tools/cpu_kld.ts missing (stateless CPU KLD scoring job through compute pool)")
    return errors


def run_all_invariants(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    errors.extend(check_colab_scripts(root))
    errors.extend(check_gpu_safety(root))
    errors.extend(check_python_env_unity())
    errors.extend(check_build_safety(root))
    errors.extend(check_remote_status_observability(root))
    try:
        from tools import check_docs_sync
        errors.extend(check_docs_sync.run_all_checks(root))
    except Exception as exc:
        errors.append(f"docs sync check error: {type(exc).__name__}: {exc}")
    return errors


def main() -> int:
    errors = run_all_invariants()
    if errors:
        print("STRUCTURAL INVARIANTS FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("STRUCTURAL INVARIANTS OK: Colab preflight, 3070 compute lease, Python env unity, sccache /Z7, remote_status, and docs sync all verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
