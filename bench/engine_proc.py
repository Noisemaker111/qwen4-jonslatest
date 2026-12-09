"""Engine process helpers for runs on Jon's RTX 3070, and the one rule they follow: on this PC a bench runs only inside
`compute run --need rtx3070 -- ...` (the hub lease: one job on the card at a time, refused while Jon plays, stopped
mid-run when he starts a game or the card passes 80 C). No lock files, queues or pause files here: sweeps, evals and
untested kernels go to `compute run --need gpu`. The live gateway's own engine supervision (yield to a game, RAM and
temperature limits) is tools/qwen4-gateway/engine_guard.py.

  require_rtx3070()        refuse unless inside a compute rtx3070 lease (off Windows: a cloud VM, always fine)
  rtx3070_lease(owner)     the same as a `with` block
  Peaks(proc)              samples peak temperature, VRAM, RAM and WDDM while an engine runs (never kills it)
  stop_server(proc)        ends an engine and its children
  gpu_stats()              (temp C, util %, VRAM MiB, power W) from nvidia-smi
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading

import psutil

_TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import pc_bounds  # noqa: E402  (tools/pc_bounds.py: free RAM, temperature, WDDM spill)

NOWIN = 0x08000000 if os.name == "nt" else 0
MAX_TEMP_C = int(pc_bounds.TEMP_BOUND_C)
MIN_FREE_RAM_GIB = float(pc_bounds.FREE_RAM_BOUND_GIB)   # at launch (pc_bounds)
MIN_RUNNING_RAM_GIB = 4.0                                # reported floor while a run goes on
LEASE_PLACE = "pc:gpu"
LEASE_HINT = ("run it as `compute run --need rtx3070 -- <this command>` (a final 3070 check; exit 69 while the card is "
              "busy or Jon plays, 75 if he starts a game mid-run); sweeps, evals and kernel trials go to "
              "`compute run --need gpu`")


class GuardError(RuntimeError):
    """A run that must not start or go on (no lease, the PC over a bound, a live chat on the gateway)."""


def parse_gpu_stats(raw: str):
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty nvidia-smi output")
    parts = [x.strip() for x in lines[0].split(",")]
    if len(parts) != 4:
        raise ValueError(f"unexpected nvidia-smi columns ({len(parts)}): {lines[0]!r}")
    t, u, m, p = parts
    power = 0.0 if p in ("[N/A]", "[Not Supported]", "") else float(p)
    return int(t), int(u), int(m), power


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw",
         "--format=csv,noheader,nounits"], text=True, timeout=10, creationflags=NOWIN)
    return parse_gpu_stats(out)


def in_lease(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get("COMPUTE_PLACE") == LEASE_PLACE and bool(env.get("COMPUTE_JOB_ID"))


def require_rtx3070(owner: str = "", *, env: dict | None = None, is_windows: bool | None = None) -> None:
    """Refuses a run on this PC's RTX 3070 outside a compute lease, and one that would start over the PC's bounds
    (free RAM, temperature, WDDM spill: tools/pc_bounds.py). Off Windows (a Colab or GCP VM) it does nothing."""
    if not (os.name == "nt" if is_windows is None else is_windows):
        return
    if not in_lease(env):
        raise GuardError(f"{owner or 'this run'} is not inside a compute lease on the RTX 3070: {LEASE_HINT}")
    import time
    global _bounds_ok_at
    if time.monotonic() - _bounds_ok_at < 30.0:
        return
    gpu = pc_bounds.query_gpu_summary()
    over = [v for v in pc_bounds.evaluate(gpu, pc_bounds.query_wddm(gpu["vram_total_mib"]),
                                          pc_bounds.query_free_ram_gib())
            if not v.startswith("desktop VRAM")]   # desktop apps' VRAM is reported, not a reason to refuse
    if over:
        raise GuardError("the PC is over its bounds: " + "; ".join(over))
    _bounds_ok_at = time.monotonic()


_bounds_ok_at = -1e9


@contextlib.contextmanager
def rtx3070_lease(owner: str = ""):
    require_rtx3070(owner)
    yield


class Peaks:
    """Samples the card and the engine every `poll_s` while it runs: peak temperature, VRAM, the engine's working set,
    the lowest free RAM and (every 8th sample, Windows) the WDDM peak. Stopping a run is compute's job, not this."""

    reason = None   # nothing here stops an engine; kept so a report can say "guard_abort": null

    def __init__(self, proc: subprocess.Popen, poll_s: float = 2.0):
        self.proc = proc
        self.peak_temp, self.peak_vram_mib = 0, 0
        self.min_free_ram_gib = float("inf")
        self.peak_rss_gib = 0.0
        self.wddm_peak: dict = {}
        self._poll_s = max(0.5, float(poll_s))
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        n = 0
        while not self._stop.wait(self._poll_s) and self.proc.poll() is None:
            n += 1
            if os.name == "nt" and n % 8 == 1:
                self._sample_wddm()
            try:
                temp, _, mem, _ = gpu_stats()
                self.peak_temp = max(self.peak_temp, temp)
                self.peak_vram_mib = max(self.peak_vram_mib, mem)
                self.min_free_ram_gib = min(self.min_free_ram_gib, psutil.virtual_memory().available / 2**30)
                mi = psutil.Process(self.proc.pid).memory_info()
                self.peak_rss_gib = max(self.peak_rss_gib, getattr(mi, "peak_wset", mi.rss) / 2**30)
            except Exception:
                pass

    def _sample_wddm(self) -> None:
        try:
            if not getattr(self, "_vram_total", None):
                self._vram_total = float(pc_bounds.query_gpu_summary()["vram_total_mib"])
            w = pc_bounds.query_wddm(self._vram_total)
        except Exception:
            return
        if not w.get("ok"):
            return
        p = self.wddm_peak
        for k in ("adapter_dedicated_mib", "adapter_shared_mib", "engine_dedicated_mib", "engine_pinned_mib", "spill_mib"):
            p[k] = max(float(p.get(k) or 0.0), float(w.get(k) or 0.0))
        p["vram_total_mib"] = w.get("vram_total_mib")
        p["spill"] = bool(p.get("spill")) or bool(w.get("spill"))
        p["samples"] = int(p.get("samples") or 0) + 1

    def stop(self):
        self._stop.set()


def stop_server(proc: subprocess.Popen | None) -> None:
    """Ends an engine (or any program) and every child it started."""
    if proc is None:
        return
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except Exception:
        children = []
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
    for ch in children:
        try:
            ch.terminate()
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
    for ch in children:
        try:
            if ch.is_running():
                ch.kill()
                ch.wait(timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    # `python bench/engine_proc.py -- <program> [args]`: one GPU program (a kernel test, a micro-bench) inside the lease
    import argparse
    ap = argparse.ArgumentParser(description="Run one program on the RTX 3070 inside a compute rtx3070 lease.")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no program given")
    try:
        require_rtx3070(" ".join(cmd)[:80])
    except GuardError as e:
        print(f"[engine_proc] refused: {e}", flush=True)
        sys.exit(3)
    if os.path.exists(cmd[0]):
        cmd = [os.path.abspath(cmd[0])] + cmd[1:]
    proc = subprocess.Popen(cmd)
    peaks = Peaks(proc)
    try:
        code = proc.wait()
    finally:
        peaks.stop()
        stop_server(proc)
    print(f"[engine_proc] peak {peaks.peak_temp}C, {peaks.peak_vram_mib} MiB VRAM", flush=True)
    sys.exit(code)
