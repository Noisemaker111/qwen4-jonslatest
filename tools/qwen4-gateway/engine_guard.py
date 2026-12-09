"""The live gateway's checks on its engine and on who holds Jon's RTX 3070.
Two kinds of check, kept apart on purpose:
- engine safety (always the gateway's): GPU below MAX_TEMP_C, host RAM above its floors, and no WDDM spill before a load.
  Never changes clocks, power limits or fan curves.
- tenancy (who holds the card): the local fallback until the compute pool's GPU broker (127.0.0.1:3778, the gateway
  registers as the `resident` tenant) is live. Decided by what each process does on the card, measured by Windows
  (gpu_tenants.py: per-process VRAM and 3D/compute engine load), never by its name: a process outside our engine holds
  the card when it runs those engines at >= BUSY_PCT or holds >= HOLD_MIB of VRAM (Jon's desktop, 150 s on 2026-12-09:
  at most 0.7% and 397 MiB; a GPU job 96.7% and 6.4 GB). A live `compute run --need rtx3070` lease holds it for its
  whole job. CardTaken names the holder and its pid; the gateway yields and comes back when the condition clears.
  With the broker live the gateway calls check(..., tenancy=False) and the broker's yield/resume calls decide.
Benches do not use this: they run inside `compute run --need rtx3070` (bench/engine_proc.py), which yields the same way.
Limits (env overrides): Q4_MAX_GPU_TEMP_C=80, Q4_MIN_FREE_RAM_GIB=8, Q4_MIN_RUNNING_RAM_GIB=4."""
import os
import re
import sys
import threading
import subprocess

import psutil

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_ROOT, os.path.join(_ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pc_bounds  # noqa: E402
from bench.engine_proc import GuardError, gpu_stats, parse_gpu_stats, stop_server  # noqa: E402,F401

MAX_TEMP_C = int(os.environ.get("Q4_MAX_GPU_TEMP_C", "80"))
# the live gateway keeps its 8 GiB launch floor (a chat must not be refused at 19 GiB free); benches hold
# pc_bounds.FREE_RAM_BOUND_GIB (20) through bench/engine_proc.require_rtx3070()
MIN_FREE_RAM_GIB = float(os.environ.get("Q4_MIN_FREE_RAM_GIB", "8"))
MIN_RUNNING_RAM_GIB = float(os.environ.get("Q4_MIN_RUNNING_RAM_GIB", "4"))
RESUME_COOL_C = 5   # a heat stop comes back once the card is this far under MAX_TEMP_C (no flapping at the limit)
BUSY_PCT = 10.0     # another process's 3D/compute engine load (2 s average) that means it is using the card
HOLD_MIB = 1024.0   # another process's dedicated VRAM that means it holds the card
_GPU_ENGINES = ("3d", "compute", "cuda", "graphics")  # not Copy (paging) or Video* (a browser's video decode)


class CardTaken(GuardError):
    """Another program holds the RTX 3070: `holder` says who (name, pid, what started it), `pid` is the process whose
    exit frees the card again."""

    def __init__(self, kind: str, name: str, pid: int | None, parent: str = ""):
        self.kind, self.name, self.pid, self.parent = kind, name, pid, parent
        self.holder = f"{name} (pid {pid}{', started by ' + parent if parent else ''})"
        super().__init__(f"{name}" + (f" (pid {pid})" if pid else "") + f": {kind}")


def _started_by(proc) -> str:
    """The parent's command line, shortened: says which project or thread launched the holder."""
    try:
        parent = proc.parent()
        cmd = " ".join(parent.cmdline()[:4]) if parent else ""
    except Exception:
        return ""
    cmd = re.sub(r"\S*[\\/]([^\\/\s]+\.exe)\"?", r"\1", cmd).replace('"', "")
    return cmd[:100]


_LEASE_HOSTS = ("node.exe", "node", "bun.exe", "bun")  # what `compute run` runs under (compute.mjs)


def _is_rtx3070_lease(proc) -> bool:
    try:
        if (proc.name() or "").lower() not in _LEASE_HOSTS:
            return False
        cmd = " ".join(proc.cmdline()).lower()
    except Exception:
        return False
    # every way compute.mjs is told to pin Jon's card: --need rtx3070, --gpu=3070! / rtx3070!, the old --local-gpu
    pins = ("rtx3070", "3070!", "local-gpu")
    return "compute" in cmd and " -- " in f" {cmd} " and any(p in cmd for p in pins) and " ps" not in cmd


def _rtx3070_lease(proc):
    """The `compute run --need rtx3070` process above proc, if any: the card stays taken until that lease ends, not when
    one engine inside it exits (a bench can start several)."""
    try:
        return next((parent for parent in proc.parents()[:10] if _is_rtx3070_lease(parent)), None)
    except Exception:
        return None


def _lease_holder(proc) -> "CardTaken":
    try:
        job = " ".join(proc.cmdline()).split(" -- ", 1)[-1][:100]
    except Exception:
        job = "?"
    return CardTaken("compute rtx3070 job", f"compute job `{job}` (lease pid {proc.pid})", proc.pid)


def _holder(detail: str, pid: int) -> "CardTaken":
    """a measured holder, or the compute rtx3070 lease it runs inside (that lease holds the card for its whole job)"""
    try:
        proc = psutil.Process(pid)
        name = proc.name()
    except Exception:
        return CardTaken(detail, f"pid {pid}", pid)
    lease = _rtx3070_lease(proc)
    return _lease_holder(lease) if lease is not None else CardTaken(detail, name, pid, _started_by(proc))


_sampler_lock = threading.Lock()
_sampler = None


def tenants_snapshot():
    """{pid: {'vram_mib', 'engines'}} from the shared 2 s sampler (GPU memory and load have no event); None without
    the counters (off Windows)"""
    global _sampler
    with _sampler_lock:
        if _sampler is None:
            _sampler = _Sampler()
    return _sampler.latest()


class _Sampler:
    def __init__(self):
        import gpu_tenants
        self._reader, self._snap, self._lock = gpu_tenants.reader(), None, threading.Lock()
        self._tick = threading.Event()
        if self._reader is not None:
            self.collect()
            threading.Thread(target=self._run, daemon=True, name="gpu-tenants").start()

    def collect(self):
        snap = self._reader.sample()
        with self._lock:
            self._snap = snap

    def _run(self):
        while not self._tick.wait(2.0):
            try:
                self.collect()
            except Exception:
                pass

    def latest(self):
        if self._reader is None:
            return None
        with self._lock:
            return self._snap


def card_users(own_pids=()) -> list:
    """Processes outside own_pids using the card, busiest first: (score, pid, detail). Empty without the counters."""
    snap = tenants_snapshot() or {}
    own, users = set(own_pids) | {0, 4}, []
    for pid, d in snap.items():
        if pid in own or not psutil.pid_exists(pid):
            continue
        load = max([v for k, v in d["engines"].items() if k.lower().startswith(_GPU_ENGINES)] or [0.0])
        if load >= BUSY_PCT or d["vram_mib"] >= HOLD_MIB:
            users.append((load * 100 + d["vram_mib"], pid,
                          f"using the RTX 3070 ({load:.0f}% GPU load, {d['vram_mib']:.0f} MiB VRAM)"))
    return sorted(users, reverse=True)


def measured_holder(own_pids=()):
    """The process using the card that is not ours (CardTaken), None when it is free, False without the counters."""
    if tenants_snapshot() is None:
        return False
    users = card_users(own_pids)
    return _holder(users[0][2], users[0][1]) if users else None


def check(before_launch: bool, tenancy: bool = True, own_pids=(), spill: bool = True, resume: bool = False) -> int:
    """The GPU temperature when the engine may load (before_launch) or go on running; GuardError otherwise, CardTaken
    when another program holds the card (tenancy: only while the compute broker is not live). own_pids: our engine's
    processes. resume: coming back after a stop, so the card must be RESUME_COOL_C under the limit. tenancy=False (the
    broker is live) skips only the lease scan; a measured holder is CardTaken in both modes."""
    try:
        temp, util, mem, _ = gpu_stats()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        raise GuardError(f"cannot verify GPU temperature and load: {error}") from error
    limit = MAX_TEMP_C - (RESUME_COOL_C if resume else 0)
    if temp >= limit:
        raise GuardError(f"GPU at {temp}C (limit {limit}C)")
    if before_launch and spill and os.name == "nt":
        # the card's dedicated use (nvidia-smi memory.used, read above) within pc_bounds.SPILL_HEADROOM_MIB of its size:
        # the same reading as pc_bounds.query_wddm's adapter counter without its PowerShell (1.96 s, run twice a load)
        total = _vram_total_mib()
        if total and mem >= total - pc_bounds.SPILL_HEADROOM_MIB:
            raise GuardError(f"WDDM spill: the card is full ({mem}/{total:.0f} MiB) and Windows is paging graphics "
                             f"memory into RAM")
    avail = psutil.virtual_memory().available / 2**30
    ram_floor = MIN_FREE_RAM_GIB if before_launch else min(MIN_FREE_RAM_GIB, MIN_RUNNING_RAM_GIB)
    if avail < ram_floor:
        raise GuardError(f"only {avail:.1f} GiB RAM free (need {ram_floor:.1f})")
    if tenancy:  # local fallback only: with the broker live, it decides which jobs are entitled to the card
        for p in psutil.process_iter(["name"]):
            # the pool's own lease on the card: the whole `compute run --need rtx3070` job holds it, between its engines
            if (p.info.get("name") or "").lower() in _LEASE_HOSTS and _is_rtx3070_lease(p):
                raise _lease_holder(p)
    # what is on the card is measured either way: no call, broker or local, loads 6.5 GB beside a program using it
    holder = measured_holder(own_pids)
    if holder:
        raise holder
    if holder is False and before_launch and (util >= 35 or mem >= 3000):  # no per-process counters: whole-card only
        raise GuardError(f"GPU already busy (util {util}%, {mem} MiB used)")
    return temp


_VRAM_TOTAL = []


def _vram_total_mib() -> float:
    """the card's size, read once (it does not change while the gateway runs)"""
    if not _VRAM_TOTAL:
        try:
            _VRAM_TOTAL.append(float(pc_bounds.query_gpu_summary()["vram_total_mib"]))
        except Exception:
            return 0.0
    return _VRAM_TOTAL[0]


def own_tree(proc) -> set:
    """our engine's processes (the server and the strata-poly it starts)"""
    if getattr(proc, "pid", None) is None:
        return set()
    try:
        p = psutil.Process(proc.pid)
        return {p.pid} | {c.pid for c in p.children(recursive=True)}
    except Exception:
        return {proc.pid}


class Watchdog:
    """Samples every 2 s while the gateway's engine runs (temperature has no event) and records peak temp/VRAM/RAM.
    On a failed check it calls on_trip(error) once, which decides what to do (CardTaken: yield; else stop); with no
    on_trip it stops the engine itself."""

    def __init__(self, proc: subprocess.Popen, poll_s: float = 2.0, on_trip=None, tenancy=lambda: True):
        self.proc, self.reason, self.peak_temp = proc, None, 0
        self.peak_vram_mib, self.min_free_ram_gib = 0, float("inf")
        self.peak_rss_gib = 0.0   # the engine's own working set (Windows keeps its peak: peak_wset)
        self._poll_s = max(0.5, float(poll_s))
        self._on_trip, self._tenancy = on_trip, tenancy
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.wait(self._poll_s) and self.proc.poll() is None:
            try:
                temp = check(before_launch=False, tenancy=self._tenancy(), own_pids=own_tree(self.proc))
                self.peak_temp = max(self.peak_temp, temp)
                _, _, mem, _ = gpu_stats()
                self.peak_vram_mib = max(self.peak_vram_mib, mem)
                self.min_free_ram_gib = min(self.min_free_ram_gib, psutil.virtual_memory().available / 2**30)
                mi = psutil.Process(self.proc.pid).memory_info()
                self.peak_rss_gib = max(self.peak_rss_gib, getattr(mi, "peak_wset", mi.rss) / 2**30)
            except GuardError as e:
                if self._stop.is_set():
                    return
                self.reason = str(e)
                if self._on_trip is not None:
                    self._on_trip(self, e)
                    return
                try:
                    stop_server(self.proc)
                except OSError:
                    pass
                return
            except Exception:
                pass

    def stop(self):
        self._stop.set()
