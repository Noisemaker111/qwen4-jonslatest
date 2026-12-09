"""Who is on the GPU, per process, measured by Windows: dedicated VRAM (GPU Process Memory) and engine load (GPU Engine
utilization), read through PDH in-process (no PowerShell; one open query, ~ms per sample). engine_guard's local tenancy
fallback uses it to decide by what a process does on the card, not by its name. Off Windows: no reader (None).
usage: python tools/qwen4-gateway/gpu_tenants.py   (two samples 1 s apart, top processes)"""
import ctypes
import os
import re
import time
from ctypes import wintypes

_INST = re.compile(r"^pid_(\d+)_.*?(?:engtype_(.+))?$")


class _Value(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _Value)]


class GpuTenants:
    """sample() -> {pid: {'vram_mib': float, 'engines': {engtype: pct}}}; engine load needs two samples (a rate)."""
    PDH_FMT_DOUBLE, PDH_FMT_NOCAP100, PDH_MORE_DATA = 0x200, 0x8000, 0x800007D2

    def __init__(self):
        self._pdh = ctypes.WinDLL("pdh")
        self._q = wintypes.HANDLE()
        if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._q)):
            raise OSError("PdhOpenQueryW failed")
        self._mem, self._eng = wintypes.HANDLE(), wintypes.HANDLE()
        for path, h in ((r"\GPU Process Memory(*)\Dedicated Usage", self._mem),
                        (r"\GPU Engine(*)\Utilization Percentage", self._eng)):
            if self._pdh.PdhAddEnglishCounterW(self._q, path, None, ctypes.byref(h)):
                raise OSError(f"PdhAddEnglishCounterW failed: {path}")
        self._pdh.PdhCollectQueryData(self._q)

    def _array(self, h):
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = self.PDH_FMT_DOUBLE | self.PDH_FMT_NOCAP100
        r = self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if r & 0xFFFFFFFF != self.PDH_MORE_DATA or not size.value:
            return []
        buf = ctypes.create_string_buffer(size.value)
        if self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), buf):
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return [(items[i].szName, items[i].FmtValue.doubleValue) for i in range(count.value)
                if items[i].FmtValue.CStatus in (0, 1)]

    def sample(self) -> dict:
        self._pdh.PdhCollectQueryData(self._q)
        out = {}
        for name, v in self._array(self._mem):
            m = _INST.match(name or "")
            if m:
                out.setdefault(int(m.group(1)), {"vram_mib": 0.0, "engines": {}})["vram_mib"] += v / 2**20
        for name, v in self._array(self._eng):
            m = _INST.match(name or "")
            if m and m.group(2):
                eng = out.setdefault(int(m.group(1)), {"vram_mib": 0.0, "engines": {}})["engines"]
                eng[m.group(2)] = eng.get(m.group(2), 0.0) + v
        return out

    def shared_mib(self) -> dict:
        """{pid: MiB of GPU memory in system RAM (WDDM shared: pinned buffers, or VRAM the OS paged out)}; the counter
        joins this query on first use (slow_read.py)"""
        if not hasattr(self, '_shared'):
            self._shared = wintypes.HANDLE()
            if self._pdh.PdhAddEnglishCounterW(self._q, r"\GPU Process Memory(*)\Shared Usage", None,
                                               ctypes.byref(self._shared)):
                self._shared = None
        if self._shared is None:
            return {}
        self._pdh.PdhCollectQueryData(self._q)
        out = {}
        for name, v in self._array(self._shared):
            m = _INST.match(name or "")
            if m:
                out[int(m.group(1))] = out.get(int(m.group(1)), 0.0) + v / 2**20
        return out


def reader():
    """a GpuTenants on Windows, else None (cloud boxes and tests without the counters)"""
    if os.name != "nt":
        return None
    try:
        return GpuTenants()
    except OSError:
        return None


if __name__ == "__main__":
    import psutil
    g = reader()
    g.sample()
    time.sleep(1)
    t0 = time.perf_counter()
    s = g.sample()
    ms = (time.perf_counter() - t0) * 1000
    rows = sorted(s.items(), key=lambda kv: -(kv[1]["vram_mib"] + 50 * max(kv[1]["engines"].values() or [0])))
    print(f"sample took {ms:.1f} ms, {len(s)} processes")
    for pid, d in rows[:14]:
        try:
            name = psutil.Process(pid).name()
        except Exception:
            name = "?"
        eng = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(d["engines"].items(), key=lambda kv: -kv[1]) if v >= 0.5)
        print(f"{pid:>6} {name:<28} {d['vram_mib']:7.0f} MiB  {eng}")
