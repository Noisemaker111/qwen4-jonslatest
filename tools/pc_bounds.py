"""PC bounds for a local Qwen4 run on the RTX 3070 8 GB: desktop VRAM, free RAM, GPU temperature and WDDM spill.

The bounds a local (final 3070) run must hold; everything else goes through `compute run --need gpu`:
  - Non-engine desktop VRAM: <= 800 MiB (leaves >= 7.1 GiB for Qwen4)
  - Available system RAM:    >= 20 GiB
  - GPU temperature:         <= 80 C
  - WDDM spill:              zero. Windows pages graphics allocations into system RAM ("shared GPU memory") only when
                             the card's own memory is full, so a spill shows as the adapter's dedicated use within
                             SPILL_HEADROOM_MIB of the card's total.
The engine's own "Shared Usage" (~1.3 GB with latest) is NOT a spill: it is the pinned host buffers the card reads by
design (BasinKV host KV over UVA, the prompt's expert staging ping-pong, load buffers). Under WDDM every
cudaHostAlloc/cudaMallocHost buffer is mapped into the card's address space and counted as shared GPU memory
(proved on the 3070 by `--probe-pinned`; docs/LOG.md 2026-12-07 Track I). It is reported as `engine_pinned_mib`.

Usage:
    python tools/pc_bounds.py            # human-readable report
    python tools/pc_bounds.py --json     # machine-readable JSON for gateway/benchmarks (exit 1 when over a bound)
    python tools/pc_bounds.py --clean    # interactive [y/N] prompt for high-VRAM background apps
    python tools/pc_bounds.py --probe-pinned 1024   # GPU: pin N MiB with cudaHostAlloc, print the shared-usage delta
"""
import argparse
import json
import re
import subprocess
import sys


DESKTOP_VRAM_BOUND_MIB = 800.0
FREE_RAM_BOUND_GIB = 20.0
TEMP_BOUND_C = 80.0
SPILL_HEADROOM_MIB = 128.0   # adapter dedicated use within this of the card's total = WDDM is paging to shared RAM
ENGINE_APP = 'strata-poly'
PROTECTED_APPS = frozenset({
    'strata-poly', 'dwm', 'explorer', 'csrss', 'System', 'T3 Code (Nightly)',
    'ShellExperienceHost', 'StartMenuExperienceHost', 'TextInputHost', 'SearchHost',
})
NOWIN = 0x08000000 if sys.platform == 'win32' else 0


def _powershell(script: str, timeout: int = 20) -> str:
    return subprocess.check_output(['powershell', '-NoProfile', '-Command', script], text=True, timeout=timeout,
                                   creationflags=NOWIN).strip()


def query_gpu_summary() -> dict:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu',
         '--format=csv,noheader,nounits'],
        text=True, timeout=10, creationflags=NOWIN,
    ).strip().splitlines()[0]
    used, free, total, temp, util = [float(x.strip()) for x in out.split(',')]
    return {
        'vram_used_mib': used,
        'vram_free_mib': free,
        'vram_total_mib': total,
        'temp_c': temp,
        'util_pct': util,
    }


# One Get-Counter call: every process's and adapter's dedicated (VRAM) and shared (system RAM the card maps) usage,
# plus each pid's process name. Rows: {"p": counter path, "v": bytes}; names: {"<pid>": "<name>"}.
_WDDM_PS = (
    "$s = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage',"
    "'\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue)"
    ".CounterSamples | Where-Object { $_.CookedValue -gt 0 };"
    "$names = @{}; foreach ($r in $s) { if ($r.InstanceName -match 'pid_(\\d+)_') { $p = [int]$matches[1];"
    " if (-not $names.ContainsKey(\"$p\")) { $pr = Get-Process -Id $p -ErrorAction SilentlyContinue;"
    " $names[\"$p\"] = if ($pr) { $pr.ProcessName } else { 'System' } } } };"
    "@{ rows = @($s | ForEach-Object { @{ p = $_.Path; v = [double]$_.CookedValue } }); names = $names }"
    " | ConvertTo-Json -Compress -Depth 4"
)
_PROC_RE = re.compile(r'gpu process memory\(pid_(\d+)_(luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+\)\\(dedicated|shared) usage$')
_ADAPTER_RE = re.compile(r'gpu adapter memory\((luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+\)\\(dedicated|shared) usage$')


def summarize_wddm(rows: list[dict], names: dict, vram_total_mib: float) -> dict:
    """The NVIDIA adapter's (the one with the most dedicated use) dedicated/shared MiB, the engine's and every other
    app's, and whether the card is full enough that WDDM is paging allocations into shared RAM (a spill)."""
    adapters: dict[str, dict] = {}
    procs: dict[tuple[str, int], dict] = {}
    for row in rows or []:
        path, mib = str(row.get('p') or '').lower(), float(row.get('v') or 0) / 2**20
        if m := _PROC_RE.search(path):
            d = procs.setdefault((m.group(2), int(m.group(1))), {'dedicated': 0.0, 'shared': 0.0})
            d[m.group(3)] += mib
        elif m := _ADAPTER_RE.search(path):
            d = adapters.setdefault(m.group(1), {'dedicated': 0.0, 'shared': 0.0})
            d[m.group(2)] += mib
    if not adapters:
        return {'ok': False, 'error': 'no GPU Adapter Memory counters (not Windows/WDDM?)'}
    luid = max(adapters, key=lambda k: adapters[k]['dedicated'])
    apps: dict[str, dict] = {}
    for (pl, pid), d in procs.items():
        if pl != luid:
            continue
        a = apps.setdefault(str(names.get(str(pid)) or 'System'), {'dedicated_mib': 0.0, 'shared_mib': 0.0, 'pids': []})
        a['dedicated_mib'] += d['dedicated']
        a['shared_mib'] += d['shared']
        a['pids'].append(pid)
    engine = apps.get(ENGINE_APP, {'dedicated_mib': 0.0, 'shared_mib': 0.0})
    ad = adapters[luid]
    spill = vram_total_mib > 0 and ad['dedicated'] >= vram_total_mib - SPILL_HEADROOM_MIB
    others = sorted(({'app': k, 'dedicated_mib': round(v['dedicated_mib'], 1), 'shared_mib': round(v['shared_mib'], 1)}
                     for k, v in apps.items() if k != ENGINE_APP), key=lambda r: -r['shared_mib'])
    return {
        'ok': True,
        'luid': luid,
        'adapter_dedicated_mib': round(ad['dedicated'], 1),
        'adapter_shared_mib': round(ad['shared'], 1),
        'vram_total_mib': vram_total_mib,
        'vram_headroom_mib': round(vram_total_mib - ad['dedicated'], 1),
        'engine_dedicated_mib': round(engine['dedicated_mib'], 1),
        'engine_pinned_mib': round(engine['shared_mib'], 1),
        'spill': bool(spill),
        'spill_mib': round(ad['shared'], 1) if spill else 0.0,
        'top_shared_apps': others[:8],
        'top_vram_apps': sorted(others, key=lambda r: -r['dedicated_mib'])[:10],
    }


def query_wddm(vram_total_mib: float) -> dict:
    try:
        raw = _powershell(_WDDM_PS, timeout=30)
        data = json.loads(raw) if raw else {}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    rows = data.get('rows') or []
    return summarize_wddm(rows if isinstance(rows, list) else [rows], data.get('names') or {}, vram_total_mib)


def query_free_ram_gib() -> float:
    raw = _powershell("(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB", timeout=15)
    return round(float(raw), 2)


def evaluate(gpu: dict, wddm: dict, ram_free_gib: float) -> list[str]:
    """Every bound the PC is over, as one line each (empty: a local run may start)."""
    desktop_vram_mib = max(0.0, gpu['vram_used_mib'] - float(wddm.get('engine_dedicated_mib') or 0.0))
    violations = []
    if desktop_vram_mib > DESKTOP_VRAM_BOUND_MIB:
        violations.append(f'desktop VRAM {desktop_vram_mib:.0f} MiB > {DESKTOP_VRAM_BOUND_MIB:.0f} MiB bound')
    if ram_free_gib < FREE_RAM_BOUND_GIB:
        violations.append(f'free RAM {ram_free_gib:.1f} GiB < {FREE_RAM_BOUND_GIB:.0f} GiB bound')
    if gpu['temp_c'] > TEMP_BOUND_C:
        violations.append(f'GPU temp {gpu["temp_c"]:.0f} C > {TEMP_BOUND_C:.0f} C bound')
    if wddm.get('spill'):
        violations.append(f'WDDM spill: the card is full ({wddm["adapter_dedicated_mib"]:.0f}/{wddm["vram_total_mib"]:.0f} '
                          f'MiB), Windows is paging {wddm["spill_mib"]:.0f} MiB of graphics memory into system RAM')
    return violations


def collect() -> dict:
    gpu = query_gpu_summary()
    wddm = query_wddm(gpu['vram_total_mib'])
    ram_free_gib = query_free_ram_gib()
    violations = evaluate(gpu, wddm, ram_free_gib)
    return {
        'ok': not violations,
        'violations': violations,
        'bounds': {
            'desktop_vram_mib': DESKTOP_VRAM_BOUND_MIB,
            'free_ram_gib': FREE_RAM_BOUND_GIB,
            'temp_c': TEMP_BOUND_C,
            'wddm_spill_mib': 0,
        },
        'gpu': gpu,
        'wddm': wddm,
        'engine_vram_mib': wddm.get('engine_dedicated_mib', 0.0),
        'desktop_vram_mib': round(max(0.0, gpu['vram_used_mib'] - float(wddm.get('engine_dedicated_mib') or 0.0)), 1),
        'free_ram_gib': ram_free_gib,
    }


def process_wddm(pid: int) -> dict:
    """One process's dedicated and shared MiB on any adapter (for --probe-pinned and bench snapshots)."""
    ps = (f"$s = (Get-Counter '\\GPU Process Memory(pid_{int(pid)}_*)\\Dedicated Usage',"
          f"'\\GPU Process Memory(pid_{int(pid)}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
          "@{ d = ($s | ? Path -like '*dedicated*' | Measure-Object CookedValue -Sum).Sum;"
          " s = ($s | ? Path -like '*shared*' | Measure-Object CookedValue -Sum).Sum } | ConvertTo-Json -Compress")
    raw = json.loads(_powershell(ps) or '{}')
    return {'dedicated_mib': round(float(raw.get('d') or 0) / 2**20, 1),
            'shared_mib': round(float(raw.get('s') or 0) / 2**20, 1)}


def probe_pinned(mib: int) -> dict:
    """Pins `mib` MiB with cudaHostAlloc (no kernel runs) and reads this process's WDDM counters before and after:
    proves whether Windows counts pinned host memory as the card's "shared" memory. Uses the GPU: final-3070 only."""
    import ctypes
    import glob
    import os
    import time
    # the engine's own runtime (bench/ab_unified_poly.CUDA_BIN), else a CUDA toolkit
    roots = [os.path.join(os.environ.get('LOCALAPPDATA', ''), 'q4cuda', 'Library', 'bin')]
    if os.environ.get('CUDA_PATH'):
        roots.append(os.path.join(os.environ['CUDA_PATH'], 'bin'))
    dlls = [d for r in roots for d in sorted(glob.glob(os.path.join(r, 'cudart64_*.dll')))]
    if not dlls:
        raise RuntimeError(f'cudart64_*.dll not found in {roots}')
    rt = ctypes.CDLL(dlls[0])
    if rt.cudaFree(ctypes.c_void_p(0)) != 0:   # create the context
        raise RuntimeError('cudaFree(0) failed: no CUDA context')
    me = os.getpid()
    time.sleep(1.0)   # the counters refresh about once a second
    before = process_wddm(me)
    p = ctypes.c_void_p()
    rc = rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(mib << 20), ctypes.c_uint(0x02 | 0x01))   # Mapped|Portable
    if rc != 0:
        raise RuntimeError(f'cudaHostAlloc({mib} MiB) failed: error {rc}')
    ctypes.memset(p, 1, mib << 20)
    time.sleep(1.5)
    after = process_wddm(me)
    rt.cudaFreeHost(p)
    time.sleep(1.5)
    freed = process_wddm(me)
    return {'pinned_mib': mib, 'before': before, 'after': after, 'after_free': freed,
            'shared_delta_mib': round(after['shared_mib'] - before['shared_mib'], 1),
            'dedicated_delta_mib': round(after['dedicated_mib'] - before['dedicated_mib'], 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description='Check local PC bounds for a final RTX 3070 Qwen4 run.')
    parser.add_argument('--json', action='store_true', help='Print machine-readable JSON')
    parser.add_argument('--clean', action='store_true', help='Prompt [y/N] to close high-VRAM non-essential apps')
    parser.add_argument('--probe-pinned', type=int, metavar='MIB', default=0,
                        help='GPU: pin MIB MiB of host memory and report the WDDM shared-usage delta')
    args = parser.parse_args()
    if args.probe_pinned:
        print(json.dumps(probe_pinned(args.probe_pinned), indent=2))
        return 0
    data = collect()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0 if data['ok'] else 1

    w = data['wddm']
    status = 'OK' if data['ok'] else 'OVER BOUND'
    print(f"PC compute bounds: {status} | desktop VRAM {data['desktop_vram_mib']:.0f}/{DESKTOP_VRAM_BOUND_MIB:.0f} MiB "
          f"| free VRAM {data['gpu']['vram_free_mib']:.0f} MiB | free RAM {data['free_ram_gib']:.1f} GiB "
          f"| temp {data['gpu']['temp_c']:.0f} C")
    if w.get('ok'):
        print(f"WDDM: card {w['adapter_dedicated_mib']:.0f}/{w['vram_total_mib']:.0f} MiB dedicated, "
              f"{w['adapter_shared_mib']:.0f} MiB shared | spill {w['spill_mib']:.0f} MiB | engine "
              f"{w['engine_dedicated_mib']:.0f} MiB VRAM + {w['engine_pinned_mib']:.0f} MiB pinned host (by design)")
    else:
        print(f"WDDM counters unavailable: {w.get('error')}")
    for v in data['violations']:
        print(f"  ! {v}")

    if args.clean:
        apps = [{'app': a['app'], 'mib': a['dedicated_mib']} for a in w.get('top_vram_apps', [])]
        candidates = [a for a in apps if a['mib'] >= 50.0 and a['app'] not in PROTECTED_APPS]
        if not candidates:
            print("No non-essential desktop apps >= 50 MiB VRAM to close.")
            return 0
        for app in candidates:
            ans = input(f"Close {app['app']} ({app['mib']:.1f} MiB VRAM)? [y/N]: ").strip().lower()
            if ans == 'y':
                subprocess.run(['powershell', '-NoProfile', '-Command',
                                f'Stop-Process -Name "{app["app"]}" -Force -ErrorAction SilentlyContinue'],
                               check=False)
                print(f"  closed {app['app']}")
    return 0 if data['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
