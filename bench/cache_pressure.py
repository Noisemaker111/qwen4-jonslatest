"""How much of the model leaves Windows' file cache when another program takes RAM (a game, a build, a RAM bench):
Windows drops cached file pages only on demand, lowest memory priority first, and the gateway (Task Scheduler: memory
priority 2) caches the model at 2 while a game's pages sit at 5. Reads shard 2 (the PLE table) back at memory priority 2
as the gateway's engine would, then a child takes N GB (touched, then held while measured) for each N, and the cold share
of both shards is measured after each (two random 4 KiB pages an 8 MiB chunk, tools/qwen4-gateway/file_warm.py).
No GPU; the gateway may stay loaded (its engine's mapped pages count as they do in real use).
  python bench/cache_pressure.py [--take 8,16] [--mem-priority 2]   -> bench/logs/cache_pressure/<time>.json"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'qwen4-gateway'))
import file_warm  # noqa: E402
import psutil  # noqa: E402

DIR = os.path.join(ROOT, 'models', 'qwen4-obliterated', 'UD-IQ4_XS-Q8PLE')
SHARDS = [os.path.join(DIR, f'Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-0000{i}-of-00002.gguf') for i in (1, 2)]
HOLD = ("import sys, time\n"
        "b = bytearray(int(sys.argv[1]) << 30)\n"
        "for i in range(0, len(b), 4096): b[i] = 1\n"
        "print('held', flush=True)\n"
        "sys.stdin.read()\n")


def mem_priority(level: int):
    class MPI(ctypes.Structure):
        _fields_ = [('MemoryPriority', ctypes.c_ulong)]
    k = ctypes.WinDLL('kernel32')
    k.SetProcessInformation(ctypes.c_void_p(-1), 0, ctypes.byref(MPI(level)), ctypes.sizeof(MPI))   # ProcessMemoryPriority


def cold_gb() -> dict:
    out = {}
    for p in SHARDS:
        n = len(file_warm.cold_chunks([p]))
        out[os.path.basename(p)[-19:-5]] = round(n * file_warm.CHUNK / 1e9, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--take', default='8,16', help='GB another program takes, one step each (cumulative holds)')
    ap.add_argument('--mem-priority', type=int, default=2, help="the page priority the model is cached at (gateway: 2)")
    a = ap.parse_args()
    mem_priority(a.mem_priority)
    rec = {'at': time.strftime('%Y-%m-%d %I:%M:%S %p'), 'mem_priority': a.mem_priority, 'steps': []}
    t0 = time.perf_counter()
    rec['read_back'] = file_warm.warm(SHARDS, threads=12)
    rec['read_back_s'] = round(time.perf_counter() - t0, 1)
    step = lambda took: {'took_gb': took, 'available_gib': round(psutil.virtual_memory().available / 2**30, 1),
                         'cold_gb': cold_gb()}
    rec['steps'].append(step(0))
    print(json.dumps(rec['steps'][-1]), flush=True)
    holders = []
    try:
        took = 0
        for n in [int(x) for x in a.take.split(',')]:
            if psutil.virtual_memory().available / 2**30 - (n - took) < 20:
                print(f'stop: {n} GB would leave under 20 GiB available (PC bound)', flush=True)
                break
            h = subprocess.Popen([sys.executable, '-c', HOLD, str(n - took)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 text=True)
            h.stdout.readline()
            holders.append(h)
            took = n
            rec['steps'].append(step(took))
            print(json.dumps(rec['steps'][-1]), flush=True)
    finally:
        for h in holders:
            h.kill()
    time.sleep(1.0)
    rec['steps'].append({**step(0), 'released': True})
    out = os.path.join(ROOT, 'bench', 'logs', 'cache_pressure')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, time.strftime('%Y%m%d-%H%M%S') + '.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=1)
    print(path)


if __name__ == '__main__':
    main()
