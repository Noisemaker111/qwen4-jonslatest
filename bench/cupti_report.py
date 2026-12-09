"""Summarize a cupti_trace.dll recording (bench/decode_probe.py --cupti) over one turn's decode: the time from its first
token to its last, per generated token.  GPU busy (union of kernels+copies), kernels by name, copies by kind, kernel
launches inside/outside CUDA Graphs, and host time in runtime syncs.

  python bench/cupti_report.py bench/logs/decode_probe/<stem>.json [--turn 1] [--top 30]
"""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

ROW = struct.Struct("<IIQQQII")
COPY = {1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA", 6: "AtoD", 7: "DtoA", 8: "DtoD", 9: "HtoH", 10: "PtoP"}


def load(path: Path):
    rows, clocks = [], []
    data = path.read_bytes()
    for off in range(0, len(data) - len(data) % ROW.size, ROW.size):
        r = ROW.unpack_from(data, off)
        if r[0] == 0:
            clocks.append(r)
        elif r[3] >= r[2]:   # CUPTI leaves a copy it never saw end at end 0
            rows.append(r)
    names = {}
    np = Path(str(path) + ".names")
    if np.exists():
        for line in np.read_text(encoding="utf-8", errors="replace").splitlines():
            i, _, n = line.partition("\t")
            if i.isdigit():
                names[int(i)] = n
    return rows, clocks, names


def union(iv):
    iv.sort()
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        elif e > ce:
            ce = e
    if cs is not None:
        tot += ce - cs
    return tot


def short(n: str) -> str:
    n = n.replace("strata::kernels::", "").replace("strata::poly::", "").replace("(anonymous namespace)::", "")
    return n[:110]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe_json", type=Path)
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    rec = json.loads(a.probe_json.read_text(encoding="utf-8"))
    turn = rec["turns"][a.turn - 1]
    rows, clocks, names = load(a.probe_json.with_suffix(".cupti"))
    c_ts, qpc, freq = clocks[0][2], clocks[0][3], clocks[0][4]

    def to_ns(perf_s):   # perf_counter seconds (QPC) -> CUPTI ns
        return int(c_ts + (perf_s * freq - qpc) * 1e9 / freq)

    st = turn["stamps_s"]
    t0 = to_ns(turn["start_perf_counter"] + st[0])
    t1 = to_ns(turn["start_perf_counter"] + st[-1])
    ntok = len(st) - 1
    span_ms = (t1 - t0) / 1e6
    win = [r for r in rows if r[2] >= t0 and r[3] <= t1]
    gpu = [(r[2], r[3]) for r in win if r[0] in (1, 2, 3)]
    busy_ms = union(gpu) / 1e6
    kern = defaultdict(lambda: [0, 0])
    graph_k = plain_k = 0
    copies = defaultdict(lambda: [0, 0, 0])
    api = defaultdict(lambda: [0, 0])
    for r in win:
        if r[0] == 1:
            k = kern[names.get(r[1], str(r[1]))]
            k[0] += 1
            k[1] += r[3] - r[2]
            graph_k += r[6] != 0
            plain_k += r[6] == 0
        elif r[0] in (2, 3):
            c = copies["memset" if r[0] == 3 else COPY.get(r[1], str(r[1]))]
            c[0] += 1
            c[1] += r[4]
            c[2] += r[3] - r[2]
        elif r[0] == 4:
            x = api[names.get(r[1], str(r[1]))]
            x[0] += 1
            x[1] += r[3] - r[2]
    kern_ms = sum(v[1] for v in kern.values()) / 1e6
    print(f"turn {a.turn}: {ntok} tokens after the first in {span_ms:.1f} ms = {1000 * ntok / span_ms:.1f} tok/s "
          f"({span_ms / ntok:.2f} ms/token); accept {turn.get('accept_pct')}%, VRAM hits {turn.get('vram_hit_pct')}%")
    print(f"GPU busy {busy_ms / ntok:.2f} ms/token ({100 * busy_ms / span_ms:.0f}%), idle {(span_ms - busy_ms) / ntok:.2f} ms/token; "
          f"kernel time {kern_ms / ntok:.2f} ms/token; launches/token: {graph_k / ntok:.0f} in graphs, {plain_k / ntok:.0f} plain")
    print("copies per token:")
    for k, (n, b, ns) in sorted(copies.items(), key=lambda x: -x[1][2]):
        print(f"  {k:7s} {n / ntok:7.1f} x  {b / ntok / 2**20:8.2f} MiB  {ns / 1e6 / ntok:6.3f} ms")
    print(f"top kernels (ms/token, launches/token, us/launch):")
    for name, (n, ns) in sorted(kern.items(), key=lambda x: -x[1][1])[:a.top]:
        print(f"  {ns / 1e6 / ntok:6.3f}  {n / ntok:6.1f}  {ns / 1e3 / n:7.1f}  {short(name)}")
    if api:
        print("host runtime calls (ms/token, calls/token):")
        for name, (n, ns) in sorted(api.items(), key=lambda x: -x[1][1])[:15]:
            print(f"  {ns / 1e6 / ntok:6.3f}  {n / ntok:7.1f}  {name}")


if __name__ == "__main__":
    main()
