"""Puts the model's weights back in Windows' file cache at the drive's full speed before the gateway calls the model
ready. The engine maps the experts it keeps in RAM from the model file, so a load does not read them; when another
tenant's RAM use (an ARK client, a RAM bench) has pushed them out of the cache, the first prompt after the reload
faults ~15 GB back in page by page at 0.2-0.8 GB/s with the card idle (2026-12-09 3:06 AM: warm start 19 s for 0
tokens, a +5 s chat 23.8 s to first reasoning vs 7.3 s at +150 s). Large reads from several threads go at the drive's
1.4-1.9 GB/s; the engine's mapping uses the same cached pages, so this costs no extra RAM.
Only chunks out of the cache are read (timed 4 KiB probes at random pages): a cached 20.5 GB shard is checked in ~0.1 s.
  python tools/qwen4-gateway/file_warm.py <file>...   (prints bytes read, seconds, GB/s)"""
import os
import random
import sys
import threading
import time

CHUNK = 8 << 20
THREADS = 6
# a 4 KiB read the file cache answers takes ~9 us (median, 2,446 probes of a cached 20.5 GB shard: 45 ms in all); one
# the SN350 answers 160-420 us (2026-12-09): a chunk with a probe over this is read back
COLD_US = 60.0


def cold_chunks(paths, chunk: int = CHUNK) -> list:
    """(path, offset) of every chunk out of Windows' file cache, judged by timing a 4 KiB read at two random pages of it.
    Random, never fixed: a probe puts its own pages back in the cache, so fixed pages outlive their neighbours and the next
    probe calls a cold chunk warm (2026-12-09 6:00 AM: a 100% dropped PLE shard judged 0.3 of 42.3 GB out of RAM)."""
    out, page = [], memoryview(bytearray(4096))
    for p in paths:
        size = os.path.getsize(p)
        with open(p, "rb", buffering=0) as f:
            for off in range(0, size, chunk):
                pages = max((min(chunk, size - off)) // 4096, 1)
                for at in (off + 4096 * random.randrange(pages), off + 4096 * random.randrange(pages)):
                    f.seek(min(at, max(size - 4096, 0)))
                    t = time.perf_counter()
                    f.readinto(page)
                    if (time.perf_counter() - t) * 1e6 > COLD_US:
                        out.append((p, off))
                        break
    return out


def warm(paths, threads: int = THREADS, chunk: int = CHUNK, stop: threading.Event | None = None) -> dict:
    """reads back the chunks of `paths` that are out of the file cache, `threads` readers taking them in turn; returns
    total and read bytes, seconds (probe included) and GB/s of the read"""
    t0 = time.perf_counter()
    total = sum(os.path.getsize(p) for p in paths)
    jobs = cold_chunks(paths, chunk)
    probe_s = time.perf_counter() - t0
    lock, nxt, done = threading.Lock(), [0], [0]

    def reader():
        handles = {}
        view = memoryview(bytearray(chunk))
        try:
            while not (stop and stop.is_set()):
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= len(jobs):
                    return
                p, off = jobs[i]
                f = handles.get(p) or handles.setdefault(p, open(p, "rb", buffering=0))
                f.seek(off)
                n = f.readinto(view)
                with lock:
                    done[0] += n or 0
        finally:
            for f in handles.values():
                f.close()
    ts = [threading.Thread(target=reader, daemon=True, name="file-warm") for _ in range(min(threads, len(jobs)))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    s = time.perf_counter() - t0
    read_s = s - probe_s
    return {"total_bytes": total, "bytes": done[0], "probe_s": round(probe_s, 2), "seconds": round(s, 2),
            "gb_s": round(done[0] / read_s / 1e9, 2) if read_s > 0 and done[0] else None,
            "stopped": bool(stop and stop.is_set())}


if __name__ == "__main__":
    print(warm(sys.argv[1:]))
