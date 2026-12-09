#!/usr/bin/env python3
"""Fetch only some tensors of a remote GGUF into a sparse local copy, via HTTP Range.

The blk.40.* MTP head is 30 tensors / ~873 MiB inside a 38 GB Q8_0 shard. This writes a sparse file
of the full size holding just the header and the matching tensors, which GGUFReader (and therefore
`strip_ple_shard.py --splice-donor`) reads like the real file. Each fetched tensor can be checked
against the per-tensor SHA-256 list of an existing package manifest (`donor.prefix_tensors`).

  python fetch_gguf_tensors.py URL OUT.gguf --prefix blk.40. [--expect-manifest shard1.package.json] [--gguf-py DIR]
  python fetch_gguf_tensors.py URL OUT.gguf --exclude '^per_layer_token_embd[.]'   # every tensor but the PLE table
  ... --data-from URL2 --resume   # same layout, bytes from a faster copy; resume a partial OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strip_ple_shard import add_gguf_py  # noqa: E402


def http_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_into(url: str, path: str, start: int, length: int, tries: int = 40, dst: int | None = None) -> None:
    """Writes bytes [start, start+length) of url into path at dst (default: the same offset); a dropped
    connection resumes where it stopped."""
    dst = start if dst is None else dst
    done = 0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + done}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "r+b") as f:
                if r.status != 206:
                    raise IOError(f"expected 206 for {start + done}+{length - done}, got {r.status}")
                f.seek(dst + done)
                while chunk := r.read(8 << 20):
                    f.write(chunk)
                    done += len(chunk)
            if done != length:
                raise IOError(f"short read at {start}: {done}/{length}")
            return
        except (OSError, IOError) as exc:
            if attempt == tries - 1:
                raise
            print(f"[fetch] {start}+{length}: {exc!r}, resuming at {done} (retry {attempt + 1})", flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--exclude", default=None, help="skip tensors whose name matches this regex")
    ap.add_argument("--expect-manifest", help="package.json whose donor.prefix_tensors hold expected tensor_sha256")
    ap.add_argument("--gguf-py", default=None)
    ap.add_argument("--header-mib", type=int, default=64)
    ap.add_argument("--data-from", help="take tensor bytes from this GGUF instead (same tensors, other metadata, "
                                        "e.g. a faster re-upload); the layout stays URL's, so check the file hash")
    ap.add_argument("--resume", action="store_true",
                    help="keep an existing OUT of the right size and skip tensors whose first and last 4 KiB are set")
    a = ap.parse_args()

    add_gguf_py(a.gguf_py)
    import gguf

    def read_header(url, out):
        size = http_size(url)
        if not (a.resume and os.path.exists(out) and os.path.getsize(out) == size):
            with open(out, "wb") as f:
                f.truncate(size)
        header = min(size, a.header_mib << 20)
        while True:
            fetch_into(url, out, 0, header)
            try:
                return size, gguf.GGUFReader(out)
            except Exception as exc:  # header longer than what we fetched
                if header >= size:
                    raise
                print(f"[fetch] header > {header >> 20} MiB ({exc}); doubling", flush=True)
                header = min(size, header * 2)

    size, reader = read_header(a.url, a.out)
    skip = re.compile(a.exclude) if a.exclude else None
    picked = lambda name: name.startswith(a.prefix) and not (skip and skip.search(name))  # noqa: E731
    want = [t for t in reader.tensors if picked(t.name)]
    if not want:
        raise SystemExit(f"no tensors with prefix {a.prefix!r} in {a.url}")
    src_url, src_off = a.url, {t.name: (int(t.data_offset), int(t.n_bytes)) for t in want}
    if a.data_from:
        _, src = read_header(a.data_from, a.out + ".src-header")
        src_url, src_off = a.data_from, {t.name: (int(t.data_offset), int(t.n_bytes)) for t in src.tensors}
        del src
        os.remove(a.out + ".src-header")
    spans = []
    with open(a.out, "rb") as f:
        for t in want:
            off, n = int(t.data_offset), int(t.n_bytes)
            if src_off.get(t.name, (0, -1))[1] != n:
                raise SystemExit(f"{t.name}: {n} bytes here, {src_off.get(t.name)} in {src_url}")
            if a.resume:
                f.seek(off)
                head = f.read(4096)
                f.seek(off + n - min(n, 4096))
                if any(head) and any(f.read(4096)):
                    continue
            spans.append((t.name, src_off[t.name][0], off, n))
    del reader
    total = sum(s[3] for s in spans)
    print(f"[fetch] {len(spans)} tensors, {total / 2**20:.1f} MiB of {size / 2**30:.2f} GiB from {src_url}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda s: fetch_into(src_url, a.out, s[1], s[3], dst=s[2]), spans))

    reader = gguf.GGUFReader(a.out)
    got = {t.name: hashlib.sha256(t.data.tobytes()).hexdigest() for t in reader.tensors if picked(t.name)} \
        if a.expect_manifest else {}
    if a.expect_manifest:
        exp = {d["name"]: d["tensor_sha256"] for d in json.load(open(a.expect_manifest))["donor"]["prefix_tensors"]}
        bad = sorted(n for n in exp if got.get(n) != exp[n]) + sorted(set(got) - set(exp))
        if bad:
            raise SystemExit(f"[fetch] tensor SHA-256 mismatch for {len(bad)}: {bad[:5]}")
        print(f"[fetch] all {len(exp)} {a.prefix}* tensors match {a.expect_manifest}", flush=True)
    print(f"[fetch] DONE {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
