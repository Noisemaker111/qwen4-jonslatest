#!/usr/bin/env python3
"""Fetch part of a sharded HF safetensors checkpoint into sparse local files of the full size, via HTTP Range.

Each local shard has the real header and the real bytes of the chosen tensors; everything else is a hole that
reads as zeros. safetensors / safe_open read it like the original, so a checkpoint whose 41 GB n-gram PLE table
would not fit next to a Q8_0 GGUF can still run: fetch every text tensor, then only the PLE rows that the
tokens being tested look up (`rows` mode).

  python fetch_safetensors_subset.py tensors REPO REV OUT_DIR [--exclude REGEX] [--threads 8]
  python fetch_safetensors_subset.py rows    REPO REV OUT_DIR --rows rows.json   # {"tensor name": [row, ...]}
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SMALL_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
               "model.safetensors.index.json")


def url_of(repo, rev, name):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_CDN = {}


def cdn(url, refresh=False):
    """The storage URL huggingface.co redirects `url` to. HF rate-limits the redirect (3,000 per 5 min), not the
    storage behind it, so many small ranges go straight to the storage URL; it is re-resolved when it expires."""
    for t in range(60):
        if not (refresh or url not in _CDN or time.time() - _CDN[url][1] > 1800):
            break
        try:
            urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, method="HEAD"), timeout=60)
            _CDN[url] = (url, time.time())  # served directly, no redirect
        except urllib.error.HTTPError as e:
            if e.code == 429:  # the redirect quota resets every 5 minutes
                print(f"resolve {url.rsplit('/', 1)[-1]}: 429, waiting", file=sys.stderr, flush=True)
                time.sleep(15)
                continue
            if e.code not in (301, 302, 303, 307, 308):
                raise
            _CDN[url] = (urllib.parse.urljoin(url, e.headers["Location"]), time.time())
        refresh = False
    return _CDN[url][0]


def get_range(url, start, length, tries=40):
    expired = False
    for t in range(tries):
        try:
            req = urllib.request.Request(cdn(url, refresh=expired), headers={"Range": f"bytes={start}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"expected 206, got {r.status}")
                data = r.read()
            if len(data) != length:
                raise IOError(f"short read {len(data)}/{length}")
            return data
        except Exception as e:  # network blips: retry with backoff, give up after `tries`
            if t == tries - 1:
                raise
            expired = isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 410)
            print(f"retry {url.rsplit('/', 1)[-1]}@{start}: {e!r}", file=sys.stderr, flush=True)
            time.sleep(min(30, 2 * (t + 1)))


def http_size(url):
    with urllib.request.urlopen(urllib.request.Request(cdn(url), method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def read_header(url):
    n = struct.unpack("<Q", get_range(url, 0, 8))[0]
    raw = get_range(url, 8, n)
    return n, raw, json.loads(raw)


def ensure_shard(url, path):
    """Sparse full-size file with the real header; returns (header dict, data start offset)."""
    n, raw, hdr = read_header(url)
    size = http_size(url)
    if not path.exists() or path.stat().st_size != size:
        with open(path, "wb") as f:
            f.truncate(size)
            f.write(struct.pack("<Q", n))
            f.write(raw)
    return hdr, 8 + n


def coalesce(ranges, gap=1 << 20, max_len=256 << 20):
    out = []
    for a, b in sorted(ranges):
        if out and a - out[-1][1] <= gap and b - out[-1][0] <= max_len:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def fetch_ranges(url, path, ranges, threads, label):
    total = sum(b - a for a, b in ranges)
    done = [0]
    t0 = time.time()

    def one(r):
        a, b = r
        pos = a
        while pos < b:
            n = min(64 << 20, b - pos)
            data = get_range(url, pos, n)
            with open(path, "r+b") as f:
                f.seek(pos)
                f.write(data)
            pos += n
            done[0] += n
        return b - a

    with ThreadPoolExecutor(threads) as ex:
        for _ in ex.map(one, ranges):
            mb = done[0] / 1e6
            print(f"[{label}] {mb / 1e3:.2f}/{total / 1e9:.2f} GB {mb / max(time.time() - t0, 1e-3):.0f} MB/s",
                  flush=True)
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tensors", "rows"])
    ap.add_argument("repo")
    ap.add_argument("rev")
    ap.add_argument("out")
    ap.add_argument("--exclude", default=r"ngram_embedding\.shard_|^model\.visual\.")
    ap.add_argument("--rows", help="rows mode: JSON {tensor name: [row indices]}")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        p = out / name
        if p.exists() and p.stat().st_size:
            continue
        try:
            urllib.request.urlretrieve(cdn(url_of(a.repo, a.rev, name)), p)
        except urllib.error.HTTPError as e:
            if name == "model.safetensors.index.json":
                raise
            p.unlink(missing_ok=True)
            print(f"{name}: HTTP {e.code} from {a.repo}@{a.rev[:12]}, skipped", flush=True)
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = {}
    if a.mode == "tensors":
        ex = re.compile(a.exclude)
        for k, s in wm.items():
            if not ex.search(k):
                by_shard.setdefault(s, {})[k] = None
    else:
        for k, rows in json.loads(Path(a.rows).read_text()).items():
            by_shard.setdefault(wm[k], {})[k] = sorted(set(int(r) for r in rows))
    grand = 0
    t0 = time.time()
    for shard, want in sorted(by_shard.items()):
        url = url_of(a.repo, a.rev, shard)
        hdr, base = ensure_shard(url, out / shard)
        ranges = []
        for k, rows in want.items():
            info = hdr[k]
            s, e = info["data_offsets"]
            if rows is None:
                ranges.append((base + s, base + e))
                continue
            shape = info["shape"]
            row_bytes = (e - s) // shape[0]
            with open(out / shard, "rb") as fh:  # rows already on disk (an earlier, interrupted run) are kept
                for r in rows:
                    fh.seek(base + s + r * row_bytes)
                    if not any(fh.read(row_bytes)):
                        ranges.append((base + s + r * row_bytes, base + s + (r + 1) * row_bytes))
        merged = coalesce(ranges, gap=(1 << 20) if a.mode == "tensors" else 4096)
        grand += fetch_ranges(url, out / shard, merged, a.threads, shard)
    print(json.dumps({"mode": a.mode, "bytes": grand, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
