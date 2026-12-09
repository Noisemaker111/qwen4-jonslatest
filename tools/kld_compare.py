#!/usr/bin/env python3
"""Score one cached `llama-perplexity --kl-divergence-base` file against another, with no model run.

Two bases made on the same corpus by different numeric paths (CUDA vs CPU, another -ub, another quant) give the
same numbers `llama-perplexity --kl-divergence` would print for the second model against the first: mean KLD
(base || other), its median / p99, and Same top p (share of positions whose top-1 token matches).

  python tools/kld_compare.py BASE.kld OTHER.kld [--chunks N] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            raise SystemExit(f"{path} is not a --kl-divergence-base file")
        n_ctx, n_vocab, n_chunk = (int(x) for x in np.frombuffer(f.read(12), dtype=np.int32))
        tokens = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype=np.int32).reshape(n_chunk, n_ctx)
        off = f.tell()
    return {"n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk, "tokens": tokens, "offset": off,
            "rows": n_ctx - 1 - n_ctx // 2, "nv": 2 * ((n_vocab + 1) // 2) + 4}


def chunks(path, h, n):
    per = h["rows"] * h["nv"]
    with open(path, "rb") as f:
        f.seek(h["offset"])
        for _ in range(n):
            raw = np.frombuffer(f.read(per * 2), dtype=np.uint16).reshape(h["rows"], h["nv"])
            sm = raw[:, :4].copy().view(np.float32)
            yield sm[:, 1:2] + sm[:, 0:1] * raw[:, 4:4 + h["n_vocab"]].astype(np.float32)


def norm(lp):
    m = lp.max(-1, keepdims=True)
    return lp - (m + np.log(np.exp(lp - m).sum(-1, keepdims=True)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("other")
    ap.add_argument("--chunks", type=int, default=0, help="first N chunks only (default: all)")
    ap.add_argument("--json")
    a = ap.parse_args()
    hb, ho = header(a.base), header(a.other)
    for k in ("n_ctx", "n_vocab"):
        if hb[k] != ho[k]:
            raise SystemExit(f"{k} differs: {hb[k]} vs {ho[k]}")
    n = min(hb["n_chunk"], ho["n_chunk"])
    n = min(n, a.chunks) if a.chunks else n
    if not np.array_equal(hb["tokens"][:n], ho["tokens"][:n]):
        raise SystemExit("token ids differ: the two files were not made on the same corpus")
    t0 = time.time()
    kls, same = [], []
    for c, (lb, lo) in enumerate(zip(chunks(a.base, hb, n), chunks(a.other, ho, n))):
        lb, lo = norm(lb.astype(np.float64)), norm(lo.astype(np.float64))
        kls.append((np.exp(lb) * (lb - lo)).sum(-1))
        same.append(lb.argmax(-1) == lo.argmax(-1))
        print(f"chunk {c + 1}/{n}: KLD {np.concatenate(kls).mean():.6f}  same top p "
              f"{np.concatenate(same).mean() * 100:.3f}%", file=sys.stderr, flush=True)
    kl, sm = np.concatenate(kls), np.concatenate(same)
    out = {"base": Path(a.base).name, "other": Path(a.other).name, "chunks": n, "positions": int(kl.size),
           "kld_mean": float(kl.mean()), "kld_stderr": float(kl.std(ddof=1) / np.sqrt(kl.size)),
           "kld_median": float(np.median(kl)), "kld_p99": float(np.percentile(kl, 99)),
           "kld_max": float(kl.max()), "same_top_p": float(sm.mean() * 100),
           "same_top_p_stderr": float(np.sqrt(sm.mean() * (1 - sm.mean()) / sm.size) * 100),
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
