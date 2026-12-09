#!/usr/bin/env python3
"""Layer-by-layer parity of two runs on the same tokens: llama.cpp dumps (`llama-parity-dump`, *.f32) and/or HF
reference dumps (`hf_ref.py run`, *.npy). Prints relative error and cosine per layer output, and full-vocab KL /
top-1 agreement on the logits; with --teacher it also scores each run against a cached KL-heal teacher chunk
(top-64 + tail, the exact loss the trainer reported).

  compare.py --run llama=DIR --run hf_bf16=DIR [--run ...] [--ref llama] [--teacher topk/part_000 --chunk 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(dirp, name, n_tok):
    d = Path(dirp)
    if (d / f"{name}.npy").exists():
        return np.load(d / f"{name}.npy").reshape(n_tok, -1)
    p = d / f"{name}.f32"
    if not p.exists():
        return None
    raw = np.fromfile(p, dtype=np.uint8)
    return raw[32:].view(np.float32).reshape(n_tok, -1)


def log_softmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl_rows(lp, lq):
    return (np.exp(lp) * (lp - lq)).sum(-1)


def topk_kl(logits, ids, t_logp, t_tail):
    lq = log_softmax(logits.astype(np.float64))
    lq_k = np.take_along_axis(lq, ids, 1)
    kl = (np.exp(t_logp) * (t_logp - lq_k)).sum(-1)
    p_tail = np.exp(t_tail)
    q_tail = np.clip(1 - np.exp(lq_k).sum(-1), 1e-30, None)
    return kl + np.where(p_tail > 0, p_tail * (t_tail - np.log(q_tail)), 0.0)


def n_tokens(dirp):
    d = Path(dirp)
    if (d / "logits.npy").exists():
        return np.load(d / "logits.npy", mmap_mode="r").shape[0]
    ne = np.fromfile(d / "logits.f32", dtype=np.int64, count=4)
    return int(ne[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=DIR")
    ap.add_argument("--ref", help="label every other run is compared with (default: the first)")
    ap.add_argument("--teacher", help="KL-heal top-k part dir (tokens/ids/logp/tail .npy)")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--json", help="write the numbers here too")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    ref = a.ref or next(iter(runs))
    n = n_tokens(runs[ref])
    report = {"n_tokens": n, "ref": ref, "layers": {}, "logits": {}, "teacher": {}}
    names = ["hc_init"] + [f"l_last-{i}" for i in range(a.layers)] + ["result_norm"]
    for label, d in runs.items():
        if label == ref:
            continue
        print(f"== {label} vs {ref}")
        rows = []
        for nm in names:
            x, y = load(d, nm, n), load(runs[ref], nm, n)
            if x is None or y is None:
                continue
            rel = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))
            cos = float((x * y).sum() / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30))
            rows.append({"tensor": nm, "rel_err": rel, "cos": cos, "max_abs": float(np.abs(x - y).max())})
            print(f"  {nm:14s} rel_err {rel:.5f}  cos {cos:.6f}  max|d| {rows[-1]['max_abs']:.4g}")
        report["layers"][label] = rows
        lx, ly = log_softmax(load(d, "logits", n).astype(np.float64)), log_softmax(load(runs[ref], "logits", n).astype(np.float64))
        kl = kl_rows(ly, lx)
        top1 = float((lx.argmax(-1) == ly.argmax(-1)).mean())
        half = slice(n // 2, n - 1)
        report["logits"][label] = {"kl_mean_all": float(kl.mean()), "kl_mean_second_half": float(kl[half].mean()),
                                   "same_top1_all": top1,
                                   "same_top1_second_half": float((lx[half].argmax(-1) == ly[half].argmax(-1)).mean())}
        print(f"  logits: KL({ref}||{label}) all {kl.mean():.5f} / 2nd half {kl[half].mean():.5f}; "
              f"same top-1 {top1 * 100:.2f}%")
    if a.teacher:
        t = Path(a.teacher)
        meta = json.loads((t / "meta.json").read_text())
        ids, lp, tail = (np.load(t / f"{k}.npy", mmap_mode="r")[a.chunk] for k in ("ids", "logp", "tail"))
        first = meta["first"]
        for label, d in runs.items():
            lg = load(d, "logits", n)[first:meta["n_ctx"] - 1]
            kl = topk_kl(lg, np.asarray(ids), np.asarray(lp), np.asarray(tail))
            t1 = float((lg.argmax(-1) == np.asarray(ids)[:, 0]).mean())
            report["teacher"][label] = {"topk_kl": float(kl.mean()), "top1": t1}
            print(f"teacher chunk {a.chunk}: {label:12s} top-64+tail KL {kl.mean():.5f}  top-1 {t1 * 100:.2f}%")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
