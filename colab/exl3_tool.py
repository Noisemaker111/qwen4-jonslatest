#!/usr/bin/env python3
"""EXL3 models against the project's yardstick, on the Colab VM (colab/job_exl3_mul1_a100.sh).

  kld       --model DIR --base Q8.kld --out results.json
      Runs the EXL3 model on the exact token chunks stored in a `llama-perplexity --kl-divergence-base` file (the
      pinned 32 x 512 Q8_0 gate) and scores it with llama.cpp's own formulas (KLD over base log-probs > -16, same
      top token, NLL of the next token), so the numbers compare 1:1 with every GGUF row in bench/runs.jsonl. Also
      prints llama.cpp-style "Mean    KLD" / "Same top p" lines for lib_job.sh's kld_line.
  manifest  --model DIR --out manifest.json
      SHA-256 of every file plus the full tensor layout (safetensors headers: dtype, shape, byte span) and the
      quantization config (codebook, per-tensor bits), which is what a PolyStrata EXL3_MUL1 loader reads.
"""
from __future__ import annotations

import argparse, json, math, struct, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def cmd_kld(a):
    import torch
    from qah_kl_heal import kl_base_header, kl_base_chunks
    from exllamav3 import model_init

    h = kl_base_header(a.base)
    n_ctx, n_vocab, first = h["n_ctx"], h["n_vocab"], h["first"]
    chunks = h["n_chunk"] if not a.chunks else min(a.chunks, h["n_chunk"])
    p = argparse.ArgumentParser()
    model_init.add_args(p, cache=False)
    margs = p.parse_args(["-m", a.model] + (["-ngr"] if a.ngram_ram else []))
    t0 = time.time()
    model, config, _, _tok = model_init.init(margs, load_tokenizer=True, override_dynamic_seq_len=n_ctx,
                                             max_output_size=n_ctx, max_output_factor=5)
    load_s = time.time() - t0
    bpw_layer, bpw_head, vram_bits = model.get_storage_info()
    dev = "cuda:0"
    s = dict(kld=0.0, kld2=0.0, nll=0.0, nll_base=0.0, same=0, top5=0, count=0)
    klds = []
    t1 = time.time()
    with torch.inference_mode():
        for c, base in enumerate(kl_base_chunks(a.base, h)):
            if c >= chunks:
                break
            ids = torch.from_numpy(h["tokens"][c].astype("int64"))[None]   # add_bos is false for this GGUF
            logits = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0, first:n_ctx - 1, :n_vocab].float().to(dev)
            logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
            b = torch.from_numpy(base).to(dev)
            tgt = torch.from_numpy(h["tokens"][c][first + 1:n_ctx].astype("int64")).to(dev)
            pb = torch.where(b > -16.0, b.exp(), torch.zeros_like(b))
            kl = (pb * (b - logp)).sum(-1).double()
            s["kld"] += kl.sum().item(); s["kld2"] += (kl * kl).sum().item(); klds.append(kl.cpu())
            s["nll"] += -logp.gather(1, tgt[:, None]).sum().item()
            s["nll_base"] += -b.gather(1, tgt[:, None]).sum().item()
            top_b = b.argmax(-1)
            s["same"] += (logits.argmax(-1) == top_b).sum().item()
            s["top5"] += (logits.topk(5, dim=-1).indices == top_b[:, None]).any(-1).sum().item()
            s["count"] += kl.numel()
            print(f"[{c + 1}/{chunks}] KLD {s['kld'] / s['count']:.6f} same {100 * s['same'] / s['count']:.3f}%", flush=True)
    n = s["count"]
    mean = s["kld"] / n
    sd = math.sqrt(max(s["kld2"] / n - mean * mean, 0.0) / (n - 1))
    same = s["same"] / n
    allk = torch.cat(klds).sort().values
    q = lambda f: allk[min(len(allk) - 1, int(f * len(allk)))].item()
    out = {
        "model": a.model, "base": a.base, "base_sha256": sha256(a.base), "n_ctx": n_ctx, "chunks": chunks,
        "positions": n, "mean_kld": mean, "mean_kld_se": sd, "median_kld": q(0.5), "p99_kld": q(0.99),
        "max_kld": allk[-1].item(), "same_top_p": 100 * same,
        "same_top_p_se": 100 * math.sqrt(same * (1 - same) / (n - 1)),
        "teacher_top1_in_top5": 100 * s["top5"] / n,
        "ppl": math.exp(s["nll"] / n), "ppl_base": math.exp(s["nll_base"] / n),
        "bpw_layer": bpw_layer, "bpw_head": bpw_head, "vram_gib": vram_bits / 8 / 2**30,
        "load_s": round(load_s, 2), "score_s": round(time.time() - t1, 2),
    }
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"Mean    KLD: {mean:10.6f} ± {sd:10.6f}")
    print(f"Same top p: {100 * same:6.3f} ± {out['same_top_p_se']:5.3f} %")
    print(json.dumps(out, indent=2))


def sha256(path):
    from milestone import sha256_file  # the shared `<file>.sha256` sidecar cache
    return sha256_file(Path(path))


def safetensors_layout(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None)
    tensors = {k: {"dtype": v["dtype"], "shape": v["shape"], "offsets": [8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1]]}
               for k, v in hdr.items()}
    return meta, tensors


def cmd_manifest(a):
    root = Path(a.model)
    files, layout = {}, {}
    for p in sorted(x for x in root.rglob("*") if x.is_file() and not x.name.endswith(".sha256")):
        rel = p.relative_to(root).as_posix()
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        if p.suffix == ".safetensors":
            meta, tensors = safetensors_layout(p)
            layout[rel] = {"metadata": meta, "tensors": tensors}
    qcfg = {}
    for name in ("quantization_config.json", "config.json"):
        if (root / name).is_file():
            qcfg[name] = json.loads((root / name).read_text())
    st = {k: v for k, v in files.items() if k.endswith(".safetensors")}
    out = {
        "format": "exl3", "codebook": a.codebook, "source": a.source, "exllamav3": a.exllamav3,
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "ngram_bytes": sum(v["bytes"] for k, v in st.items() if "ngram" in k),
        "core_bytes": sum(v["bytes"] for k, v in st.items() if "ngram" not in k),
        "files": files, "configs": qcfg, "layout": layout,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("total_bytes", "core_bytes", "ngram_bytes")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kld")
    k.add_argument("--model", required=True); k.add_argument("--base", required=True); k.add_argument("--out", required=True)
    k.add_argument("--chunks", type=int, default=0, help="score only the first N chunks (smoke)")
    k.add_argument("--ngram-ram", action="store_true", help="hold the n-gram table in RAM instead of streaming it")
    m = sub.add_parser("manifest")
    m.add_argument("--model", required=True); m.add_argument("--out", required=True)
    m.add_argument("--codebook", default="mul1"); m.add_argument("--source", default=""); m.add_argument("--exllamav3", default="")
    a = ap.parse_args()
    {"kld": cmd_kld, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()
