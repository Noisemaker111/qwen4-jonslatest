#!/usr/bin/env python3
"""Stock Hugging Face Qwen4 forward on CPU as the parity reference for llama.cpp / PolyStrata / the KL-heal trainer.

The text model runs through its own `forward` (no layer capture or injection). Weights are zero-copy views of
memory-mapped safetensors (`tools/fetch_safetensors_subset.py` makes sparse local shards), so a 70 GB checkpoint
runs in ~30 GB of RAM; the 128 n-gram PLE shard tensors are served by one row lookup across the shards instead of
being concatenated into a 41 GB table. `--compute fp32` upcasts each layer's weights for its own forward only.

  hf_ref.py ngram-rows --hf DIR --tokens T.i32 [--tokens T2.i32 ...] --out rows.json
  hf_ref.py run --hf DIR --tokens T.i32 --out DIR [--compute bf16|fp32] [--threads 10]

`run` writes hc_init.npy (layer-0 input), l_last-<il>.npy (layer outputs), result_norm.npy, logits.npy, all
float32 [T, ...], in llama.cpp's tensor names so bench/parity/compare.py can pair them.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

TEXT_PREFIX = "model.language_model."


def mmap_safetensors(path):
    """{name: tensor} of zero-copy views into a copy-on-write memmap of one safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="c")
    base = 8 + n
    np_of = {"BF16": np.int16, "F16": np.float16, "F32": np.float32, "I64": np.int64, "I32": np.int32}
    out = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        arr = mm[base + s: base + e].view(np_of[info["dtype"]]).reshape(info["shape"])
        t = torch.from_numpy(arr)
        out[k] = t.view(torch.bfloat16) if info["dtype"] == "BF16" else t
    return out


def load_all(hf_dir):
    wm = json.loads((Path(hf_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted(set(wm.values())):
        tensors.update(mmap_safetensors(Path(hf_dir) / shard))
    return tensors


class ShardedRows(nn.Module):
    """nn.Embedding over the checkpoint's ngram_embedding.shard_<i> tensors, without concatenating them."""

    def __init__(self, shards):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)  # HF reads .weight.device
        self.shards = shards
        self.out_dtype = shards[0].dtype  # fp32 compute sets float32: the rows feed fp32 projections
        self.starts = torch.tensor([0] + list(np.cumsum([s.shape[0] for s in shards])), dtype=torch.long)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu()
        which = torch.searchsorted(self.starts, flat, right=True) - 1
        out = torch.empty(flat.numel(), self.shards[0].shape[1], dtype=self.shards[0].dtype)
        for s in which.unique().tolist():
            sel = (which == s).nonzero().squeeze(1)
            out[sel] = self.shards[s][flat[sel] - self.starts[s]]
        return out.view(*ids.shape, -1).to(self.out_dtype)


class CaptureIds(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)
        self.ids = []

    def forward(self, ids):
        self.ids.append(ids.reshape(-1).clone())
        return torch.zeros(*ids.shape, 1)


def text_config(hf_dir):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(hf_dir)
    return getattr(cfg, "text_config", cfg)


def build(hf_dir):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = text_config(hf_dir)
    with init_empty_weights():
        lm = M.Qwen4MoeTextModel(cfg)
        head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    lm.eval()
    tensors = load_all(hf_dir)
    ple_shards = {}
    for k, t in tensors.items():
        if k == "lm_head.weight":
            set_module_tensor_to_device(head, "weight", "cpu", value=t, dtype=t.dtype)
            continue
        if not k.startswith(TEXT_PREFIX):
            continue
        name = k[len(TEXT_PREFIX):]
        if ".ngram_embedding.shard_" in name:
            mod, idx = name.split(".ngram_embedding.shard_")
            ple_shards.setdefault(mod, {})[int(idx.split(".")[0])] = t
            continue
        set_module_tensor_to_device(lm, name, "cpu", value=t, dtype=t.dtype)
    for mod, shards in ple_shards.items():
        owner = lm.get_submodule(mod)
        owner.ngram_embedding = ShardedRows([shards[i] for i in range(len(shards))])
    left = [n for n, p in list(lm.named_parameters()) + list(lm.named_buffers()) if p.device.type == "meta"]
    if left:
        raise RuntimeError(f"unloaded tensors: {left[:10]}")
    return cfg, lm, head


def read_tokens(path):
    return np.fromfile(path, dtype=np.int32)


def cmd_ngram_rows(a):
    """Row indices of every n-gram PLE shard the given token sequences look up, for the `rows` fetch."""
    from accelerate import init_empty_weights
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = text_config(a.hf)
    idx = json.loads((Path(a.hf) / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for L in range(cfg.num_hidden_layers):
        if L + 1 not in cfg.ple_layer_ids:
            continue
        with init_empty_weights():
            emb = M.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, L, cfg.ple_layer_ids.index(L + 1))
        mine = {}
        consts = [k for k in idx if k.startswith(f"{TEXT_PREFIX}layers.{L}.ple.ple_embedding.") and "shard_" not in k]
        for f in sorted({idx[k] for k in consts}):
            mine.update({k: v for k, v in mmap_safetensors(Path(a.hf) / f).items() if k in consts})
        for k, v in mine.items():
            name = k.rsplit(".", 1)[1]
            if not torch.equal(getattr(emb, name).to(v.dtype), v):
                print(f"layer {L}: checkpoint {name} differs from the config-built one; using the checkpoint's")
            setattr(emb, name, v.clone())
        cap = CaptureIds()
        emb.ngram_embedding = cap
        for p in a.tokens:
            emb(torch.from_numpy(read_tokens(p).astype(np.int64))[None], None)
        ids = torch.cat(cap.ids).unique()
        prefix = f"{TEXT_PREFIX}layers.{L}.ple.ple_embedding.ngram_embedding.shard_"
        keys = sorted((k for k in idx if k.startswith(prefix)), key=lambda k: int(k[len(prefix):].split(".")[0]))
        hdr_rows = shard_rows(a.hf, idx, keys)
        starts = np.cumsum([0] + hdr_rows)
        for i, k in enumerate(keys):
            sel = ids[(ids >= starts[i]) & (ids < starts[i + 1])] - int(starts[i])
            if sel.numel():
                out[k] = sel.tolist()
        print(f"layer {L}: {ids.numel()} distinct n-gram rows over {len(out)} shards", flush=True)
    Path(a.out).write_text(json.dumps(out))


def shard_rows(hf_dir, idx, keys):
    rows = []
    cache = {}
    for k in keys:
        f = idx[k]
        if f not in cache:
            with open(Path(hf_dir) / f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                cache[f] = json.loads(fh.read(n))
        rows.append(cache[f][k]["shape"][0])
    return rows


def upcast_hooks(module):
    """Pre/post hooks giving `module` fp32 weights for its own forward and the mmap'd bf16 views afterwards."""
    saved = {}

    def pre(mod, args, kwargs):
        for n, p in mod.named_parameters():
            if p.dtype == torch.bfloat16:
                saved[n] = p.data
                p.data = p.data.float()
        args = tuple(x.float() if torch.is_tensor(x) and x.is_floating_point() else x for x in args)
        return args, kwargs

    def post(mod, args, kwargs, out):
        for n, p in mod.named_parameters():
            if n in saved:
                p.data = saved.pop(n)
        return out

    module.register_forward_pre_hook(pre, with_kwargs=True)
    module.register_forward_hook(post, with_kwargs=True)


def cmd_run(a):
    torch.set_num_threads(a.threads)
    t0 = time.time()
    cfg, lm, head = build(a.hf)
    print(f"[hf] built in {time.time() - t0:.1f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.compute == "fp32":
        for m in list(lm.layers) + [lm.embed_tokens, lm.hyper_connection_mixer, head]:
            upcast_hooks(m)
        for m in lm.modules():
            if isinstance(m, ShardedRows):
                m.out_dtype = torch.float32
    dumps = {}

    def keep(name):
        def hook(mod, args, kwargs, res):
            r = res[0] if isinstance(res, (tuple, list)) else res
            dumps[name] = r.detach().float()[0].numpy()
        return hook

    def keep_in(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        dumps["hc_init"] = h.detach().float()[0].numpy()

    lm.layers[0].register_forward_pre_hook(keep_in, with_kwargs=True)
    for i, layer in enumerate(lm.layers):
        layer.register_forward_hook(keep(f"l_last-{i}"), with_kwargs=True)
    toks = torch.from_numpy(read_tokens(a.tokens).astype(np.int64))[None]
    t1 = time.time()
    with torch.no_grad():
        hid = lm(input_ids=toks, use_cache=False).last_hidden_state
        if a.compute == "fp32":
            hid = hid.float()
        logits = head(hid).float()[0]
    print(f"[hf] forward {toks.shape[1]} tokens ({a.compute}) in {time.time() - t1:.1f}s", flush=True)
    dumps["result_norm"] = hid.detach().float()[0].numpy()
    dumps["logits"] = logits.numpy()
    for k, v in dumps.items():
        np.save(out / f"{k}.npy", v.reshape(v.shape[0], -1))
    (out / "meta.json").write_text(json.dumps({"tokens": a.tokens, "compute": a.compute, "n": int(toks.shape[1])}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ngram-rows")
    r.add_argument("--hf", required=True)
    r.add_argument("--tokens", action="append", required=True)
    r.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--hf", required=True)
    r.add_argument("--tokens", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--compute", choices=["bf16", "fp32"], default="bf16")
    r.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    {"ngram-rows": cmd_ngram_rows, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
