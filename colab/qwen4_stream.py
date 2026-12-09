"""Layer-streaming helpers for the HF Qwen4-35B-A3B checkpoint on one Colab GPU.

Ported from the DFlash2 extraction in colab/job_dflash2_obl_l4.sh, which reproduced the target's layer taps with
exactly this path: build the model on the meta device, materialise only the modules in use from mmap'd safetensors,
record the per-layer args `lm.forward` builds (rotary tables, masks, token ids for PLE) with no-op layers, and serve
the 38 GiB n-gram PLE table from a precomputed lookup instead of loading it. colab/qah_kl_heal.py uses it for
training; the DFlash heredoc still carries its own copy (moving it here is on STATE.md's open list).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn


def find_language_model(model: nn.Module) -> Tuple[nn.Module, str, nn.Module, nn.Module]:
    lm_head = getattr(model, "lm_head", None)
    base = getattr(model, "model", model)
    if hasattr(base, "language_model"):
        lm = base.language_model
        lm_prefix = "model.language_model" if hasattr(model, "model") else "language_model"
    else:
        lm = base
        lm_prefix = "model" if hasattr(model, "model") else ""
    if lm_head is None:
        lm_head = getattr(lm, "lm_head", None)
    embed = getattr(lm, "embed_tokens", None)
    if not hasattr(lm, "layers") or embed is None or lm_head is None:
        raise RuntimeError(f"Could not locate language_model.layers / embed_tokens / lm_head on {type(model).__name__}")
    return lm, lm_prefix, embed, lm_head


def move_tree(obj: Any, device: Any, float_dtype: Optional[torch.dtype] = None) -> Any:
    if isinstance(obj, torch.Tensor):
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype)
        return obj.to(device=device)
    if isinstance(obj, tuple):
        return tuple(move_tree(x, device, float_dtype) for x in obj)
    if isinstance(obj, list):
        return [move_tree(x, device, float_dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: move_tree(v, device, float_dtype) for k, v in obj.items()}
    return obj


def cat_tree(trees: List[Any]) -> Any:
    """One batch from per-sequence trees of layer args: tensors join on dim 0 (all are batch-first), anything
    else must be the same in every tree."""
    first = trees[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(trees, 0)
    if isinstance(first, (tuple, list)):
        out = [cat_tree([t[i] for t in trees]) for i in range(len(first))]
        return tuple(out) if isinstance(first, tuple) else out
    if isinstance(first, dict):
        return {k: cat_tree([t[k] for t in trees]) for k in first}
    if any(t != first for t in trees[1:]):
        raise ValueError(f"per-sequence layer args differ and cannot be batched: {trees!r}")
    return first


class CaptureLayer(nn.Module):
    """Stand-in for lm.layers[l]: records the args lm.forward passes to layer l and returns its input unchanged."""

    def __init__(self, orig_layer: nn.Module, layer_idx: int, record: Dict[int, dict]):
        super().__init__()
        object.__setattr__(self, "_orig_layer", orig_layer)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_record", record)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_orig_layer"), name)

    def forward(self, *args, **kwargs):
        idx = object.__getattribute__(self, "_layer_idx")
        h_in = args[0] if args else kwargs.get("hidden_states")
        object.__getattribute__(self, "_record")[idx] = {
            "h_in": h_in.detach() if idx == 0 else None,
            "extra_args": tuple(args[1:]),
            "kwargs": {k: v for k, v in kwargs.items() if k != "hidden_states"},
        }
        return h_in


class InjectLayer(nn.Module):
    """Stand-in that ignores its input and returns a given hidden state, so lm.forward's own tail (hyper-connection
    reduction, final norm) runs on a state produced elsewhere, with gradients."""

    def __init__(self, orig_layer: nn.Module, holder: dict):
        super().__init__()
        object.__setattr__(self, "_orig_layer", orig_layer)
        object.__setattr__(self, "_holder", holder)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_orig_layer"), name)

    def forward(self, *args, **kwargs):
        holder = object.__getattribute__(self, "_holder")
        return (holder["h"],) if holder.get("tuple") else holder["h"]


def materialize_module(mod: nn.Module, full_prefix: str, device: Any, dtype: torch.dtype,
                       weight_map: Dict[str, str], shards: Dict[str, Any], skip=()) -> int:
    from accelerate.utils import set_module_tensor_to_device

    loaded = 0
    for name, _ in list(mod.named_parameters(recurse=True)) + list(mod.named_buffers(recurse=True)):
        if any(seg in skip for seg in name.split(".")):
            continue
        key = f"{full_prefix}.{name}" if full_prefix else name
        if key not in weight_map:
            continue
        t = shards[weight_map[key]].get_tensor(key)
        if t.is_floating_point():
            t = t.to(dtype=dtype)
        set_module_tensor_to_device(mod, name, device, value=t, dtype=t.dtype)
        loaded += 1
    return loaded


def meta_tensors(mod: nn.Module) -> List[str]:
    return [n for n, t in list(mod.named_parameters()) + list(mod.named_buffers()) if t.device.type == "meta"]


class CaptureNGramIds(nn.Module):
    """Captures the ngram_ids Qwen4MoeTextNGramEmbedding.forward computes, without the 38 GiB table."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)
        self.captured: Optional[torch.Tensor] = None

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        self.captured = ngram_ids.detach().to(device="cpu", dtype=torch.int64)
        return torch.zeros((*ngram_ids.shape, 1), dtype=torch.bfloat16, device="cpu")


class NGramLookup(nn.Module):
    """Serves precomputed n-gram PLE rows for the sequence being run (set `current` before each call)."""

    def __init__(self, out_dtype: torch.dtype):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)
        self.out_dtype = out_dtype
        self.current: Optional[torch.Tensor] = None

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self.current is None:
            raise RuntimeError("PLE rows not set for this sequence")
        return self.current.to(device="cpu", dtype=self.out_dtype)


def ple_shard_keys(weight_map: Dict[str, str], layer_prefix: str) -> List[str]:
    prefix = f"{layer_prefix}.ple.ple_embedding.ngram_embedding.shard_"
    keys = [k for k in weight_map if k.startswith(prefix) and k.endswith(".weight")]
    keys.sort(key=lambda s: int(s[len(prefix): -len(".weight")]))
    return keys


def precompute_ple(layer: nn.Module, layer_prefix: str, weight_map, shards, seqs: List[List[int]], out_dir: Path,
                   log=print) -> Optional[dict]:
    """One sweep over the layer's n-gram PLE shards for every sequence; rows go to a disk memmap
    (out_dir/L.bin, bf16 bits as int16) so millions of tokens never sit in RAM. Returns the layout or None when
    the layer has no PLE."""
    import numpy as np

    keys = ple_shard_keys(weight_map, layer_prefix)
    ple_mod = getattr(layer, "ple", None)
    if not keys or ple_mod is None or not hasattr(ple_mod, "ple_embedding"):
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_p = out_dir / "meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("n_seqs") == len(seqs):
            return meta
    ple_emb = ple_mod.ple_embedding
    materialize_module(ple_emb, f"{layer_prefix}.ple.ple_embedding", "cpu", torch.bfloat16, weight_map, shards)
    orig = ple_emb.ngram_embedding
    cap = CaptureNGramIds()
    ple_emb.ngram_embedding = cap
    ids, shape = [], None
    with torch.no_grad():
        for toks in seqs:
            ple_emb(torch.tensor([toks], dtype=torch.long), None)
            if shape is None:
                shape = tuple(cap.captured.shape)
            elif tuple(cap.captured.shape) != shape:
                raise RuntimeError(f"PLE id shape changed across equal-length sequences: {shape} vs {cap.captured.shape}")
            ids.append(cap.captured.reshape(-1))
    ple_emb.ngram_embedding = orig
    flat = torch.cat(ids)
    del ids
    first = shards[weight_map[keys[0]]].get_slice(keys[0])
    head_dim = int(first.get_shape()[1])
    out = np.lib.format.open_memmap(str(out_dir / "L.npy"), mode="w+", dtype=np.int16, shape=(flat.numel(), head_dim))
    lo = 0
    for k in keys:
        sf = shards[weight_map[k]]
        n = int(sf.get_slice(k).get_shape()[0])
        sel = ((flat >= lo) & (flat < lo + n)).nonzero().squeeze(1)
        if sel.numel():
            st = sf.get_tensor(k)
            rows = st[flat[sel] - lo].to(torch.bfloat16).view(torch.int16).numpy()
            out[sel.numpy()] = rows
            del st
        lo += n
    if int(flat.max()) >= lo:
        raise RuntimeError(f"PLE id {int(flat.max())} >= total shard rows {lo}")
    out.flush()
    meta = {"n_seqs": len(seqs), "id_shape": list(shape), "head_dim": head_dim, "per_seq": int(flat.numel()) // len(seqs)}
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    log(f"[ple] {layer_prefix}: {flat.numel()} lookups over {len(keys)} shards")
    return meta


class PLETable:
    def __init__(self, out_dir: Path, meta: dict):
        import numpy as np

        self.meta = meta
        self.arr = np.load(str(out_dir / "L.npy"), mmap_mode="r")

    def rows(self, seq_idx: int) -> torch.Tensor:
        m = self.meta
        a = self.arr[seq_idx * m["per_seq"]:(seq_idx + 1) * m["per_seq"]]
        return torch.from_numpy(a.copy()).view(torch.bfloat16).view(*m["id_shape"], m["head_dim"])
