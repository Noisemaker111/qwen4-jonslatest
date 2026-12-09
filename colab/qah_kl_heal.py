"""Quantization-aware healing: KL-distill the 4-bit student's expert scales against Q8_0 teacher logits.

After GPTQ/GPTQv2, every routed-expert weight is fixed to its grid point and only the block scales are left to
tune. This tool keeps the quantized codes frozen and learns one multiplier per 256-weight block,
W = Wq0 * (1 + delta), by minimising KL(teacher || student) on the teacher's top-k logits (with the leftover
probability as one tail bucket). The multiplier folds exactly into each block's fp16 scale (`d`, and `dmin` for
Q5_K), so the healed GGUF keeps its size, type layout and speed. This follows the frozen-weight / logit-KL recipe of
Recover-LoRA (arXiv:2608.20953) and QAH (arXiv:2606.04238), cut down to the parameters a GGUF can hold.

  hf-slim  --repo R --revision V --keep-layers 0,39 --out HF   HF checkpoint minus the routed-expert BF16 weights
  check    --hf-dir HF --q8 Q8.gguf --out layout.json  map GGUF expert tensors onto the HF expert params (aborts on mismatch)
  tokens   --corpus heal.txt --tokenizer tokenizer.json --ctx 1024 --out tokens.npy
  teacher  --hf-dir HF --layout L --work W --q8 Q8.gguf --tokens tokens.npy --out DIR   teacher top-k + tail from THIS
           tool's forward with the Q8_0 experts: the teacher the student is measured against runs the same graph
  train    --hf-dir HF --student S1.gguf --topk DIR --layout layout.json --state delta.pt [--snap-steps 25,50,...]
  fold     --student S1.gguf --state delta.pt|snap_NNNN.pt --out HEALED-00001-of-00002.gguf
  topk     --kl-base F.kld --k 64 --out DIR/part_NNN   (old) teacher from `llama-perplexity --kl-divergence-base`. The
           2026-12-06 run used it with an A100 llama.cpp teacher; Q8_0's own experts then scored KL 0.155 against it and
           healing fitted that engine gap (docs/LOG.md 2026-12-06 15:15, 2026-12-07 01:45). Use `teacher`.

Sanity check before any healing run: `train --student Q8.gguf --steps 0` against `teacher`'s cache must read ~0.

Training streams the 40 layers through the GPU (qwen4_stream.py, the DFlash path): forward one layer at a time
storing each layer's input on the CPU, KL at the head, then backward layer by layer from the top, recomputing each
layer with gradients. A layer's multipliers only affect that layer, so its Adam step runs as soon as its backward is
done. Student experts are dequantized on the GPU from the GGUF's own blocks every time (no fp16 copy on disk).
"""
from __future__ import annotations

import argparse, gc, json, math, os, shutil, subprocess, sys, time

# cuBLAS is only run-to-run deterministic with a fixed workspace; set before torch touches CUDA
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

QK = 256
N_EXP = 256
EXPERT_KINDS = ("gate", "up", "down")
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

# GGML type id -> (block bytes, weights per block, byte offsets of the fp16 scales a multiplier folds into)
Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS = 8, 12, 13, 14, 23
BLOCKS = {Q8_0: (34, 32, (0,)), Q4_K: (144, 256, (0, 2)), Q5_K: (176, 256, (0, 2)), Q6_K: (210, 256, (208,)),
          IQ4_XS: (136, 256, (0,))}


# ---------------------------------------------------------------- teacher logits

def kl_base_header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            raise ValueError(f"{path} is not a llama-perplexity --kl-divergence-base file")
        n_ctx, n_vocab, n_chunk = np.frombuffer(f.read(12), dtype=np.int32)
        tokens = np.frombuffer(f.read(4 * int(n_chunk) * int(n_ctx)), dtype=np.int32).reshape(int(n_chunk), int(n_ctx))
        offset = f.tell()
    n_ctx, n_vocab, n_chunk = int(n_ctx), int(n_vocab), int(n_chunk)
    first = n_ctx // 2
    nv = 2 * ((n_vocab + 1) // 2) + 4
    return {"n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk, "first": first, "rows": n_ctx - 1 - first,
            "nv": nv, "offset": offset, "tokens": tokens}


def kl_base_chunks(path, h):
    """Yields [rows, n_vocab] float32 log-probs per chunk (logp = min_log_prob + scale * q, as llama.cpp reads it)."""
    per_chunk = h["rows"] * h["nv"]
    with open(path, "rb") as f:
        f.seek(h["offset"])
        for _ in range(h["n_chunk"]):
            raw = np.frombuffer(f.read(per_chunk * 2), dtype=np.uint16)
            if raw.size != per_chunk:
                raise ValueError(f"{path} is truncated")
            raw = raw.reshape(h["rows"], h["nv"])
            sm = raw[:, :4].copy().view(np.float32)  # [rows, 2]: scale, min_log_prob
            yield sm[:, 1:2] + sm[:, 0:1] * raw[:, 4:4 + h["n_vocab"]].astype(np.float32)


def _lse(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def topk_from_kl_base(path, k, out_dir, add_bos, bos_id):
    h = kl_base_header(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokens = h["tokens"].copy()
    if add_bos:
        tokens[:, 0] = bos_id  # llama-perplexity swaps each chunk's first token for BOS when the vocab adds one
    np.save(out / "tokens.npy", tokens)
    ids = np.lib.format.open_memmap(str(out / "ids.npy"), "w+", np.int32, (h["n_chunk"], h["rows"], k))
    lp = np.lib.format.open_memmap(str(out / "logp.npy"), "w+", np.float32, (h["n_chunk"], h["rows"], k))
    tail = np.lib.format.open_memmap(str(out / "tail.npy"), "w+", np.float32, (h["n_chunk"], h["rows"]))
    for c, logp in enumerate(kl_base_chunks(path, h)):
        logp = logp - _lse(logp)[:, None]
        top = np.argpartition(-logp, k - 1, axis=1)[:, :k]
        tv = np.take_along_axis(logp, top, 1)
        order = np.argsort(-tv, axis=1)
        top, tv = np.take_along_axis(top, order, 1), np.take_along_axis(tv, order, 1)
        ids[c], lp[c] = top, tv
        rest = logp.copy()
        np.put_along_axis(rest, top, -np.inf, 1)
        tail[c] = _lse(rest)
    for a in (ids, lp, tail):
        a.flush()
    meta = {k_: h[k_] for k_ in ("n_ctx", "n_vocab", "n_chunk", "first", "rows")}
    meta.update(k=k, add_bos=bool(add_bos), bos_id=int(bos_id), source=os.path.basename(path))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class TopK:
    """All part_* directories of a top-k cache as one indexable set of chunks."""

    def __init__(self, root):
        parts = sorted(p for p in Path(root).glob("part_*") if (p / "meta.json").is_file())
        if not parts:
            raise FileNotFoundError(f"no part_*/meta.json under {root}")
        self.parts = []
        for p in parts:
            m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
            self.parts.append((m, {n: np.load(p / f"{n}.npy", mmap_mode="r") for n in ("tokens", "ids", "logp", "tail")}))
        m0 = self.parts[0][0]
        for m, _ in self.parts:
            if (m["n_ctx"], m["k"], m["n_vocab"]) != (m0["n_ctx"], m0["k"], m0["n_vocab"]):
                raise ValueError("top-k parts were made with different n_ctx / k / vocab")
        self.meta = m0
        self.index = [(pi, c) for pi, (m, _) in enumerate(self.parts) for c in range(m["n_chunk"])]

    def __len__(self):
        return len(self.index)

    def get(self, i):
        pi, c = self.index[i]
        a = self.parts[pi][1]
        return (np.asarray(a["tokens"][c]), np.asarray(a["ids"][c]), np.asarray(a["logp"][c]), np.asarray(a["tail"][c]))


def log1mexp(x):
    """log(1 - exp(x)) for x < 0, stable at both ends."""
    x = x.clamp(max=-1e-7)
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def topk_kl(logits, t_ids, t_logp, t_tail):
    """Per-position KL(teacher || student) over the teacher's top-k tokens plus one bucket for the rest."""
    lq = torch.log_softmax(logits.float(), dim=-1)
    lq_k = lq.gather(-1, t_ids)
    kl = (t_logp.exp() * (t_logp - lq_k)).sum(-1)
    p_tail = t_tail.exp()
    lq_tail = log1mexp(torch.logsumexp(lq_k, -1))
    tail_term = torch.where(p_tail > 0, p_tail * (t_tail - lq_tail), torch.zeros_like(p_tail))
    return kl + tail_term


# ---------------------------------------------------------------- GGUF blocks on the GPU

def _f16(b, off):
    return b[:, off:off + 2].contiguous().view(torch.float16).float()


def dequant(blocks, qtype):
    """[n, block_bytes] uint8 torch tensor -> [n * per_block] float32, bit-exact with gguf.quants.dequantize."""
    b = blocks
    n = b.shape[0]
    if qtype == Q8_0:
        return (_f16(b, 0) * b[:, 2:34].view(torch.int8).float()).reshape(-1)
    if qtype == Q6_K:
        ql, qh = b[:, 0:128].int(), b[:, 128:192].int()
        sc = b[:, 192:208].view(torch.int8).float()
        d = _f16(b, 208)
        halves = []
        for h in range(2):
            l_, hh, s = ql[:, 64 * h:64 * h + 64], qh[:, 32 * h:32 * h + 32], sc[:, 8 * h:8 * h + 8]
            qs = [(l_[:, :32] & 15) | ((hh >> 0) & 3) << 4, (l_[:, 32:] & 15) | ((hh >> 2) & 3) << 4,
                  (l_[:, :32] >> 4) | ((hh >> 4) & 3) << 4, (l_[:, 32:] >> 4) | ((hh >> 6) & 3) << 4]
            for j, q in enumerate(qs):
                halves.append((q - 32).float() * s[:, 2 * j:2 * j + 2].repeat_interleave(16, 1))
        return (d * torch.cat(halves, 1)).reshape(-1)
    if qtype in (Q4_K, Q5_K):
        d, dmin = _f16(b, 0), _f16(b, 2)
        q = b[:, 4:16].int()
        sc, mn = [], []
        for j in range(8):
            if j < 4:
                sc.append(q[:, j] & 63); mn.append(q[:, j + 4] & 63)
            else:
                sc.append((q[:, j + 4] & 15) | ((q[:, j - 4] >> 6) << 4)); mn.append((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4))
        if qtype == Q4_K:
            qs = b[:, 16:144].int()
            out = []
            for c in range(4):
                ql = qs[:, 32 * c:32 * c + 32]
                for half, vals in enumerate((ql & 15, ql >> 4)):
                    i = 2 * c + half
                    out.append(d * sc[i][:, None].float() * vals.float() - dmin * mn[i][:, None].float())
            return torch.cat(out, 1).reshape(-1)
        qh, qs = b[:, 16:48].int(), b[:, 48:176].int()
        out = []
        for c in range(4):
            ql = qs[:, 32 * c:32 * c + 32]
            for half, (vals, bit) in enumerate(((ql & 15, 2 * c), (ql >> 4, 2 * c + 1))):
                v = vals + ((qh >> bit) & 1) * 16
                i = 2 * c + half
                out.append(d * sc[i][:, None].float() * v.float() - dmin * mn[i][:, None].float())
        return torch.cat(out, 1).reshape(-1)
    if qtype == IQ4_XS:
        d = _f16(b, 0)
        sh = b[:, 2].int() | (b[:, 3].int() << 8)
        sl, qs = b[:, 4:8].int(), b[:, 8:136].int()
        kv = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=b.device)
        out = []
        for ib in range(8):
            ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)[:, None].float()
            q = qs[:, 16 * ib:16 * ib + 16]
            out += [dl * kv[q & 15], dl * kv[q >> 4]]
        return torch.cat(out, 1).reshape(-1)
    raise ValueError(f"no GPU dequantizer for GGML type {qtype}")


def fold(raw, qtype, delta):
    """Multiply every 256-weight block's fp16 scales by (1 + delta) in a copy of the raw bytes ([n_blocks, bb])."""
    bb, per, offs = BLOCKS[qtype]
    f = (1.0 + np.asarray(delta, dtype=np.float64)).repeat(QK // per)
    if len(f) != len(raw):
        raise ValueError(f"delta covers {len(f)} blocks, tensor has {len(raw)}")
    out = raw.copy()
    for o in offs:
        d = out[:, o:o + 2].copy().view(np.float16).astype(np.float64)[:, 0]
        out[:, o:o + 2] = (d * f).astype(np.float16)[:, None].view(np.uint8)
    return out


# ---------------------------------------------------------------- GGUF expert tensors and HF layout

def expert_tensors(gguf_path):
    import gguf

    out = {}
    for t in gguf.GGUFReader(gguf_path).tensors:
        parts = t.name.split(".")
        if len(parts) == 4 and parts[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            out[(int(parts[1]), parts[2].split("_")[1])] = t
    return out


def tensor_raw(t):
    qt = int(t.tensor_type)
    if qt not in BLOCKS:
        raise ValueError(f"{t.name}: type {t.tensor_type.name} has no healer codec (supported: Q8_0 Q4_K Q5_K Q6_K IQ4_XS)")
    bb = BLOCKS[qt][0]
    return np.asarray(t.data).reshape(-1).view(np.uint8).reshape(-1, bb), qt


def gguf_shape(t):
    """numpy (E, rows, cols) of an expert tensor: gate/up (E, ff, d_model), down (E, d_model, ff)."""
    ne = [int(x) for x in t.shape]
    return ne[2], ne[1], ne[0]


def layout_candidates(gate, up, down, name, hf_shape):
    """Every way the HF expert param `name` could be built from the GGUF gate/up/down tensors ([E, rows, cols])."""
    c = {}
    if "gate_up" in name:
        for tag, x in (("cat_gu", torch.cat([gate, up], 1)), ("cat_ug", torch.cat([up, gate], 1)),
                       ("ilv_gu", torch.stack([gate, up], 2).flatten(1, 2))):
            c[tag], c[tag + "_T"] = x, x.transpose(1, 2)
    else:
        src = {"gate": gate, "up": up, "down": down}[expert_kind(name)]
        c["id"], c["T"] = src, src.transpose(1, 2)
    return {k: v for k, v in c.items() if tuple(v.shape) == tuple(hf_shape)}


def expert_kind(name):
    leaf = name.split(".")[-1]
    if "gate_up" in leaf:
        return "gate_up"
    for k in ("down", "gate", "up"):
        if k in leaf:
            return k
    raise ValueError(f"cannot tell which expert matrix {name} is")


def build_hf(tag, gate, up, down):
    if tag.startswith(("cat_", "ilv_")):
        base = tag[:-2] if tag.endswith("_T") else tag
        x = {"cat_gu": lambda: torch.cat([gate, up], 1), "cat_ug": lambda: torch.cat([up, gate], 1),
             "ilv_gu": lambda: torch.stack([gate, up], 2).flatten(1, 2)}[base]()
        return x.transpose(1, 2) if tag.endswith("_T") else x
    raise ValueError(tag)


def pick_layout(hf_params, gg, n_check=4, tol=0.03):
    """hf_params: {name: tensor [E, ...]} for one layer; gg: {'gate','up','down': float tensor [E, rows, cols]}.
    Returns {name: tag}; raises when no candidate matches within `tol` relative error."""
    out = {}
    for name, w in hf_params.items():
        cands = layout_candidates(gg["gate"][:n_check], gg["up"][:n_check], gg["down"][:n_check], name,
                                  (n_check, *w.shape[1:]))
        ref = w[:n_check].float()
        errs = {tag: float((ref - x.float()).norm() / ref.norm().clamp(min=1e-12)) for tag, x in cands.items()}
        if not errs or min(errs.values()) > tol:
            raise RuntimeError(f"{name}: no GGUF layout matches the HF weights (errors {errs}); the HF checkpoint and "
                               "the Q8_0 GGUF are not the same model")
        out[name] = min(errs, key=errs.get)
    return out


def assemble(tag, kind, ws):
    """HF tensor for one expert param from {'gate','up','down': [E, rows, cols]}."""
    if kind == "gate_up":
        return build_hf(tag, ws["gate"], ws["up"], ws["down"])
    x = ws[kind]
    return x.transpose(1, 2) if tag == "T" else x


# ---------------------------------------------------------------- healed expert module

class HealedExperts:
    """Turns an HF experts module into one whose 3-D expert weights are computed from GGUF blocks and deltas.

    The class is swapped for a subclass with one property per weight; the weights are built once per forward
    (the HF loop indexes them per expert) and dropped afterwards, so a checkpointed recompute rebuilds them."""

    @staticmethod
    def install(mod, names, layout, layer):
        cls = type(mod)
        props = {n: property(lambda self, n=n: self._heal_get(n)) for n in names}

        def _heal_get(self, n):
            cache = self.__dict__.get("_heal_cache")
            if cache is None:
                return self._heal_build()[n]
            return cache[n]

        def _heal_build(self):
            st = self.__dict__["_heal_state"]
            ws = {}
            for k in EXPERT_KINDS:
                raw, qt, shape = st["raw"][k], st["qtype"][k], st["shape"][k]
                w = dequant(raw.to(st["device"], non_blocking=True), qt).view(-1, QK)
                if st["delta"] is not None:
                    w = w * (1 + st["delta"][k]).unsqueeze(1)
                ws[k] = w.view(shape).to(st["dtype"])
            return {n: assemble(st["layout"][n], expert_kind(n), ws).contiguous() for n in st["names"]}

        orig_forward = cls.forward

        def forward(self, *a, **k):
            self.__dict__["_heal_cache"] = self._heal_build()
            try:
                return orig_forward(self, *a, **k)
            finally:
                self.__dict__["_heal_cache"] = None

        for n in names:
            mod._parameters.pop(n, None)
        mod.__class__ = type(f"Healed{cls.__name__}", (cls,),
                             {**props, "_heal_get": _heal_get, "_heal_build": _heal_build, "forward": forward})
        mod.__dict__["_heal_state"] = {"names": list(names), "layout": {n: layout[n] for n in names}, "layer": layer,
                                       "raw": {}, "qtype": {}, "shape": {}, "delta": None, "device": "cpu",
                                       "dtype": torch.bfloat16}
        mod.__dict__["_heal_cache"] = None
        return mod.__dict__["_heal_state"]


def find_expert_params(layer, n_exp=N_EXP):
    """{owner_module: [param names]} for the 3-D [n_exp, ...] routed-expert weights of one decoder layer."""
    found = {}
    for mname, m in layer.named_modules():
        for pname, p in m.named_parameters(recurse=False):
            if p.dim() == 3 and p.shape[0] == n_exp:
                found.setdefault((mname, m), []).append(pname)
    return found


# ---------------------------------------------------------------- streamed training step

def stream_step(n_layers, load, unload, run_layer, h0s, head_loss, layer_step):
    """One optimisation step over a batch with only one layer on the GPU at a time.
    load(l) -> module on GPU; run_layer(mod, l, i, h) -> h_next; head_loss(i, h_last) -> scalar loss (already
    scaled for the batch); layer_step(l, mod) applies the optimizer to layer l's trainable params."""
    hs = [[h.detach().cpu()] for h in h0s]
    for l in range(n_layers):
        mod = load(l)
        with torch.no_grad():
            for i in range(len(h0s)):
                hs[i].append(run_layer(mod, l, i, hs[i][l].to(_dev(mod))).detach().cpu())
        unload(l, mod)
    grads, losses = [], []
    for i in range(len(h0s)):
        h = hs[i][-1].to(_head_dev()).requires_grad_(True)
        loss = head_loss(i, h)
        loss.backward()
        grads.append(h.grad.detach())
        losses.append(float(loss.detach()))
        hs[i].pop()
    for l in reversed(range(n_layers)):
        mod = load(l)
        for i in range(len(h0s)):
            h = hs[i][l].to(_dev(mod)).requires_grad_(True)
            out = run_layer(mod, l, i, h)
            out.backward(grads[i].to(out.device))
            grads[i] = h.grad.detach()
            hs[i].pop()
        layer_step(l, mod)
        unload(l, mod)
    return losses


_HEAD_DEVICE = {"d": "cpu"}


def _head_dev():
    return _HEAD_DEVICE["d"]


def _dev(mod):
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device(_HEAD_DEVICE["d"])


class Adam:
    """Per-layer Adam on the delta tensors; state lives next to the deltas (CPU between uses)."""

    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8, clamp=0.5):
        self.lr, self.b1, self.b2, self.eps, self.clamp = lr, b1, b2, eps, clamp

    def step(self, p, m, v, t, lr_scale=1.0):
        g = p.grad
        if g is None:
            return
        m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        mh = m / (1 - self.b1 ** t)
        vh = v / (1 - self.b2 ** t)
        with torch.no_grad():
            p.add_(-self.lr * lr_scale * mh / (vh.sqrt() + self.eps)).clamp_(-self.clamp, self.clamp)
        p.grad = None


# ---------------------------------------------------------------- commands

def cmd_topk(a):
    meta = topk_from_kl_base(a.kl_base, a.k, a.out, a.add_bos, a.bos_id)
    print(json.dumps(meta), flush=True)


def gguf_bos(path):
    import gguf

    r = gguf.GGUFReader(path)

    def val(key, default):
        f = r.fields.get(key)
        return default if f is None else f.parts[f.data[0]][0]

    return bool(val("tokenizer.ggml.add_bos_token", False)), int(val("tokenizer.ggml.bos_token_id", 0))


def _open_hf(hf_dir):
    from safetensors import safe_open

    wm = json.loads((Path(hf_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = {s: safe_open(str(Path(hf_dir) / s), framework="pt", device="cpu") for s in sorted(set(wm.values()))}
    return wm, shards


def _skeleton(hf_dir):
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    try:
        from transformers import Qwen4MoeForConditionalGeneration as Cls
    except ImportError:
        from transformers import AutoModelForImageTextToText as Cls
    import qwen4_stream as qs

    config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    with init_empty_weights():
        model = Cls(config)
    model.eval()
    lm, prefix, _, lm_head = qs.find_language_model(model)
    return config, model, lm, prefix, lm_head


def cmd_check(a):
    """Find how the GGUF expert tensors map onto the HF expert params, on two layers, from the Q8_0 GGUF."""
    _, _, lm, prefix, _ = _skeleton(a.hf_dir)
    wm, shards = _open_hf(a.hf_dir)
    q8 = expert_tensors(a.q8)
    layout = None
    for L in (0, len(lm.layers) - 1):
        found = find_expert_params(lm.layers[L])
        if len(found) != 1:  # per-expert nn.Linear lists would need their own adapter
            raise RuntimeError(f"layer {L}: expected one experts module with 3-D [{N_EXP}, ...] params, found {found}")
        (mname, _), names = next(iter(found.items()))
        hf = {n: shards[wm[f"{prefix}.layers.{L}.{mname}.{n}"]].get_tensor(f"{prefix}.layers.{L}.{mname}.{n}")
              for n in names}
        gg = {}
        for k in EXPERT_KINDS:
            raw, qt = tensor_raw(q8[(L, k)])
            _, rows, cols = gguf_shape(q8[(L, k)])
            gg[k] = dequant(torch.from_numpy(raw[: len(raw) * 4 // N_EXP].copy()), qt).view(4, rows, cols)
        lay = pick_layout(hf, gg)
        if layout is not None and lay != layout:
            raise RuntimeError(f"layout differs between layers: {layout} vs {lay}")
        layout = lay
        print(f"[check] layer {L} {mname}: {lay}", flush=True)
    out = {"module": mname, "layout": layout}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


def cmd_fold(a):
    import gguf

    state = torch.load(a.state, map_location="cpu", weights_only=True)
    deltas = state["delta"]
    shutil.copyfile(a.student, a.out + ".tmp")
    mm = np.memmap(a.out + ".tmp", dtype=np.uint8, mode="r+")
    stats = []
    for t in gguf.GGUFReader(a.student).tensors:
        parts = t.name.split(".")
        if len(parts) != 4 or parts[2] not in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            continue
        key = f"{parts[1]}.{parts[2].split('_')[1]}"
        if key not in deltas:
            continue
        raw, qt = tensor_raw(t)
        d = deltas[key].float().numpy().reshape(-1)
        new = fold(raw, qt, d)
        off = int(t.data_offset)
        mm[off:off + new.size] = new.reshape(-1)
        stats.append((key, float(np.abs(d).mean()), float(np.abs(d).max())))
    mm.flush()
    del mm
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"folded_tensors": len(stats), "mean_abs_delta": float(np.mean([s[1] for s in stats] or [0])),
                      "max_abs_delta": float(max([s[2] for s in stats] or [0]))}), flush=True)


class TokenData:
    """Token chunks with no teacher logits yet: the `teacher` command's input, indexable like TopK."""

    def __init__(self, tokens, first):
        self.tokens = tokens
        n_chunk, n_ctx = (int(x) for x in tokens.shape)
        if not 0 <= first < n_ctx - 1:
            raise ValueError(f"--first {first} must be in [0, {n_ctx - 1})")
        self.meta = {"n_ctx": n_ctx, "n_chunk": n_chunk, "first": int(first), "rows": n_ctx - 1 - int(first)}

    def __len__(self):
        return self.meta["n_chunk"]

    def get(self, i):
        return np.asarray(self.tokens[i]), None, None, None


def _build(a, data, expert_gguf, deltas, moms):
    """The streamed model the teacher and the trainer share: HF non-expert weights, experts decoded from
    `expert_gguf`'s blocks times (1 + delta). Teacher and student run this exact code, so with the teacher's own
    experts as the student the KL is ~0 (the check the 2026-12-06 run lacked: its teacher was another engine)."""
    import qwen4_stream as qs
    from types import SimpleNamespace

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _HEAD_DEVICE["d"] = dev
    # Teacher and student must compute bit-identically, or this model's ~100x amplification over 40 layers turns
    # rounding into KL: the 2026-12-09 sanity read 0.0285 (Q8_0 vs itself) from the MoE's atomic index_add_ and from
    # val chunks batched differently than in the teacher pass. Deterministic kernels here, fixed chunk groups below.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if a.dtype == "auto":
        dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    config, model, lm, prefix, lm_head = _skeleton(a.hf_dir)
    text_cfg = getattr(config, "text_config", config)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    wm, shards = _open_hf(a.hf_dir)
    layout = json.loads(Path(a.layout).read_text(encoding="utf-8"))
    meta = data.meta

    # non-layer modules (embeddings, final norm, hyper-connection mixer, rotary) live on the GPU
    for name, sub in lm.named_children():
        if name == "layers":
            continue
        qs.materialize_module(sub, f"{prefix}.{name}" if prefix else name, dev, dtype, wm, shards)
        if qs.meta_tensors(sub) and name == "rotary_emb":
            setattr(lm, name, type(sub)(config=text_cfg).to(dev))
    # through materialize_module like every other weight: it sets the dtype explicitly, where accelerate alone casts
    # to the meta skeleton's float32 and the bf16 hidden state then fails the head matmul
    lm_head_key = next(k for k in wm if k.endswith("lm_head.weight"))
    qs.materialize_module(lm_head, lm_head_key[: -len(".weight")], dev, dtype, wm, shards)

    # every layer: experts become HealedExperts over the GGUF blocks; other weights load once to the CPU
    experts = expert_tensors(expert_gguf)
    n_layers = len(lm.layers)
    resident = dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory > a.resident_min_gib * 2 ** 30
    # pinned host blocks cannot be paged out: on an 83 GB Colab A100 pinning Q8_0's 33 GB of experts left no page
    # cache to read them through (memory stall 60-80%, ~1 h to load, 2026-12-09); pageable copies cost only a slower
    # host->GPU upload per layer and change no value
    raw_bytes = sum(tensor_raw(t)[0].nbytes for t in experts.values() if t.name.split(".")[1].isdigit()
                    and int(t.name.split(".")[1]) < len(lm.layers))
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        ram = 0
    pin = dev.type == "cuda" and not resident and ram > 0 and raw_bytes < a.pin_max_frac * ram
    print(f"[build] expert blocks {raw_bytes / 2 ** 30:.1f} GiB: "
          f"{'GPU-resident' if resident else 'pinned host' if pin else 'pageable host'}", flush=True)
    states, ple = [], {}
    seqs = [data.get(i)[0].tolist() for i in range(len(data))]
    for L in range(n_layers):
        layer = lm.layers[L]
        found = find_expert_params(layer)
        if len(found) != 1:
            raise RuntimeError(f"layer {L}: expected one experts module with 3-D [{N_EXP}, ...] params, found {found}")
        (mname, mod), names = next(iter(found.items()))
        st = HealedExperts.install(mod, names, layout["layout"], L)
        for k in EXPERT_KINDS:
            raw, qt = tensor_raw(experts[(L, k)])
            t = torch.from_numpy(raw.copy())
            st["raw"][k] = t.to(dev) if resident else t.pin_memory() if pin else t
            st["qtype"][k], st["shape"][k] = qt, gguf_shape(experts[(L, k)])
            key = f"{L}.{k}"
            n_sb = raw.shape[0] * BLOCKS[qt][1] // QK
            if key in deltas and deltas[key].numel() != n_sb:
                raise RuntimeError(f"state {key} has {deltas[key].numel()} multipliers, {expert_gguf} has {n_sb} blocks")
            deltas.setdefault(key, torch.zeros(n_sb))
            moms.setdefault(key, (torch.zeros(n_sb), torch.zeros(n_sb)))
        st["dtype"] = dtype
        lp = f"{prefix}.layers.{L}"
        meta_ple = qs.precompute_ple(layer, lp, wm, shards, seqs, Path(a.work) / "ple" / f"L{L}")
        if meta_ple is not None:
            ple[L] = (qs.PLETable(Path(a.work) / "ple" / f"L{L}", meta_ple), qs.NGramLookup(dtype))
            layer.ple.ple_embedding.ngram_embedding = ple[L][1]
        qs.materialize_module(layer, lp, "cpu", dtype, wm, shards)
        left = qs.meta_tensors(layer)
        if left:
            raise RuntimeError(f"layer {L} still has unloaded tensors: {left[:8]}")
        for p in layer.parameters():
            p.requires_grad_(False)
        states.append(st)
    del seqs, experts
    gc.collect()

    cur = {}

    def load(l):
        layer = lm.layers[l].to(dev)
        st = states[l]
        st["device"] = dev
        cur[l] = {k: deltas[f"{l}.{k}"].to(dev).requires_grad_(True) for k in EXPERT_KINDS}
        st["delta"] = cur[l]
        return layer

    def unload(l, layer):
        for k in EXPERT_KINDS:
            deltas[f"{l}.{k}"] = cur[l][k].detach().cpu()
        states[l]["delta"] = None
        cur.pop(l, None)
        layer.to("cpu")

    batch_meta = {}

    # the whole batch goes through each layer as one [B, T, ...] call (equal-length chunks share masks and
    # positions), so the experts are dequantized and looped once per layer instead of once per sequence
    def run_layer(layer, l, i, h):
        rec = batch_meta["rec"][l]
        if l in ple:
            ple[l][1].current = torch.cat([ple[l][0].rows(j) for j in batch_meta["idx"]])
        out = layer(h.to(dtype), *qs.move_tree(rec["extra_args"], dev), **qs.move_tree(rec["kwargs"], dev))
        if l in ple:
            ple[l][1].current = None
        batch_meta["tuple"] = isinstance(out, (tuple, list))
        return out[0] if isinstance(out, (tuple, list)) else out

    orig_layers = lm.layers

    def capture(idx):
        recs, h0s = [], []
        for i in idx:
            rec = {}
            lm.layers = torch.nn.ModuleList([qs.CaptureLayer(orig_layers[l], l, rec) for l in range(n_layers)])
            with torch.no_grad():
                lm(input_ids=torch.tensor([data.get(i)[0]], dtype=torch.long, device=dev), use_cache=False)
            lm.layers = orig_layers
            recs.append(rec)
            h0s.append(rec[0]["h_in"])
        merged = [qs.cat_tree([{"extra_args": r[l]["extra_args"], "kwargs": r[l]["kwargs"]} for r in recs])
                  for l in range(n_layers)]
        return merged, [torch.cat(h0s)]

    holder = {}

    def head_logits(chunk, h):
        holder["h"], holder["tuple"] = h, batch_meta.get("tuple", False)
        lm.layers = torch.nn.ModuleList([qs.InjectLayer(orig_layers[l], holder) for l in range(n_layers)])
        try:
            toks = torch.tensor([data.get(chunk)[0]], dtype=torch.long, device=dev)
            hid = lm(input_ids=toks, use_cache=False).last_hidden_state[0, meta["first"]:meta["n_ctx"] - 1]
        finally:
            lm.layers = orig_layers
        logits = lm_head(hid).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def forward(idx):
        """(chunk, logits [rows, vocab]) for each chunk of idx, batches of a.batch, no gradients."""
        for s in range(0, len(idx), a.batch):
            b = idx[s:s + a.batch]
            batch_meta["idx"] = b
            batch_meta["rec"], (h,) = capture(b)
            for l in range(n_layers):
                layer = load(l)
                with torch.no_grad():
                    h = run_layer(layer, l, 0, h)
                unload(l, layer)
            for j, chunk in enumerate(b):
                with torch.no_grad():
                    logits = head_logits(chunk, h[j:j + 1])
                yield chunk, logits

    return SimpleNamespace(dev=dev, dtype=dtype, n_layers=n_layers, load=load, unload=unload, run_layer=run_layer,
                           capture=capture, head_logits=head_logits, forward=forward, batch_meta=batch_meta, cur=cur)


def cmd_teacher(a):
    """Teacher top-k + tail from this tool's own forward with the Q8_0 GGUF's experts (same graph as the student)."""
    tokens = np.load(a.tokens, mmap_mode="r")
    data = TokenData(tokens, a.first)
    m = data.meta
    out = Path(a.out) / "part_000"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").is_file():
        print(f"[teacher] {out} already complete", flush=True)
        return
    ctx = _build(a, data, a.q8, {}, {})
    n, rows, k = len(data), m["rows"], a.k
    np.save(out / "tokens.npy", np.asarray(tokens))
    prog_p = out / "progress.json"
    start = json.loads(prog_p.read_text())["done"] if prog_p.is_file() else 0
    mode = "r+" if start else "w+"
    ids = np.lib.format.open_memmap(str(out / "ids.npy"), mode, np.int32, (n, rows, k))
    lp = np.lib.format.open_memmap(str(out / "logp.npy"), mode, np.float32, (n, rows, k))
    tail = np.lib.format.open_memmap(str(out / "tail.npy"), mode, np.float32, (n, rows))
    n_vocab, t0 = None, time.time()
    for chunk, logits in ctx.forward(list(range(start, n))):
        lq = torch.log_softmax(logits.float(), dim=-1)
        n_vocab = int(lq.shape[-1])
        tv, ti = lq.topk(k, dim=-1)
        rest = torch.logsumexp(lq.scatter(-1, ti, float("-inf")), dim=-1)
        ids[chunk], lp[chunk], tail[chunk] = ti.int().cpu().numpy(), tv.cpu().numpy(), rest.cpu().numpy()
        if (chunk + 1) % a.batch == 0 or chunk + 1 == n:
            for x in (ids, lp, tail):
                x.flush()
            prog_p.write_text(json.dumps({"done": chunk + 1, "n_vocab": n_vocab}))
            print(f"[teacher] {chunk + 1}/{n} chunks, {time.time() - t0:.0f} s", flush=True)
    n_vocab = n_vocab or json.loads(prog_p.read_text())["n_vocab"]
    meta = {**m, "n_vocab": n_vocab, "k": k, "add_bos": False, "bos_id": 0, "group": a.batch,
            "source": f"self:{os.path.basename(a.q8)}|{a.dtype}"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


def cmd_tokens(a):
    """Corpus -> [n_chunk, n_ctx] token ids (tokenizer.json via `tokenizers`; no BOS, as llama-perplexity here)."""
    from tokenizers import Tokenizer

    text = Path(a.corpus).read_text(encoding="utf-8")
    ids = np.asarray(Tokenizer.from_file(a.tokenizer).encode(text, add_special_tokens=False).ids, dtype=np.int32)
    n = len(ids) // a.ctx
    if a.max_chunks:
        n = min(n, a.max_chunks)
    np.save(a.out, ids[: n * a.ctx].reshape(n, a.ctx))
    print(json.dumps({"tokens": int(len(ids)), "chunks": n, "ctx": a.ctx}), flush=True)


def is_routed_expert_key(key, shape, keep_layers):
    """A 3-D [256, ...] routed-expert weight of a decoder layer not in keep_layers (the layout check's layers)."""
    import re

    if len(shape) != 3 or int(shape[0]) != N_EXP:
        return False
    m = re.search(r"\.layers\.(\d+)\.", key)
    return not (m and int(m.group(1)) in keep_layers and not key.startswith("mtp"))


def slim_shard(src, dst, keep_layers):
    """Copy one safetensors shard without its routed-expert weights; returns the dropped keys."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    keep, dropped = {}, []
    with safe_open(str(src), framework="pt", device="cpu") as f:
        for k in f.keys():
            if is_routed_expert_key(k, f.get_slice(k).get_shape(), keep_layers):
                dropped.append(k)
            else:
                keep[k] = f.get_tensor(k)
    save_file(keep, str(dst) + ".tmp", metadata={"format": "pt"})
    os.replace(str(dst) + ".tmp", dst)
    return dropped


def cmd_hf_slim(a):
    """The HF checkpoint without the routed-expert BF16 weights (the healer decodes experts from GGUF blocks), except
    `--keep-layers` for `check`: ~112 GB -> ~48 GB, so teacher, student and gate files fit one Colab disk. One shard
    is downloaded, slimmed and deleted at a time per worker; finished shards are skipped on a rerun."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download, snapshot_download

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(a.repo, revision=a.revision, local_dir=str(out), ignore_patterns=["gguf/*", "*.safetensors"])
    idx_p = out / "model.safetensors.index.json"
    full_p = out / "model.safetensors.index.full.json"
    if not full_p.is_file():
        shutil.copyfile(idx_p, full_p)
    idx = json.loads(full_p.read_text(encoding="utf-8"))
    keep_layers = {int(x) for x in a.keep_layers.split(",") if x}
    dl = out / "_dl"

    def one(shard):
        mark = out / f"{shard}.slim.json"
        if mark.is_file():
            return json.loads(mark.read_text())["dropped"]
        p = hf_hub_download(a.repo, shard, revision=a.revision, local_dir=str(dl))
        dropped = slim_shard(p, out / shard, keep_layers)
        os.remove(p)
        mark.write_text(json.dumps({"dropped": dropped}))
        print(f"[hf-slim] {shard}: dropped {len(dropped)} expert tensors", flush=True)
        return dropped

    with ThreadPoolExecutor(a.workers) as ex:
        dropped = {k for ks in ex.map(one, sorted(set(idx["weight_map"].values()))) for k in ks}
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if k not in dropped}
    idx_p.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    shutil.rmtree(dl, ignore_errors=True)
    size = sum(p.stat().st_size for p in out.glob("*.safetensors"))
    print(json.dumps({"dropped": len(dropped), "kept": len(idx["weight_map"]), "gb": round(size / 1e9, 1)}), flush=True)


def cmd_train(a):
    data = TopK(a.topk)
    meta = data.meta
    # the teacher ran fixed groups of `group` chunks; every forward here uses exactly those groups (same shapes,
    # same kernels, same bits), so the student-vs-teacher KL holds only the experts' difference
    g = int(meta.get("group") or a.batch)
    if a.batch != g:
        raise SystemExit(f"--batch {a.batch} differs from the teacher's chunk groups ({g}); run with --batch {g}")
    groups = [list(range(s, min(s + g, len(data)))) for s in range(0, len(data), g)]
    n_val_g = max(1, math.ceil(len(data) * a.val_frac / g))
    val_idx = [i for grp in groups[-n_val_g:] for i in grp]
    train_groups = groups[:-n_val_g]
    train_idx = [i for grp in train_groups for i in grp]
    n_val = len(val_idx)
    deltas, moms = {}, {}
    if os.path.isfile(a.state):
        ck = torch.load(a.state, map_location="cpu", weights_only=True)
        deltas, moms = ck["delta"], ck["adam"]
        print(f"[train] resumed step {ck['step']} from {a.state}", flush=True)
    else:
        ck = {"step": 0, "best_val": None, "history": []}
    ctx = _build(a, data, a.student, deltas, moms)
    dev = ctx.dev
    print(f"[train] {len(train_idx)} train / {n_val} val chunks of {meta['n_ctx']} tokens, k={meta['k']}, "
          f"dtype={ctx.dtype}, teacher={meta.get('source')}", flush=True)
    snaps = {int(s) for s in a.snap_steps.split(",") if s} if a.snap_steps else set()
    opt = Adam(a.lr)
    batch_meta, cur = ctx.batch_meta, ctx.cur

    def teacher(chunk):
        _, ids, lp, tail = data.get(chunk)
        return torch.from_numpy(ids).long().to(dev), torch.from_numpy(lp).to(dev), torch.from_numpy(tail).to(dev), ids

    def head_loss(i, h):
        idx, loss = batch_meta["idx"], 0.0
        for j, chunk in enumerate(idx):
            ti, tl, tt, ids = teacher(chunk)
            logits = ctx.head_logits(chunk, h[j:j + 1])
            kl = topk_kl(logits, ti, tl, tt)
            batch_meta.setdefault("top1", []).append(float((logits.argmax(-1).cpu().numpy() == ids[:, 0]).mean()))
            loss = loss + kl.mean()
        return loss / len(idx)

    def layer_step(l, layer):
        t = ck["step"] + 1
        frac = min(1.0, t / max(1, a.steps))
        lr_scale = min(1.0, t / max(1, a.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for k in EXPERT_KINDS:
            key = f"{l}.{k}"
            m, v = (x.to(dev) for x in moms[key])
            opt.step(cur[l][k], m, v, t, lr_scale)
            moms[key] = (m.cpu(), v.cpu())

    def evaluate(idx):
        kls, top1 = [], []
        for chunk, logits in ctx.forward(idx):
            ti, tl, tt, ids = teacher(chunk)
            with torch.no_grad():
                kls.append(float(topk_kl(logits, ti, tl, tt).mean()))
            top1.append(float((logits.argmax(-1).cpu().numpy() == ids[:, 0]).mean()))
        return float(np.mean(kls)), float(np.mean(top1))

    def save(path, extra=None):
        payload = {"delta": deltas, "adam": moms, "step": ck["step"], "best_val": ck["best_val"],
                   "history": ck["history"], **(extra or {})}
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)

    def snapshot():
        # multipliers only, fp16 (a quarter of a full state): the fold reads these, so the shard scored along the
        # curve and one rebuilt later from the same file are byte-identical
        Path(a.snap_dir).mkdir(parents=True, exist_ok=True)
        p = Path(a.snap_dir) / f"snap_{ck['step']:04d}.pt"
        torch.save({"delta": {k: v.half() for k, v in deltas.items()}, "step": ck["step"]}, str(p) + ".tmp")
        os.replace(str(p) + ".tmp", p)

    def milestone():
        # the newest best + resumable state go to Drive in the background; a preempted VM restarts from them
        if a.milestone_key:
            save(a.state)
            subprocess.run([sys.executable, str(HERE / "milestone.py"), "record", "qah_state", a.state, a.best,
                            "--key", a.milestone_key], check=False)

    if ck["step"] == 0 and not ck["history"]:
        v0 = evaluate(val_idx)
        ck["history"].append({"step": 0, "val_kl": v0[0], "val_top1": v0[1]})
        ck["best_val"] = v0[0]
        save(a.best)
        print(f"[train] step 0 val KL {v0[0]:.5f} top1 {v0[1]:.4f}", flush=True)
    rng = np.random.default_rng(a.seed)
    order = []
    while ck["step"] < a.steps:
        if not order:
            order = [train_groups[int(j)] for j in rng.permutation(len(train_groups))]
        b = order.pop()
        t0 = time.time()
        batch_meta.clear()
        batch_meta["idx"] = b
        batch_meta["rec"], h0s = ctx.capture(b)
        losses = stream_step(ctx.n_layers, ctx.load, ctx.unload, ctx.run_layer, h0s, head_loss, layer_step)
        ck["step"] += 1
        line = {"step": ck["step"], "train_kl": sum(losses), "train_top1": float(np.mean(batch_meta.get("top1", [0]))),
                "seconds": round(time.time() - t0, 1)}
        if ck["step"] % a.eval_every == 0 or ck["step"] == a.steps or ck["step"] in snaps:
            line["val_kl"], line["val_top1"] = evaluate(val_idx)
            if line["val_kl"] < ck["best_val"]:
                ck["best_val"] = line["val_kl"]
                save(a.best)
                milestone()
        if ck["step"] in snaps:
            snapshot()
        ck["history"].append(line)
        print(f"[train] {json.dumps(line)}", flush=True)
        if ck["step"] % a.save_every == 0:
            save(a.state)
    save(a.state)
    print(json.dumps({"best_val_kl": ck["best_val"], "start_val_kl": ck["history"][0]["val_kl"],
                      "start_val_top1": ck["history"][0]["val_top1"]}), flush=True)


def _model_args(p):
    p.add_argument("--hf-dir", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--resident-min-gib", type=float, default=60, help="keep expert blocks on the GPU above this VRAM")
    p.add_argument("--pin-max-frac", type=float, default=0.25,
                   help="pin host expert blocks only when they take less than this share of RAM")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto",
                   help="auto: bf16 on a bf16 GPU, else fp32 (bf16 on the CPU is for tests)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("topk")
    t.add_argument("--kl-base", required=True)
    t.add_argument("--k", type=int, default=64)
    t.add_argument("--out", required=True)
    t.add_argument("--gguf", default=None, help="teacher GGUF: BOS handling comes from its tokenizer metadata")
    tk = sub.add_parser("tokens")
    tk.add_argument("--corpus", required=True)
    tk.add_argument("--tokenizer", required=True, help="tokenizer.json")
    tk.add_argument("--ctx", type=int, default=1024)
    tk.add_argument("--max-chunks", type=int, default=0)
    tk.add_argument("--out", required=True, help="tokens .npy")
    te = sub.add_parser("teacher")
    _model_args(te)
    te.add_argument("--q8", required=True, help="teacher GGUF whose experts the forward decodes (the pinned Q8_0)")
    te.add_argument("--tokens", required=True)
    te.add_argument("--first", type=int, default=32, help="score positions first..n_ctx-2 of each chunk")
    te.add_argument("--k", type=int, default=64)
    te.add_argument("--out", required=True, help="top-k root (writes part_000)")
    hs = sub.add_parser("hf-slim")
    hs.add_argument("--repo", required=True)
    hs.add_argument("--revision", required=True)
    hs.add_argument("--keep-layers", required=True, help="layers whose experts `check` reads, e.g. 0,39")
    hs.add_argument("--workers", type=int, default=4)
    hs.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--hf-dir", required=True)
    c.add_argument("--q8", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("train")
    _model_args(r)
    r.add_argument("--student", required=True, help="student shard 1 (expert blocks are read from it)")
    r.add_argument("--topk", required=True)
    r.add_argument("--state", required=True)
    r.add_argument("--best", required=True)
    r.add_argument("--steps", type=int, default=400)
    r.add_argument("--lr", type=float, default=2e-4)
    r.add_argument("--warmup", type=int, default=10)
    r.add_argument("--val-frac", type=float, default=0.05)
    r.add_argument("--eval-every", type=int, default=25)
    r.add_argument("--save-every", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--snap-steps", default="", help="comma list of steps whose multipliers go to --snap-dir")
    r.add_argument("--snap-dir", default="snaps")
    r.add_argument("--milestone-key", default=None)
    f = sub.add_parser("fold")
    f.add_argument("--student", required=True)
    f.add_argument("--state", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "topk":
        a.add_bos, a.bos_id = gguf_bos(a.gguf) if a.gguf else (False, 0)
        cmd_topk(a)
    else:
        {"check": cmd_check, "train": cmd_train, "fold": cmd_fold, "teacher": cmd_teacher, "tokens": cmd_tokens,
         "hf-slim": cmd_hf_slim}[a.cmd](a)


if __name__ == "__main__":
    main()
