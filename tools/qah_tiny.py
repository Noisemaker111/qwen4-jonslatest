"""A tiny random Qwen4 MoE checkpoint + Q8_0/student GGUFs + teacher top-k, so `colab/qah_kl_heal.py` runs its whole
check -> train -> fold path on the CPU in seconds (bf16 included) before a Colab GPU is paid for.

  python tools/qah_tiny.py --out DIR   # builds the inputs and runs check, train (bf16), fold; prints val KL before/after

The student is the Q8_0 GGUF with every expert block scale multiplied by a random factor, so healing has a known
answer: the multipliers that undo it. Used by tools/test_nextwave.py.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
COLAB = ROOT / "colab"
sys.path.insert(0, str(COLAB))

N_CTX, N_CHUNK, VOCAB, N_PLE_SHARDS = 64, 10, 512, 2


def tiny_config():
    from transformers import Qwen4MoeConfig

    text = dict(vocab_size=VOCAB, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                linear_num_value_heads=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                num_experts=256, num_experts_per_tok=4, hc_count=2, hc_lowrank=16, ple_layer_ids=[1],
                ple_embed_dim=32, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101,
                make_ngram_vocab_size_divisible_by=8, indexer_n_heads=2, indexer_head_dim=32, indexer_budget=64,
                indexer_compress_ratio=4, full_attention_interval=2, eos_token_id=1, bos_token_id=0,
                max_position_embeddings=256)
    vision = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, patch_size=4,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16)
    return Qwen4MoeConfig(text_config=text, vision_config=vision)


def write_hf(model, out: Path):
    """safetensors + index, with the n-gram table split into shard_N keys like the real checkpoint."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out)
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.visual") or "rotary_emb" in k:
            continue
        if k.endswith("ple_embedding.ngram_embedding.weight"):
            for i, part in enumerate(torch.tensor_split(v, N_PLE_SHARDS, 0)):
                sd[k[: -len("weight")] + f"shard_{i}.weight"] = part.contiguous()
            continue
        sd[k] = v.contiguous()
    save_file(sd, str(out / "model.safetensors"))
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in sd}}))


def experts_of(model, L):
    ex = model.model.language_model.layers[L].mlp.experts
    F = ex.down_proj.shape[2]
    gu = ex.gate_up_proj.detach().float()
    return {"gate": gu[:, :F].numpy(), "up": gu[:, F:].numpy(), "down": ex.down_proj.detach().float().numpy()}


def write_gguf(path: Path, model, n_layers, scale_noise=None, rng=None):
    import gguf
    from gguf.quants import quantize

    w = gguf.GGUFWriter(str(path), "qwen4moe")
    for L in range(n_layers):
        for k, arr in experts_of(model, L).items():
            q = quantize(arr.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            if scale_noise is not None:
                blocks = q.reshape(-1, 34)
                d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
                # one factor per 256-weight block (8 Q8_0 blocks), the granularity the healer learns
                f = np.repeat(1 + rng.uniform(-scale_noise, scale_noise, size=len(d) // 8), 8).astype(np.float32)
                blocks[:, 0:2] = (d * f).astype(np.float16)[:, None].view(np.uint8)
                q = blocks.reshape(q.shape)
            w.add_tensor(f"blk.{L}.ffn_{k}_exps.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_kl_base(path, logits, tokens, n_ctx):
    """A llama-perplexity --kl-divergence-base file, laid out as tools/perplexity/perplexity.cpp writes it."""
    n_chunk, n_vocab = tokens.shape[0], logits.shape[-1]
    nv = 2 * ((n_vocab + 1) // 2) + 4
    with open(path, "wb") as f:
        f.write(b"_logits_")
        f.write(np.array([n_ctx, n_vocab, n_chunk], dtype=np.int32).tobytes())
        f.write(tokens.astype(np.int32).tobytes())
        for c in range(n_chunk):
            rows = np.zeros((logits.shape[1], nv), dtype=np.uint16)
            for r, lg in enumerate(logits[c]):
                mx, mn = lg.max(), max(lg.min(), lg.max() - 16)
                lse = np.log(np.exp(lg - mx).sum())
                scale = np.float32((mx - mn) / 65535)
                rows[r, :4] = np.array([scale, mn - mx - lse], dtype=np.float32).view(np.uint16)
                rows[r, 4:4 + n_vocab] = np.where(lg > mn, np.rint((lg - mn) / scale), 0).astype(np.uint16)
            f.write(rows.tobytes())


def build(out: Path, seed=0, scale_noise=0.3, n_chunk=N_CHUNK, n_ctx=N_CTX):
    from transformers import Qwen4MoeForConditionalGeneration
    from gguf.quants import dequantize
    import gguf
    import qah_kl_heal as qh

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = tiny_config()
    model = Qwen4MoeForConditionalGeneration(cfg).eval()
    with torch.no_grad():  # post_init leaves some weights at zero/one; random everywhere makes every path matter
        for n, p in model.named_parameters():
            if "visual" not in n:
                p.normal_(0, 0.5 if "experts" in n else 0.2)
    n_layers = cfg.text_config.num_hidden_layers
    write_hf(model, out / "hf")
    write_gguf(out / "q8.gguf", model, n_layers)
    write_gguf(out / "student.gguf", model, n_layers, scale_noise, rng)
    # teacher = the HF model with Q8_0-rounded experts (what the Q8_0 GGUF computes)
    q8 = qh.expert_tensors(str(out / "q8.gguf"))
    with torch.no_grad():
        for L in range(n_layers):
            ex = model.model.language_model.layers[L].mlp.experts
            ws = {k: torch.from_numpy(dequantize(np.asarray(q8[(L, k)].data), gguf.GGMLQuantizationType.Q8_0)
                                      .reshape(qh.gguf_shape(q8[(L, k)])).copy()) for k in qh.EXPERT_KINDS}
            ex.gate_up_proj.copy_(torch.cat([ws["gate"], ws["up"]], 1))
            ex.down_proj.copy_(ws["down"])
        tokens = torch.from_numpy(rng.integers(2, VOCAB, size=(n_chunk, n_ctx)))
        tokens[:, 0] = 0  # llama-perplexity puts BOS first; the top-k cache records it the same way
        logits = model(input_ids=tokens, use_cache=False).logits.float()
    first = n_ctx // 2
    write_kl_base(out / "teacher.kld", logits[:, first:n_ctx - 1].numpy(), tokens.numpy(), n_ctx)
    qh.topk_from_kl_base(str(out / "teacher.kld"), 16, str(out / "topk" / "part_000"), False, 0)


def run(out: Path, steps=6, dtype="bf16", batch=4, lr=3e-2, eval_every=None):
    """check -> train -> fold through qah_kl_heal.main in this process (the interpreter that already has torch)."""
    import qah_kl_heal as qh

    o = {k: str(out / v) for k, v in (("hf", "hf"), ("q8", "q8.gguf"), ("layout", "layout.json"), ("student", "student.gguf"),
                                     ("topk", "topk"), ("work", "work"), ("state", "state.pt"), ("best", "best.pt"),
                                     ("healed", "healed.gguf"))}
    qh.main(["check", "--hf-dir", o["hf"], "--q8", o["q8"], "--out", o["layout"]])
    qh.main(["train", "--hf-dir", o["hf"], "--student", o["student"], "--topk", o["topk"], "--layout", o["layout"],
             "--work", o["work"], "--state", o["state"], "--best", o["best"], "--steps", str(steps), "--batch", str(batch),
             "--lr", str(lr), "--warmup", "1", "--val-frac", "0.2", "--eval-every", str(eval_every or steps),
             "--dtype", dtype])
    qh.main(["fold", "--student", o["student"], "--state", o["best"], "--out", o["healed"]])
    ck = torch.load(o["state"], map_location="cpu", weights_only=True)
    return {"best_val_kl": ck["best_val"], "start_val_kl": ck["history"][0]["val_kl"]}


def run_self(out: Path, steps=3, dtype="bf16", batch=2, lr=3e-2, slim=False):
    """check -> teacher (this tool's forward, Q8_0 experts) -> sanity (Q8_0 as the student, must be ~0) -> train the
    scale-noised student against that teacher, the order colab/job_qah_kl_heal.sh runs on the GPU."""
    import qah_kl_heal as qh

    o = {k: str(out / v) for k, v in (("hf", "hf"), ("q8", "q8.gguf"), ("layout", "layout.json"), ("student", "student.gguf"),
                                     ("topk", "self_topk"), ("work", "work"), ("snaps", "snaps"))}
    np.save(out / "tokens.npy", np.load(out / "topk" / "part_000" / "tokens.npy"))
    hf_run = o["hf"]
    if slim:  # what the GPU job does: teacher and trainer read a checkpoint without the routed-expert weights
        hf_run = str(out / "hf_slim")
        import shutil
        shutil.copytree(o["hf"], hf_run)
        dropped = qh.slim_shard(Path(hf_run) / "model.safetensors", Path(hf_run) / "model.safetensors", {0})
        idx = json.loads((Path(hf_run) / "model.safetensors.index.json").read_text())
        idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if k not in dropped}
        (Path(hf_run) / "model.safetensors.index.json").write_text(json.dumps(idx))
    common = ["--hf-dir", hf_run, "--layout", o["layout"], "--work", o["work"], "--batch", str(batch), "--dtype", dtype]
    qh.main(["check", "--hf-dir", o["hf"], "--q8", o["q8"], "--out", o["layout"]])
    qh.main(["teacher", *common, "--q8", o["q8"], "--tokens", str(out / "tokens.npy"), "--first", "4", "--k", "16",
             "--out", o["topk"]])
    tr = ["--topk", o["topk"], "--val-frac", "0.3", "--warmup", "1", "--lr", str(lr)]
    qh.main(["train", *common, *tr, "--student", o["q8"], "--state", str(out / "sanity.pt"),
             "--best", str(out / "sanity_best.pt"), "--steps", "0"])
    qh.main(["train", *common, *tr, "--student", o["student"], "--state", str(out / "self_state.pt"),
             "--best", str(out / "self_best.pt"), "--steps", str(steps), "--eval-every", str(steps),
             "--snap-steps", "2", "--snap-dir", o["snaps"]])
    san = torch.load(out / "sanity.pt", map_location="cpu", weights_only=True)
    ck = torch.load(out / "self_state.pt", map_location="cpu", weights_only=True)
    return {"dropped": dropped if slim else [], "sanity_val_kl": san["history"][0]["val_kl"], "student_val_kl": ck["history"][0]["val_kl"],
            "best_val_kl": ck["best_val"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--chunks", type=int, default=N_CHUNK)
    ap.add_argument("--ctx", type=int, default=N_CTX)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--eval-every", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    build(out, n_chunk=a.chunks, n_ctx=a.ctx)
    print(json.dumps(run(out, a.steps, a.dtype, a.batch, a.lr, a.eval_every)))


if __name__ == "__main__":
    main()
