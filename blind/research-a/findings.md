# Qwen4-35B-A3B on RTX 3070 8 GB: research notes (2026-12-03)

## Bytes per token (measured from GGUF tensors, /tmp/bytes.py)
- UD-IQ4_XS: experts 16,640 MiB total, 520 MiB read per token (8 of 256 x 40 layers, 1.62 MiB per expert per layer); dense weights read every token 1,975 MiB (incl. output.weight 398 MiB Q6_K, ffn_gate_inp F32 82 MiB, attn_qkv_gate 495 MiB Q5_K, ssm_out 255 MiB Q8_0); MTP layer 566 MiB.
- UD-IQ2_XXS: experts 8,880 MiB, 278 MiB per token; dense 1,659 MiB.
- Shard 2 is only per_layer_token_embd (n-gram table, 128 x 160M, IQ4_NL, 10.7 GiB), a row lookup per token. It is hardlinked into the iq2/iq3 folders: assumes Unsloth ships the same shard 2 for every quant (not verified).

## Physics on this PC
- Dense alone on a 3070 (448 GB/s, ~380 effective): ~5.4 ms/token => ~185 tok/s ceiling even if every expert were in VRAM. With experts too: ~145 tok/s.
- 400 tok/s for one chat needs 2.5 ms/token: impossible on this card without multi-token-per-pass decoding, and spec decoding multiplies expert misses while experts sit off-GPU (own data: MTP 93.7% accept, 47 -> 40 tok/s, confound.json).
- Current 21.3 ms/token = ~5.4 ms dense + ~16 ms expert misses/sync. Misses upload over PCIe 4.0 x16 (~24 GB/s); implies hit rate ~40-50% at 2,400 MiB cache (inferred, not measured).

## Own-bench validity issues
- All --moe-cache-cpu-share runs were at 3,500 MiB, which overflowed VRAM (7.9 GB used) -> 10 tok/s; cpu-share at a fitting cache size was never tested.
- Quality suite is 15 HumanEval + 15 GSM8K: one question = 6.7 points, can't see a 2-3 point drop. Use llama-perplexity --kl-divergence vs a Q8_0 reference (CPU, fits 64 GB) plus full GSM8K (1,319).

## Sources
- llama.cpp docs/moe-cache.md: -lm none pins host experts; cpu-share helps when CPU reads RAM faster than the link uploads; scripts/moe-cache-tune.py picks size+share in 6 runs.
- llama.cpp #33473 (2026-12-01, open): MoE cache borrows idle prefill compute buffer during decode (+12% on 5090).
- llama.cpp #33612 (2026-12-03, open): pins mmap'd experts on Windows, +40% — only matters with -lm auto; bench already uses -lm none (pinned).
- llama.cpp #33490 (open): direct I/O for uploaded experts.
- LMSYS "Paged Experts" (2026-12-02): SGLang, experts paged into GPU, all compute on GPU; Qwen3-30B GPTQ 241 tok/s on 16 GB 5070 Ti; 8 GB 4070 laptop row 16 tok/s on an 80B model. Routing concentration 6.5-36x vs uniform. https://www.lmsys.org/blog/2026-12-02-paged-experts
- CCAMoE arXiv 2611.28550 (2026-11-21): cache-only drafting with resident experts, up to 2.33x over offload baselines; no llama.cpp implementation found.
- RadixArk/Qwen4-35B-A3B-Dflash2: 0.4B DFlash2 draft, AL 4.35 pooled (T=1), SGLang fork only, NVFP4 target on GB300.
- Used RTX 3090 24 GB: ~$1,690 typical eBay sold (gpusold.com, 265 sales/14 days, Dec 3 2026).
