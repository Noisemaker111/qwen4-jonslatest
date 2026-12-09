# Upstream Strata PR #8211 (and neighbours) vs PolyStrata `jonslatest`: what we can take

*2026-12-06. Code-level audit, no GPU used. Upstream PR head `6ce175a49` (106 linear commits on upstream `main` `209be8e61`), our engine `jonslatest` @ `08db049`. Blobless clone used for the diff: `~\strata-pr8211` (`git fetch origin pull/8211/head:pr8211 main:upmain`).*

## 1. The answer in three lines

1. **Almost none of #8211 can be cherry-picked.** It is upstream's own Qwen4 engine (`q4_lite`, `engine/src/q4lite`, `engine/src/core/verify.cpp`, `engine/src/program/generate.cpp`). Our latest runs Qwen4 on **`strata-poly`** (`engine/src/poly/qwen4.{cpp,cu}`, VecSzn's separate engine), which has no `q4lite` folder and links only five upstream units: `native_mmvq` (decode matvecs), `iq_kernels` (the prompt tiles `gemm_iq_f16_grouped` / `gemm_iq_i8`), `spec/suffix_drafter`, `spec/draft_policy`, and `gdn_mma` (PolyStrata's own, not upstream). The PR is a **kernel donor**, not a patch set.
2. **The biggest grab is a kernel that already exists for exactly our expert pair**: upstream's fused int8 MoE prompt kernel takes **IQ4_XS gate/up + Q4_K down** (our UD-IQ4_XS-OBLITERATED, 40/40 layers, verified from the GGUF header) by a per-expert pointer table (a cache slot or a staged slot, no gather). That is ledger gap #1 in `docs/PERF_FIRST_REASONING.md` (2.84 s of a 7.0 s 14.8K read, 12-26% of INT8 peak).
3. **Found while reading: latest skips Qwen4's own sparse attention on long prompts.** With BasinKV on, `Qwen4::attn()` goes to `attn_basinkv()` before the QSA branch (`qwen4.cpp:2562` vs `:2570`), and past the resident window `attn_basinkv_exact()` attends **every** prefix row densely in pieces. The model (and llama.cpp's `qwen4exp`, `indexer.top_k = 2048` in our GGUF) attends a token to its indexer's top 2,048 rows. So latest does ~3.6x more prompt-attention work than the model asks at 15K (and more at 64K+), and its long-prompt math is not the reference's. Unconfirmed for quality (the KLD gate's chunks are short, so it can't see this); 256K/512K recall and GPQA pass, so it is not a visible bug.

## 2. How PolyStrata relates to Strata

- PolyStrata (`simplexai-labs/PolyStrata`) is a downstream of `Niko1221/Strata` that merges upstream periodically (its `AGENTS.md`: "The Qwen engine, the server, the web page and the Terminal come from Strata"). Our clone is shallow at `df2c3ff` (2026-12-04, VecSzn); our 23 commits since are all `[Engine]` work in `engine/src/poly`.
- Of the 106 `.cu/.cuh/.cpp` files in our `engine/src/kernels/cuda` + `engine/src/prefill`: **56** are byte-identical to both upstream `main` and the PR head, **18** identical to `main` but changed by the PR, **32** differ from upstream `main` (older sync: e.g. our `moe_fused_iq.cu` predates `f0193c5da` 2026-12-04, which added the UD-IQ4_XS pair).
- `strata-poly`'s Qwen4 prompt path: `engine/src/poly/mmq_own.cu` (FP16 grouped tiles from `iq_kernels.cu`, or `gemm_iq_i8` int8 rows) called per run of contiguous cache slots (~40 launches a pack per the ledger). Prompt attention: `fattn.cu` / cuBLAS / BasinKV pieces. Decode: poly's own `qwen4.cu` + upstream `native_mmvq`.

## 3. Upstream numbers that matter for an `sm_86` card

| Source | Card | Pack | 15-16K prefill | Solo decode |
|---|---|---|---|---|
| #8211 table, @CyberZenSec (`5f157d28b`) | RTX 3090 24 GB, all experts in VRAM | UD-IQ4_XS + Q8_0 RAM PLE | 5,584 tok/s | 281 tok/s (code 296, think 313) |
| #8341 (nentor `qwen4-sm86`, 67 commits, not in #8211) | RTX 3090 350 W, all in VRAM | UD-IQ4_XS | 16K 5,686 tok/s served | short 286 (+6.1%), with DFlash2 326 |
| `ea0f877e4` (RubenTorney) | RTX 3090 | IQ4_XS down fused | 16K 4,785 -> 5,462 (+14%) | - |
| Ours, latest (`STATE.md`) | RTX 3070 8 GB, ~1,100 of 10,240 experts in VRAM | UD-IQ4_XS-OBL + Q8_0 PLE | 14.8K 2,125 tok/s (7.07 s) | 73.5 tok/s |

The 3070 has 46 SMs (3090: 82), 448 vs 936 GB/s, half the INT8 rate, and must stream ~15 GB of experts per long prompt, so the 3090 numbers are not a target; the ledger's floor (~1.0-1.3 s for 14.8K) is. No upstream PR measures an 8 GB card with RAM experts; the nearest are RTX 3060 12 GB (@vmsysadm, partial offload, no numbers posted) and RTX 5060 Ti 16 GB (UD-Q3_K_XL partial: 4K/16K/32K prompt +1.5/+2.3/+2.7%, decode +17%).

## 4. Port roadmap, ranked by expected gain on Jon's 3070

Estimates are from the ledger's per-stage times and upstream's measured ratios; none is measured on the 3070 yet. "a9aa1aad" = the running prefill-kernel thread (`i8_mma.cuh`, `mmq_own.cu`, attention >4K); "dc139802" = the running `--batch-mtp` thread.

| # | What | Upstream source | Our gap it hits | Expected | Overlap |
|---|---|---|---|---|---|
| 1 | **Fused int8 MoE prompt kernel for IQ4_XS gate/up + Q4_K down** (gate+up+SiLU+down in one launch per layer over a per-expert pointer table; int8 IMMA at 256-value super-blocks) | `engine/src/prefill/moe_fused_iq.cu`: `f0193c5da` (main, the `kqd4` pair), PR `ea0f877e4` (IQ4_XS downs), `19a24f7d3` (signed IQ downs), `229bd933c` (0-spill inner loop), `3ce95b654` (`kMaxBatch=256`: all 256 experts in one launch), `6bbf1eff7` (coalesced down epilogue); API `include/strata/prefill/moe_fused_iq.hpp` (`fused::Batch`, `experts_native`) | Ledger #1: matmuls 2.84 s at 12-26% of INT8 peak, "one grouped launch over cached and staged experts by a slot-pointer table" | 15K read 7.0 -> ~5.0-5.5 s (matmuls ~2.8 -> ~1.0-1.3 s) | **a9aa1aad** owns this; hand it the kernel instead of hand-tuning `i8_mma.cuh` |
| 2 | **Prompt attention with the model's own QSA top-2,048 selection** under BasinKV past the dense limit, on upstream's scorer and attention | `qsa_select.cu` (`cc89c259b` 0-spill V2 TC scorer + 2-pass radix top-k, `fd7776d59` 22-bit Ozaki 3xFP16 scorer, `6ce175a49` MQ=8 chunking), `qsa_prompt_attn.cu` (`f0cf1570a` 1-warp cp.async FP16-KV v3 with fused gate), `qsa_pattn.cu` (`cdbcdc11b` G=8 butterfly); open #8527 (`__match_any_sync` histogram), #8516 (multi-CTA top-k) | Ledger #3 (attention ~1.0 s at 14.8K, unfused past 4K) and the reference-semantics gap in §1.3 | attention ~1.0 -> ~0.35 s at 15K; more at 64K+ | **a9aa1aad** (attention >4K). Needs the indexer pool kept under BasinKV (`idx_store_pool` is skipped in `attn_basinkv`) |
| 3 | **Prompt buffers without evicting experts** (lend the K/V tail instead of compacting the expert cache) | #8341 part 1 (`KV_LEND`, `LEND_FREE`) and part 16 (serve's reads) - not in #8211 | Ledger #4 (0.25 s a turn compaction + refill) and STATE 4c (~970 MiB of cached experts taken by a new prompt) | turn 2: -0.25 s; 8K +13% on the 3090 | a9aa1aad (follow-up turn) |
| 4 | **Routing plan on the card** | PR `b45036082` (expert-indexed `resident_plan`), `6c4344908` (CUDA routing for 256 experts), #8341 `route_plan16.cu` | Ledger #5 (routing sync per pack 0.48 s of GPU idle) | -0.3-0.5 s per long read | free |
| 5 | **Fused MoE combine + hyper-connection write in prefill** | `6bbf1eff7` (FP32 combine + HC write/norm/rs, `conv_l2_reg`), `12683e275` (`gr_upmix` cp.async), #8341 part 3 (gr_upmix tiling, GDN prep/scan overlap) | Ledger #6 (HC 0.84 s vs ~0.2 s) | -0.4-0.6 s per 15K read | free |
| 6 | **GDN prompt scan on tensor cores, 8 columns a warp** | `0c8f3a7ca` (`prefill/gdn_tc.cuh`, -30.7% GDN at 64K) | GDN 0.46 s vs ~0.1 s | -0.1-0.15 s at 15K | free (our `gdn_mma` is PolyStrata's own: port the scan idea, not the file) |
| 7 | **Draft policy for copy-from-context**: SuffixDrafter v5, lazy JSON/diff shadow SAM proposers, sm_86 lookup windows 8/16 + long match 8 + MTP min-p 0.50 | `d5be8427b`, `c329030cb` (`spec/suffix_drafter.cpp`, `spec/pack_bpe_codec.cpp`), #8341 part 7 | Solo decode on edit-heavy turns (3090: rename +17%, refactor +10% from policy alone) | general chat small (our sim: window 16 = +3%); edits more | **Closest to a cherry-pick**: `strata_spec` is linked by `strata-poly` (`main.cpp:575`). Price it first offline with `tools/ngram_lookup_sim.py` on real sessions |
| 8 | **Fewer launches per decode step** | `2d9f02b96` (vectorized gated MoE combine + PDL in `native_mmvq.cu`/`iq_kernels.cu`, which poly links), #8491 (-68 kernels a round, bit-exact), #8341 parts 5/15 (Q5_K/Q6_K/Q8_0 GEMV cells for sm_86) | `docs/MULTICHAT_THROUGHPUT.md`: host cost 6.9 -> 1 ms a step = +47% solo, +24% at 2 chats | a few % each (upstream measured within noise on a resident 4090; our step is host-bound so launch count matters more) | dc139802 touches the same step |
| 9 | **Batch serving pieces** | `15de50b92`/`c29a60bb0` (fixed-layout batch CUDA graphs: 365 -> 5 rebuilds, +52% on a dynamic b64 load), `8e472ea2f` (batched sampling), `7db1b69ab`/`47b818533` (one launch for every slot's GDN conv and QSA appends), #8341 part 13 (MTP drafts while <= 2 slots run: c2 +19%) and part 14 (lookup drafts per slot) | Multi-chat total tok/s | modest: our multi-chat bound is CPU experts at ~27 vs ~45 GB/s, which no upstream PR touches | **dc139802** (`--batch-mtp`) - give it #8341 parts 13/14 as prior art |
| 10 | **Expert cache refill after a VRAM spike** | #8212 (`kvg_trim` heterogeneous refill: -19.8% post-peak decode) | STATE 4c | decode stays at its pre-prompt rate after a long prompt | idea only (our cache is poly's own) |

Quality: nothing in #8211 raises IQ4 quality; every default path is bit-exact and the non-exact ones are opt-in (`GDN_DEFERRED`, FP16-accumulate prompt GEMMs KL 0.0192 in #8341 - not for us). One hygiene item: `a62cec2c3` fixes a ptxas miscompile (CUDA 12.9/13.0) of `__half_as_ushort(__float2half(x))` stored byte by byte; the same shape is in our `engine/src/poly/dflash2_poly.cu:382-384` (DFlash2 Q4_0 drafter quantize; latest uses MTP, we build with 12.8), so swap it to `strata::kernels::f16_from_f32` when that file is next touched.

## 5. Not applicable on the 3070

NVFP4 sub-warp decode and MXFP8 prompt (Blackwell FP4/FP8 only), DSM cluster / 4-CTA kernels (`sm_90+`), Wide-64 verify and UBTree trees (pay off only with every expert in VRAM; our verify cost is the CPU-expert round trip), IQ1/IQ2 formats, Volta/Pascal/Turing fixes, Metal/SYCL/HIP guards, multi-GPU routing. DFlash2: we measured it slower than MTP (73 vs 77-81 tok/s); #8341 gets +20.9% from it on a resident 3090 with draft length 7 (`STRATA_DF2_SPEC7`) and `--draft-conf 0.35`, so a retest at those settings is cheap but low priority.

Swapping latest onto upstream's `q4_lite` engine instead of porting is a stack change (AGENTS.md "One stack": PolyStrata) and is not recommended without a 3070 measurement; its 8 GB + RAM-expert path is unmeasured anywhere upstream.

## 6. Order of work

1. a9aa1aad: wire `fused::experts_native` (a Qwen4-shape copy with the `kqd4` pair, built like `moe_fused_iq_q36.cu`) into `strata-poly`'s Qwen4 MoE read, pointer table over cache + staged slots; A/B with `engine/bench/prefill_profile.py` (14.8K and `--follow 3300`) and the KLD gate. Upstream's own rule keeps 40-79-SM cards on staged launches only (an RTX 5070 with experts partly in RAM was 4.7% slower fused), so measure, don't assume.
2. a9aa1aad: QSA prompt attention under BasinKV (row 2), checked against llama.cpp on a >2K-token prompt with `bench/parity/`.
3. Rows 3-6, each one A/B on the ledger.
4. Row 7 priced offline first, then cherry-picked into `spec/` if the sim shows a gain.
5. Rows 8-9 with dc139802 after `--batch-mtp` lands.
