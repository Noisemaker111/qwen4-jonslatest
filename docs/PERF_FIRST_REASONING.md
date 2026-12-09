# Time to first reasoning token: ledger

The number: **seconds from a chat request to its first reasoning token** (`first_reasoning_s`), on latest
(`qwen4-jonslatest`, xhigh) on the RTX 3070. Target: under 1 s for any prompt, cached or not.

Read this before any experiment on prefill or first-token speed, and add a row for each one.

## Now (2026-12-06, engine `08db049`)

| Case | first reasoning | of which the prompt read | notes |
|---|---|---|---|
| Real OpenCode chat, fresh (17.8K prompt, 13,971 new) | 7.88 s | 7.84 s (1,783 tok/s) | 3,802 tokens (system + tools) reused |
| Real OpenCode chat, turn 2 (21.2K, 3,319 new) | 3.94 s | 3.17 s (1,046 tok/s) | gateway `ready_s` 0.625 s before it |
| `prefill_profile.py` 14.8K uncached | 6.9-7.1 s | read() 6.5-6.7 s | first token 0.3 s after the read |
| `prefill_profile.py --follow 3300` (turn 2) | 2.7-3.0 s | read() 2.2-2.4 s | ~0.5 s outside the read |

Measure with `python research/external/PolyStrata/engine/bench/prefill_profile.py --exe <abs exe> [--follow 3300]
[--trace] [--env K=V]` (gateway unloaded: `curl -X POST http://127.0.0.1:11435/v1/unload`). Each read of several
packs logs one line: `strata-poly: read N tokens in T ms: P packs, residual rows on the host|card, expert staging
..., experts copied X MiB ahead + Y MiB inside calls; the host copied them out of RAM for Z ms`. `--trace` needs
`engine/bench/cupti_trace.dll` (build line at the top of `engine/bench/cupti_trace.cpp`; MSVC from
`tools/build_poly.py`'s `build_msvc_cuda_env()`).

## Floor (RTX 3070: 162 INT8 TOPS dense, 81 FP16 TFLOPS with FP16 sums / 40.6 with FP32, 448 GB/s; PCIe 4.0 x16 ~24 GB/s)

14.8K-token uncached read, measured by CUPTI trace (`bench/logs/speed_ttfr/base.csv`):

| Stage | Now | Floor | Gap | How the floor is counted |
|---|---|---|---|---|
| Quantized matmuls (experts, projections, shared expert, HC inject) | 2.84 s (12-26% of INT8 peak); 2026-12-09 trace of `34a6698` (`bench/logs/trackk/trace_base.json`): int8 products ~2.5 s + 0.26 s quantizing, of a 5.06 s busy card in a 6.61 s read: Q5_K qkv 0.58, Q8_0 projections 0.58, IQ4_XS experts ~0.67, Q4_K experts ~0.44, Q6_K 0.20; gaps between their launches 33 ms in all | 0.83 s (0.50 s by ops alone) | 3x | per kernel below: 8.17e13 int8 ops / 162 TOPS, and bytes / 448 GB/s where they bind |
| Attention, 11 full layers | ~1.0 s (cuBLAS 0.57 s at ~35 TF + unfused softmax/scale/group 0.43 s) | 0.25-0.5 s | 2-4x | 2.0e13 FLOPs causal / 81 or 40.6 TF |
| Hyper-connection norms/mixes (`q4_gr_*`, split) | 0.84 s | ~0.2 s | 4x | 32 KB/token residual, ~6 passes a layer / 448 GB/s |
| GDN (chunked scan, conv, norms) | 0.46 s | ~0.1 s | 4x | memory-bound |
| GPU idle inside the read | 0.9 s | 0 | - | routing sync per pack 0.48 s, residual/copy-engine waits 0.22 s, first layer upload 0.07 s |
| Expert upload (15.1 GB not in VRAM) | fully overlapped | 0.63 s | - | bytes / 24 GB/s; overlappable with compute |
| Before the read (cache compaction, first layer's experts) | ~0.3 s | ~0 | - | 1.4 GB of on-card expert moves to lend VRAM to the prompt |
| **Total 14.8K** | **~7.0 s** | **~1.4-1.7 s** | **~4-5x** | (int8 products' floor corrected 0.46 -> 0.83 s on 2026-12-09: experts and hc_up are bound by bytes) |

3.3K-token turn 2 (`--follow 3300`): card busy 1.56 s of a 2.28 s read; the read is bound by the host copying all
15.2 GB of experts out of the mapped model file at 7.2 GB/s (2.1 s). Floor: max(compute ~0.35 s, upload 0.63 s).

## Int8 products, kernel by kernel (2026-12-09)

Counted from the GGUF's own tensors (40 layers: 30 GDN, 10 attention) for the 14,820-token read in 2,048-token calls,
against the 2026-12-09 CUPTI trace of `34a6698` (`bench/logs/trackk/trace_base.csv`, every tile variant summed). Ops =
2 x tokens x rows x columns; bytes = weights read once a call (the read is layer-major, 8 calls a layer, and a call
re-reads every weight it uses) + int8 inputs + fp32 outputs written. The "redesign" column is the one change the Nsight
Compute run (`bun colab/klab_run.ts ... --ncu`, waiting for a Colab card) has to confirm or kill; its predicted time
assumes the redesigned kernel reaches 55% of 162 TOPS or 80% of 448 GB/s, whichever binds.

| Product (trace kernels) | Now | Ops / floor | Bytes / floor | Binds | % of peak now | Redesign the profile tests | Predicted |
|---|---|---|---|---|---|---|---|
| Experts gate+up, IQ4_XS (7,900 launches, tiles 16-128 rows) | 0.676 s | 1.99e13 / 0.123 s | 112 GB / 0.250 s (91 GB = 11.4 GB of weights x 8 calls; 19 GB fp32 out) | bytes | 18% | a pipelined kernel: raw weights in a 3-stage cp.async ring, decoded to int8 by a producer warp group while the other warps run the MMAs (no block-wide barrier between decode and products), 32 x 32 warp tiles; cached and staged experts in one launch a tile class | 0.31 s |
| Experts down, Q4_K (7,900 launches) | 0.499 s | 9.9e12 / 0.061 s | 90 GB / 0.201 s (48 GB weights x 8; 39 GB fp32 out) | bytes | 12% | the same kernel; 27% of today's time (137 ms) is in the 16-64-row tiles of small experts, which it runs at the same rate | 0.25 s |
| attn_qkv_gate, Q5_K (30 layers, 385 launches) | 0.578 s | 2.24e13 / 0.138 s | 27 GB / 0.061 s (22 GB fp32 out) | ops | 24% | the same pipeline on a dense 64 x 128 tile (compute-bound: the tensor pipe's busy share is the whole question) | 0.25 s |
| Q8_0 projections: ssm_out, attn q/k/v/output, shared expert, hc down-inject, beta (2,400 launches) | 0.575 s | 2.44e13 / 0.151 s | 47 GB / 0.104 s (21 GB of int8 inputs: hc down-inject reads 8,192 a token, 80 a token-layer) | ops | 26% | the pipeline, plus one launch for the matrices that share an input (attn q+k+v, shared gate+up): hc down-inject's 260 rows make 5 weight tiles, 80 blocks for 46 multiprocessors | 0.27 s |
| hc_attn_up / hc_ffn_up, Q6_K (640 launches) | 0.203 s | 5.0e12 / 0.031 s | 40 GB / 0.090 s (39 GB = its 8,192-wide fp32 output) | bytes | 15% | nothing to pipeline (K = 256 is one stage); the cost is writing 32 KB a token twice a layer: the product fused into the `q4_gr_*` kernel that reads those rows, so they never reach DRAM | 0.11 s |
| **All five** | **2.53 s** | **8.17e13 / 0.50 s** | **0.71 s** | | **20%** | | **1.19 s (-1.34 s of card time)** |
| (activation quantizing, `i8m_quantize4`, 3,745 launches) | 0.262 s | - | ~99 GB / 0.22 s | bytes | 84% of its floor | fold the quantizing into the kernels that make those rows | - |

What it shows:
- No format caps the products. IQ4_XS's 16-value codebook is a lookup to exact int8 (-127..113), so it is still a
  tensor-core product; Q4_K/Q5_K/Q6_K/Q8_0 are linear. The caps for this method are bytes: every 2,048-token call re-reads
  the layer's weights (139 GB of the experts' 202 GB), and the experts' down and hc_up write fp32 rows (78 GB).
  `--prompt-batch 4096` would halve the weight re-reads (experts' floor 0.45 -> 0.30 s), if the VRAM for the bigger
  buffers fits and the read's tokens stay the same.
- In the steady state no single limit explains 20%: an m16n8k32 product takes 4 multiprocessor clocks of tensor time,
  its ~15-19 warp instructions (MMA, 4 conversions, 4-8 FMAs, ldmatrix, scale reads) ~4-5 clocks of issue, and its
  ~384 bytes of ldmatrix ~3 clocks of shared memory. Today it takes ~20. Track K (the conversions), narrower tiles and
  the upstream fused kernels were each measured and lost (rows 7, 7a, 7b). The profile decides between three causes:
  barrier stalls (decode and products in turn in one block a multiprocessor), long-scoreboard stalls (global reads not
  hidden at 8-16 warps), or shared-memory throttling (bank conflicts, small warp tiles).

## A small pass's floor (2026-12-09, RTX 3070, latest `63aea7c` + `read's wall` counters)

A pass of 2.5-4K tokens takes 2.05-2.45 s (24 runs, `bench/reload_first_chat.py`): each of its 40 layers is 40-90 ms,
the time the stager takes to copy that layer's ~370 MB of experts outside VRAM out of the mapped model files (1.8-1.9 s
for ~14.8 GB, ~8 GB/s), while the card waits on it 0.25-0.43 s in all. So a small pass costs ~1.9 s however few its
tokens; a 16,384-token pass is card-bound instead (6.3 s, routing waits ~4.6 s). The stager copies **every** expert
outside VRAM for the next layer, because it runs a layer ahead of that layer's routing (`plan_ahead`).

Would copying only the routed ones pay? Only if a small pass routes to well under all of them. From the expert profile
(`obl-iq4.eprof`, every layer's use counts over real chats), tokens drawn independently at top-8 reach **99.6% of a
layer's experts at 2,600 tokens** (median over 41 layers, least 96.5%), 98.8% at 1,000 and 100% at 4,000. A real
prompt's tokens are not independent (one topic routes narrower), so this is an upper bound; the engine now prints the
real share per read (`read's wall: ... routed to X% of the experts outside VRAM a layer`, PolyStrata `11b3f23`). If
the real share at 2.5-4K is also >~95%, copying only the routed experts saves <5% of the 1.9 s and closes this method:
the floor of a small pass is then the bus, ~0.6 s for 14.8 GB at ~24 GB/s, reachable only with the experts already in
pinned memory (the pinned mirror, +15 GB of RAM; `STRATA_POLY_MIRROR`), not by choosing fewer.

## What the design rests on

| Assumption | Kind | Note |
|---|---|---|
| 8 GB card, 64 GB RAM, PCIe 4.0 | law (this PC) | |
| 15 GB of experts can't stay in VRAM, so a long prompt uploads all of them | law for this model at 4-bit | every expert gets tokens past ~1K prompt tokens |
| Quality: no expert skipping, no lower precision without a measured eval | requirement (AGENTS.md) | |
| Matmuls dequantize to int8 per 32-value block and convert sums to float each block | choice | the 6x gap's main cost |
| Prefill attention past 4,096 tokens goes through BasinKV's unfused path (needs per-piece max/sum) | choice | flash kernel lacks the max/sum output |
| Expert cache lends VRAM to each read and refills after it | choice | costs ~0.25 s a multi-pack request |
| Experts stay in the mapped file, copied by CPU into bounce buffers | choice (RAM footprint) | turn-2 bound |
| Routing tables built on the host each pack | choice | a sync per pack |
| Cross-chat reuse only at the `sys_at` checkpoint | choice | GDN state can only resume at a saved checkpoint |

## Experiments

| # | Hypothesis | Predicted | Measured | Kept |
|---|---|---|---|---|
| 1 | Pinned RAM copy of experts (`STRATA_POLY_MIRROR=1`) removes the host-copy bound | turn 2 -0.5 s | 14.8K read 6.70 -> 6.62 s (no gain, card-bound); turn-2 read 2.43 -> 1.96 s, first token 2.95 -> 2.51 s; load 2.1 -> 4.6 s; +15.1 GiB pinned RAM (private 9.1 -> ~24 GiB) | No: costs cold load and 15 GiB of locked RAM (Jon's call) |
| 2 | Upload experts in 4 MiB pieces so small copies don't wait behind 41-127 MiB ones on the one copy engine | -0.5 s idle | trace idle 0.92 -> 0.64 s, but alternating A/B end to end within noise (14.8K 6.54/6.70 vs 6.53/6.54 s; turn 2 2.22/2.26 vs 2.24/2.28 s) | No, reverted |
| 3 | More stager threads (8, 12) speed the host copy | turn 2 -1 s | turn-2 read 2.40 / 2.22 vs 2.43 s | No, reverted (more CPU, little gain) |
| 4 | Track H: run the next pack's layer head (norms, attention/GDN, router) inside this pack's routing wait (`STRATA_PIPE_HEADS`, PolyStrata `b4e588c`/`7004c28`, 3 residual parts on the card, Qwen4's `gr_inj_ffn_` double-buffered, checkpoints saved before the next head) | -0.48 s card idle | bit-exact (logits dump sha equal on/off); 14.8K read off 5.95-6.47 s vs on 6.27-7.26 s over 4 interleaved sets, turn 2 no better; trace: the routing gaps fill, but the read's other copies (36 GB of residual rows on the one copy queue, checkpoints) take the time back | No, removed (`ea06269`) |
| 5 | The host's 4.2 s "routing wait" is card idle | - | no: the card idles only ~0.5 s of it; the rest is the host ahead of the card waiting for its queue (the wait rose to 5.1 s when other host stalls went, while the read got faster) | - |
| 6 | Track H: the first read after load makes pinned buffers inside its own time (checkpoints after the first go to pageable memory and hold the host at each pack; 463 MiB of host residual rows; staging pins): make them at load (`STRATA_LOAD_PINS`, default on, PolyStrata `ea06269`; 8 checkpoints + 16K tokens' rows, ~1 GiB pinned, the RAM a long chat leaves pinned anyway) | -0.2-0.3 s on the first read | 4-bit 14.8K read 6.07 -> 5.93 s median (5 of 5 interleaved pairs faster, -0.14 s mean); turn 2 unchanged (1.98 vs 1.96 s); 6-bit DP-Q6Q8-29G 6.74 vs 6.76 s (2 pairs, noise) | Yes, on the branch (not latest yet) |
| 7 | Track K (`feat/prefill-matmul-leap` `8fe61ac`): the int8 MMA's int32 sums become floats by one FADD (sums started at the bits of 1.5 * 2^23) instead of an int-to-float conversion, which runs at 16 a clock on sm_86/89, so the conversions, not the tensor cores, would set the pace | matmuls up to -50% | Colab L4 (sm_89, 3070-sized pool), `PHASE=kernel`, 2026-12-09: same bits everywhere (all 7 product hashes equal; 14.8K frozen logits through BasinKV sha equal, KLD 0; memcheck 0 errors) but **slower on every product**, 3 interleaved reps: experts gate/up 2.43 -> 2.48 ms (+2%), down 1.57 -> 1.62 ms (+3%), qkv_gate Q5_K 2.58 -> 2.60 (flat), attn_q Q8_0 1.48 -> 1.63 (+10%), ssm_out Q8_0 0.61 -> 0.66 (+8%), hc_down Q8_0 0.23 -> 0.26 (+12%). The conversion was not the limit (the kernels run at 13-35% of the 3070's int8 peak either way); the slowdown is likely the register moves that start each MMA from a constant (not measured) | No (branch kept for the record, not merged) |
| 7a | Narrower int8 tiles give the 3070 (100 KB shared memory a multiprocessor) more blocks a multiprocessor, so one block's decode overlaps another's products (`STRATA_I8M_MAXNJ`, `feat/i8m-occupancy` `2b31239`) | matmuls -10-30% | RTX 3070, `poly_i8m_bench`, 3 interleaved reps, same bits: every product slower or flat at a cap of 4 (IQ4_XS experts 1.93 -> 2.02 ms, Q5_K qkv 2.51 -> 3.77, Q8_0 attn_q 1.45 -> 1.60; Q4_K down 1.25 -> 1.24) and slower at 2 | No |
| 7b | Upstream Strata #8211's fused int8 expert kernels (`STRATA_PF_FUSED=1`, in latest since `b6a19dd`, opt-in) beat the grouped products on the 3070 | experts -20% | RTX 3070, `bench/prefill_ab.py` on latest `34a6698`, 3 interleaved pairs: 14.8K read 5.90-6.01 s default vs 6.08-6.20 s fused (first token 6.26-6.40 vs 6.43-6.54 s), turn-2 read 1.84-2.34 vs 1.86-1.96 s; tokens differ from token 3 (other summation order) | No |
| 8 | Cold-file case (model files out of Windows' file cache, e.g. after a game): where the 4 s goes | - | same 15K probe, Dec 9 (LOG 00:25): first reasoning 10.54 s cold vs 6.58 warm; the engine's own read line: host expert copy **6.6 s cold vs 2.0 s warm** for the same 15.1 GB, read 10.15 vs 6.23 s. The drive (WD Green SN350 2 TB, QLC, DRAM-less, 91% full) read unbuffered by `bench/disk_read_bw.cpp`: **1.4-1.9 GB/s** at 4-16 MiB x 1-8 in flight, **1.0 GB/s** at 512 KiB x 12 (the stagers' pattern), against a ~3.2 GB/s rating. ~13.8 GB from disk at that rate is 7.3-9.9 s against a 6.2 s card-bound read: the cold read is drive-bound, ~2 s above the drive's floor | - |
| 9 | Pinned copy filled lazily (`STRATA_POLY_MIRROR=lazy`, PolyStrata `feat/lazy-mirror` 880f1f6): pinned empty on 4 threads from the load's end, the first read copies each expert it stages from the file into a slot of its own | turn 2 as experiment 1 (-0.5 s) with no load cost | RTX 3070, `bun bench/host_mem_proof.ts` 2026-12-09 2:45-3:05 AM vs `34a6698`, same text every run. Fast warm x3: turn 2 **0.90 -> 0.65 s**, decode 65.1 -> 68.7, 3 chats 13.4 -> 11.4 s, but first reasoning **6.46 -> 8.48 s**, 15K read 2,351 -> 1,785 tok/s, server ready 3.8 -> 6.0 s, min free RAM **23.3 -> 12.0 GiB**. Cold x2: first reasoning 7.89 -> 10.01 s, engine load 4.7 -> 5.6-6.1 s. The engine's own read is unchanged (6.1 vs 6.2 s); the 2 s goes to `cudaHostRegister` of fresh pages holding the driver while the read runs (pinning ends 1.9-4.1 s after load). Smart: load 4.0 -> 9.0-21.5 s, first reasoning 8.2 -> 14.2 s, min free RAM **0.38 GiB**, one read 23.5 s (lazy fills reading from disk after the 26 GiB pin pushed the files out of the cache) | **No**: loses load, first reasoning and RAM. A smaller copy is closed too (`bun bench/hot_cover.ts`): a 2,803-token turn-2 read touches 99% of the RAM-side experts, so the hottest 3 GiB hold only 22% of a prompt read's bytes (13% smart), though 45% of decode's uses |
| 10 | Cold-file read issued ahead: the after-load expert read (`read_cached()`) with 8 x 8 MiB reads in flight in file order instead of one 16 MiB read at a time (PolyStrata `feat/cold-read-ahead`) | cold first reasoning -0.5 to -1.5 s | the drive through the file cache: 3.0-3.1 GB/s at 8 x 8 MiB against 1.2-1.6 GB/s one at a time and 1.1 GB/s page faults (`bench/disk_read_bw.cpp` cached/touch modes). RTX 3070 cold x3 vs `34a6698` (2c1c012, read started with the load): first reasoning 8.27 -> 7.71 s, 15K read 1,831 -> 1,968 tok/s, host copy 3.7 -> 1.9 s, **but load 4.4 -> 7.9-8.7 s** (it took the drive from the load's reads); warm x3 unchanged. 447c685 holds the read until the load ends (cold x3, warm x2, 3:42-3:52 AM): load 4.4 -> 3.7 s and ready 6.0 -> 5.5 s, but first reasoning 8.66 -> 9.02 s, first tool 10.19 -> 10.63 s, 15K read 1,749 -> 1,678 tok/s; warm unchanged. Process start to first reasoning is the same either way (base 14.7 s, 447c685 14.5 s, 2c1c012 17.6 s): the drive gives ~1.3 GB/s across the cold start whichever reads go first, against 3.0 GB/s for large reads alone. Off-card follow-up (LOG 4:30 AM): the experts are mostly not the wall; Qwen4's PLE layer (layer 1) waits on ~94.6K random 4 KiB pages of the 21.8 GB PLE table (0.9-2.5 s on this drive), so a stager that reads experts in large requests can gain ~0.4 s at best, inside the drive's own 1 s run-to-run spread; not built. Branch deleted | **No** |

## Next, by gap

1. Int8 products (2.0 s to win): the kernel, not the launches. The 2026-12-09 trace puts all gaps between the
   products at 33 ms, and `poly_i8m_bench` puts one layer's 16,384 expert rows in 4 launches within ~10% of the
   engine's ~20 launches, so one grouped launch wins <= ~0.1 s. The kernels run at 15-29% of 162 TOPS on the 3070;
   ruled out: the int-to-float conversion (Track K), narrower tiles (row 7a), the fused upstream kernels (row 7b).
   Next: profile it (Nsight Compute on a Colab L4: `colab/job_poly_branch_check.sh PHASE=klab NCU=1`), then a
   pipelined kernel whose decode overlaps its tensor-core work.
2. Turn 2's host copy (1.5 s to win): a pinned copy filled lazily by the first read's own staging (no load cost),
   if Jon accepts ~15 GiB of locked RAM while the gateway is loaded; else a fault-free way to DMA from the file.
3. Attention past 4,096 tokens (0.5 s): a max/sum output from the flash kernel so BasinKV's pieces can merge.
4. Per-request cache compaction and refill (0.25 s a turn): evict instead of moving experts on the card, refill
   off the first-token path.
5. Routing tables on the card (0.3-0.5 s idle).
6. Hyper-connection kernels fused (0.6 s).

## The 19.6K-token first chat, process-cold through the gateway: where 14.2 s goes and what each part's floor is (2026-12-09)
The number Jon sees is the T3 OpenCode first chat after a load (19,631 tokens; Lead's proof chat 6:53 AM, 14.2 s to first reasoning). The 6.4 s this file reported before is a lone 15K prompt with a warm engine, which no client sends.

| Part | 6:53 AM | Best measured today | Floor and what holds it |
|---|---|---|---|
| Load (process start to ready) | 4.14 s | 3.3-3.4 s (`warm_tail_proof` 7:14) | engine `loaded in 1.8 s` (2,206 experts, 3.5 GiB to VRAM); the rest is the process, CUDA and server start: no breakdown yet (STRATA_LOAD_PROFILE) |
| The client's start (3.5-3.8K system turn + tools) | 0 reused (the kept start was the other client's) | restored from a host-RAM pin in 52 ms; Fix 1's warm read (one pass, ~2.9 s, partly hidden by the load) | ~0.05 s: every client's start pinned and reloaded at load, no pass |
| Read | 9.32 s, two passes (16,384 in 6.87 s + 3,246 in 2.15 s) | 15.1K new tokens in one pass 6.33-6.42 s | one pass = 1.24 s + 0.309 ms a token: the fixed part is the host copying ~14.8 GB of experts out of the mapped files (1.8 s at ~8 GB/s, overlapped); the per-token part is the prompt matmuls at ~19 effective TFLOPS against the 3070's ~80 dense FP16 tensor peak (the int8 kernel work, `feat/i8m-lb2`) |
| First token after the read | 0.73 s | 0.46-0.88 s | one decode step is ~15 ms: the gap (end of read, last token, `<think>`) is not broken down yet |
| **First reasoning** | **14.2 s** | ~10.5 s with every client's start pinned (3.3 + 0.05 + 6.4 + ~0.7) | below that: the read's matmuls, then load |

The second pass alone is ~2.5 s of this chat (8.92 s two-pass vs 6.4 s one pass for the client whose start is kept); merging it costs a chat arriving during the first 16K ~1.2 s, so it stays off. The lever that removes it without that cost is the start: a client whose start is restored reads ~15.8K, one pass.
