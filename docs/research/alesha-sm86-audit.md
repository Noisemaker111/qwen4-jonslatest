# alesha-pro/Strata `sm_86` commits vs PolyStrata on the 8 GB RTX 3070: what transfers

*2026-12-07. Code-level audit plus one CPU-only measurement, no GPU used. Upstream: `alesha-pro/Strata` (a fork of `Niko1221/Strata`), branches `main` / `qwen4-sm86` / `qwen4-ultimate-sm86`, fetched shallow into `research/external/Strata`. Ours: PolyStrata `jons-exp-latest` `a76aaa1`. Ports on PolyStrata branch `feat/exp-sm86-kernels` (`0a38241`, `4b015c8`).*

## The answer

1. **Almost nothing here is a cherry-pick for us, for one structural reason.** Every kernel commit is gated to upstream's `q4_lite` engine (`STRATA_Q4_OPT`, `engine/src/program/generate.cpp`, `engine/src/prefill/*`) on a **24 GB RTX 3090 with all 10,240 experts resident**. Latest runs Qwen4 on `strata-poly` (`engine/src/poly/qwen4.{cpp,cu}`), which has its own prompt experts (`mmq_own.cu` -> `gemm_iq_i8_grouped`, already int8 tensor cores), its own GDN (`gdn_mma.cu`, one fused launch), its own hyper-connection kernels, and never calls `native_expert_i8`, `gr_upmix` or `gdn_rec_tc`. Same finding as [`strata-pr8211-audit.md`](strata-pr8211-audit.md) §2.
2. **Ported: SuffixDrafter v5 (`758f359`)**, the one piece latest actually runs (`--lookup 3`, every solo round). Priced on 3.8M real decode tokens: **+1.0% decode pooled (77.7 -> 78.5 tok/s), +3.8% on Qwen4's own sessions (80.0 -> 83.0)**, text unchanged, free on the GPU.
3. **The non-evicting prompt buffers (`2fd47f2`) do not carry over**, and our open item #4c needs a different fix: upstream borrows an idle, already-mapped K/V tail; poly's K/V is grown on demand and gives unreached rows back, so there is no idle tail. Poly already does the rest of `2fd47f2` (borrow only the shortfall, move hot experts out of the cut). What remains of #4c is the buffers' size (~970 MiB), so the second port is upstream's `STRATA_PF_TAKE_LIST=1` diagnostic adapted to poly, which lists every piece on the next 3070 run.

## Ranking

(a) applies to the 3070 + PolyStrata? (b) expected win on the 3070, (c) effort / risk. Ordered by what it buys us.

| # | Upstream | What it is | (a) Applies? | (b) Expected on 3070 | (c) Effort / risk |
|---|---|---|---|---|---|
| 1 | `758f359` SuffixDrafter v5 | 6-gram index + cursor + 8 ends in the copy-from-context drafter | **Yes**: `strata_spec` is linked into `strata-poly`; `main.cpp:575/824` calls it every solo round | **Measured offline**: accepted lookup drafts 16.5 -> 19.1% of decode, decode +1.0% pooled, +3.8% Qwen4 sessions (window 4) | **Ported** (`0a38241`): 80 lines, same API, `STRATA_SUFFIX_V5=0` = old drafter exactly; +64 MiB host RAM a session |
| 2 | `2fd47f2` KV_LEND / LEND_FREE / PF_TAKE_LIST | Prompt buffers on the unreached K/V tail instead of expert slots | **KV_LEND no**: needs a K/V mapped to `max_context` up front (`qsa_set_kv_elastic(true, o.max_context)`), gated off for `--batch` and `serve`; poly's caches grow and give rows back (`engine.hpp:534`). **LEND_FREE**: poly already borrows only `want + quarter - free` (`take_prompt()`, `engine.cpp:3818`) and moves the hottest experts into cold slots (`shrink_cache()`). **TAKE_LIST yes** | KV_LEND 0. The lever for #4c is buffer size; my estimate of the 970 MiB at a 2,048 batch: GDN/attention union ~289 MiB, down rows `dx_` 128, two hyper-connection buffers 64 each, gate/up rows 64, int8 inputs ~30, products' work, rest of the scratch | **Diagnostic ported** (`4b015c8`), off by default, changes no buffer |
| 3 | `c57966e` batch prompt-lookup drafts | Per-slot lookup rows in multi-slot windows | Idea only: poly's `step()` takes one MTP guess per sequence (`--batch-mtp`), no per-slot lookup | Upstream two code-edit streams 261 -> 382 tok/s on a resident 3090; ours would be far smaller (lookup windows cost ~2.2x on 3070, `ngram-lookup-sim.md`) | Large: variable guess rows per sequence in `step()`; price with the sim per slot first |
| 4 | `0ea48cc` int8 TC expert GEMM tile 6 | `mma.m16n8k32` form of `native_expert_i8`, bit-identical, UD-IQ4_XS 8K +17% on a 3090 | **No**: poly's prompt experts never call `native_expert_i8`; they already run on int8 tensor cores (`gemm_iq_i8_grouped`, `i8_mma.cuh`), and `STRATA_PF_FUSED=1` (`b6a19dd`) is the upstream fused path | Ideas only for `i8_mma.cuh` (ldmatrix fragments, `1.5*2^23` seed for an exact float accumulator, conflict-free scale strides): ledger gap #1 (matmuls 2.84 s at 12-26% of INT8 peak) | Medium-large rewrite of our tile; needs the 3070 |
| 5 | `733364d` gr_upmix tiling + GDN prep/scan overlap | Block swizzle by 8, no L2 prefetch; GDN prep k+1 beside scan k on a priority stream | **No as code**: poly's upmix is `q4_gr_upmix_q6k_rows_kernel` (dp4a rows, no tiles); poly's GDN is one `gdn_single` launch (no prep/scan split) | Swizzle idea could apply to a future tiled upmix; GDN 0.46 s at 15K is not split into stages | n/a |
| 6 | `205b0fc` device-hit planning + adaptive slot drafts | MTP drafts only while <= 2 slots run | **No**: our own L4 data has `--batch-mtp` gaining at 4 chats (43.7 -> 52.5 tok/s), so capping drafts at 2 slots would give that back. Device-hit planning is `generate.cpp` serve code (not checked against poly's own `--batch` placement) | negative / 0 | - |
| 7 | `86253c2` sm_86 MMVQ tables + hoisted Q8_0 | Tables for 80+ SM cards; Q8_0 multi-column kernel for 3..8 columns | **No**: the tables key on `sms >= 80` (3070 has 46); the hoisted kernel sits in `launch_multi_n`, which poly's 3..16-column Q8_0 matvecs with `n_out >= 1024` never reach: `native_mmvq()` sends them to `dense_i8_tc` (on by default on sm_80+, `native_mmvq.cu:4744`) | ~0 (only sub-1024-row Q8_0 outputs) | - |
| 8 | `fd2a6fa` batched GDN recurrence | 9..16 one-row slots' GDN in one launch | **No**: only past 8 slots; latest runs `--batch 3` | 0 | - |
| 9 | `0f6ab71` `prompt_attn_i8v3` m8n8k16, G <= 8 | QSA prompt attention for GQA group 8 (Qwen4: 16/2 = 8) | **Not today**: latest skips QSA under BasinKV (`qwen4.cpp` `attn_basinkv()` before the QSA branch, pr8211 audit §1.3). Becomes relevant with that audit's row 2 (QSA top-2,048 under BasinKV) | 0 now | Comes with the QSA port |
| 10 | `6328e2f` fused signed IQ downs | IQ2/IQ3 down projections in the fused prompt kernel | **No**: our pack's downs are Q4_K (UD-IQ4_XS); only an IQ3 down pack would use it | 0 | - |
| 11 | `7dfe678` CPU `strata-vision` | README for a 0-VRAM CPU image encoder | Docs only; PolyStrata already ships `terminal/tools/vision`. Not on the goal's metrics (text agents) | 0 | - |

## The SuffixDrafter v5 measurement

`tools/ngram_lookup_sim.py --drafter v5` mirrors the port line for line (cursor first, then the 6-gram's 8 ends, then the trigram's, first tried keeps a tie). Same data and 3070 cost model as [`ngram-lookup-sim.md`](ngram-lookup-sim.md); run on the VPS from a copy of the session database (`/srv/qwen4/tmp/lookup_sim`).

| Sessions | Drafter | Copies of 8+ the drafter finds | Lookup-accepted share of decode, window 4 | Decode tok/s window 4 | window 16 |
|---|---|---|---|---|---|
| all 108 (3.80M decode tokens) | v1 (latest) | 14.3% | 16.5% | 77.7 | 80.1 |
| | **v5** | **17.2%** | **19.1%** | **78.5 (+1.0%)** | 80.5 |
| Qwen4 only (64.7K decode tokens) | v1 | 22.8% | 21.5% | 80.0 | 89.1 |
| | **v5** | **32.1%** | **27.5%** | **83.0 (+3.8%)** | 91.4 |

Caveats: the Qwen4 subset is small and includes the one looping session `ngram-lookup-sim.md` flagged; the pooled +1.0% is the honest headline and is inside `follow_ab` run-to-run spread, so the 3070 arm below uses forced identical tokens.

## Test arms ready for the 3070 / L4 runner

Branch `feat/exp-sm86-kernels` = `jons-exp-latest` `a76aaa1` + `0a38241` + `4b015c8`. Nothing changes the model's math; every default text is latest's.

1. **Build + unit tests** (L4 wave): `python colab/poly_branch_check_prep.py --base jons-exp-latest --only-trees --tree sm86=feat/exp-sm86-kernels`, then `PHASE=wave` with `WAVE_TESTS="suffix_drafter_test"` added. Pass: builds, `suffix_drafter unit tests: OK`, greedy parity vs base (drafts never change the written tokens).
2. **Drafter A/B, one binary** (3070, forced tokens): `python bench/follow_ab.py --from <decode_probe json of a code-edit turn> --arm v1=<sm86 exe> --arm v5=<sm86 exe> --arm-env v1=STRATA_SUFFIX_V5=0 --repeat 3`. Pass: v5 tok/s >= v1 and identical text; expect +1-4%, most on edit/rewrite turns.
3. **#4c breakdown** (3070, one cold load, no request needed): latest's launch with `STRATA_PF_TAKE_LIST=1 STRATA_VRAM_TRACE=1`. Output: every prompt buffer and scratch piece of 8 MiB or more, plus the staging widths; then one 2K prompt while a chat writes to see the `a prompt's buffers` cut. That list picks the next cut (the GDN/attention union and `dx_` are my bets).

## Next, in order

1. Arms 1-3 above on the next free 3070/L4 slot; merge `feat/exp-sm86-kernels` into `jons-exp-latest` if arm 2 is not negative.
2. #4c: shrink the largest pieces arm 3 names (liveness inside the GDN/attention union; whether the down epilogue can add each expert's weighted rows straight into the layer output instead of keeping all 16,384 `dx_` rows).
3. Ideas worth a 3070 kernel session, not ports: tile 6's exact-int8-accumulate tricks for `i8_mma.cuh` (ledger gap #1); batch lookup rows (row 3) only after the sim prices them per slot.
