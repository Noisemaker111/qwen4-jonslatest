# Osmantic / ODS audit (2026-12-06)

Scope: every public repo under `github.com/Osmantic`, read at code level, mapped to `Qwen4-35B-A3B-OBLITERATED` on PolyStrata (RTX 3070 8 GB, 3900X, 64 GB).
Clones were shallow, in `%TEMP%\osm` (outside this repo).

## Verdict

Osmantic writes **no inference engine and no kernels**. ODS is an installer/orchestration product around stock llama.cpp, vLLM, LiteLLM and ~170 Docker services; MMBT is a benchmark-results repo. There is nothing to port at kernel, quantization, offload or PCIe level, and nothing that beats what PolyStrata already does for expert streaming, KV or checkpoints.

One idea is worth building: **lossless copy-from-context (n-gram / prompt-lookup) drafting, stacked with our MTP drafter**. ODS turns it on by default and measured 3–7x faster copy-heavy edits with zero change on novel text. PolyStrata has no such drafter today (its `ngram_rows` is the PLE n-gram *embedding*, not a drafter; LOG 2026-12-05 queued "prompt lookup" from the qwengine audit but it was never built).

## Repos

| Repo | What it is | Relevant to us |
|---|---|---|
| `Osmantic/ODS` (8.1K stars, Python/Shell/TS, pushed 2026-12-06) | "Osmantic Deployment System": one-command local AI stack. Hardware detect → pick a GGUF from a 61-entry catalog (`ods/config/model-library.json`) → start llama-server (CUDA/Vulkan/Metal/SYCL) or vLLM, LiteLLM gateway, dashboard, Portal/Pixel agent, Open WebUI, n8n, SearXNG, ComfyUI, etc. | Only its llama-server launch policy (below). |
| `Osmantic/MMBT-Messy-Model-Bench-Tests` (48 stars) | Raw agent-task benchmarks and rig studies on 2× RTX PRO 6000 Blackwell, DGX Spark, Strix Halo, M5 Max. | Context only: Qwen3.6-35B-A3B Q8_0 cross-host prefill/decode; "thinking is net-negative" on their agentic microbench for 27B and 397B. |

No other public repos. ODS has ~8.5K PRs, almost all installer/portal fixes (e.g. #8485 slot/context desync, #8484 container allocation diagnostics).

## What ODS does to llama-server (all the engine-relevant code)

Sources: `ods/extensions/services/llama-server/README.md`, `ods/installers/macos/lib/native-checkpoint-args.py`, `ods/extensions/services/dashboard-api/model_mtp.py`, `ods/scripts/qualify-mtp.py`, `ods/bin/ods-host-agent.py`.

1. **`--spec-type ngram-mod` on by default** (CUDA + CPU + Metal). Drafts by matching n-grams already in the context (`n-match 24`, `n-min 48`, `n-max 64` drafts), verifies with the target → output identical. Their numbers:
   - RTX 5090, Qwen3.5-27B Q4_K_M: copy-heavy edit of a 6.1K-token file **89.5 s → 13.3 s**; whole-file rewrite **70.1 → 15.6 s**; JSON-escaped prior file only 70.3 → 60.6 s; novel generation and 24K prefill **±0.5%**; VRAM unchanged.
   - M4 Mac mini, Qwen3.5-9B: 135.6 → 41.1 s, accept 84% / 72% / 57%.
   - Requires speculative checkpoints for hybrid (recurrent) models — llama.cpp b8842+; older builds silently disable it on Qwen3.5-style hybrids.
   - Env allows stacking: `--spec-type ngram-mod,draft-mtp`.
2. **MTP qualification gate** (`model_mtp.py`): MTP only recommended after ≥3 paired baseline/MTP samples of ≥128 tokens on the exact (model SHA, runtime SHA, hardware, context, draft-n) signature, with ≥1 accepted draft, and ≥5% median gain; default `draft-n = 2`, K/V for draft `q4_0`. We already gate harder (bit-identical tokens + accept rate).
3. **`--ctx-checkpoints 32`** per slot (b8210 kept 8: editing turn 3 of 12 cost 84.3 s vs 33.4 s). PolyStrata already has prompt checkpoints, async checkpoint saves, VRAM park slots (`conversation_snapshot.cpp`, `STRATA_CKPT_ASYNC`, `STRATA_PARK_VRAM_MIB`) — nothing to take.
4. `--n-cpu-moe`, `--fit-target`, `--ubatch-size ≤512`, `--cache-ram` exposed as operator knobs only; no per-model expert placement logic. PolyStrata's VRAM/RAM expert tiers, router lookahead and foresight swap are far ahead.
5. Catalog entry `qwen3.6-35b-a3b-ud-q4`: UD-Q4_K_M, 24 GB VRAM tier, 59 tok/s estimate on DGX Spark — no low-VRAM recipe for A3B MoE. ODS does not target 8 GB for this class.

## MMBT numbers worth knowing

- Qwen3.6-35B-A3B Q8_0, llama.cpp: Blackwell sm_120 decode collapses at 16K ctx (19.8 tok/s) and the MoE path crashed (SOFT_MAX bug); vLLM FP8 gets 49.3. Lesson for us: stock llama.cpp CUDA MoE paths have size-mismatch cliffs; our own engine is the right call.
- "Thinking net-negative" (27B: 35/60 no-think vs 29/60 think; 397B 82→72) on closed-vocabulary/length-bound tasks. Our goal fixes `xhigh`, so this is not actionable, but it is a reason the quality gate must stay on real evals (HE/GSM8K/AIME/LCB), not tasks with format traps.

## Mapping to our stack

| Idea | PolyStrata today | Expected impact on 3070 | Risk |
|---|---|---|---|
| Copy-from-context drafter stacked with MTP | Missing | Agent/OpenCode turns that rewrite or quote files: decode 73.5 tok/s → est. 150–300 tok/s on copy spans (MTP caps at 3 drafts; n-gram drafts up to 64 at ~70–85% accept). Novel text: 0% (fallback to MTP). Prefill/first reasoning: none. VRAM: ~0 (host-side suffix index). Quality: lossless. | Verify-window cost: a 64-token verify through 40 MoE layers touches many more experts than a 4-token one → more PCIe misses. Must cap draft length by the expert-miss cost model, not blindly at 64. |
| ctx-checkpoints 32 | Already present (better) | — | — |
| MTP paired qualification | Already stricter | — | — |
| `--n-cpu-moe` / fit target | Already far ahead | — | — |
| Multi-host router / LiteLLM | Out of scope (one stack) | — | — |

## Plan (ordered)

1. **Measure the ceiling first (minutes).** Replay 3 real OpenCode transcripts from `bench/` through a Python suffix-match simulator over the token stream: for each decode step, longest suffix match (≥3 tokens) in prompt+output, count how many next tokens it would have predicted correctly. Output: fraction of decode tokens coverable and mean run length. Go/no-go: ≥15% of decode tokens in runs ≥8.
2. **Host-side suffix index + drafter in `engine/src/core/mtp.cpp`'s spec loop.** Rolling hash of last n tokens → positions (per sequence, updated as tokens are accepted). At each step: if a match of ≥`n_match` exists, propose up to `k` continuation tokens; else MTP drafts as now. Verify through the existing check window (already CUDA-graphed); widen graph buckets to 8/16/32. Choose `k` by the existing `spec_admission` cost model, extended with expected expert-miss bytes for a k-token window. Gate: bit-identical tokens vs no-draft on the 40-task quality set + `poly_basinkv_test`.
3. **Batch path.** For `--batch 3`, allow per-sequence draft lengths (copy-heavy chat gets 16, others MTP 3) so multi-chat total tok/s does not drop; measure N=1/2/3/4 against 50/89/102/124.

Proof required: cold OpenCode `delegate_task` doing a file rewrite, decode tok/s before/after, and token-identical output.
