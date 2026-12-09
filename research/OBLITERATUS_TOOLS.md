# OBLITERATUS Repository & Model Tools Research

> Dated record (2026-12-05). Its 97% Same top-p target, the word "flagship" and any llama.cpp fallback are retired: the current goal and quality bar are in `AGENTS.md`, live state in `STATE.md`.

*Prepared by Sub-thread 7 for Qwen4 Local Flagship (`ollama/qwen4-jonslatest` on PolyStrata) — 2026-12-05.*

## 1. Official Repositories, Commits & Credits (`CREDITS.md`)

- **Primary Toolkit Repo:** [elder-plinius/OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS)
  - **Version / License:** `v0.9.0`, dual-licensed **AGPL-3.0-or-later** + commercial (`10,114★`, 400+ Python modules across 18 subpackages, 1,500+ tests).
  - **Audited commit (read-only clone at [`research/external/obliteratus`](external/obliteratus)):** `efa56de0cb68261460321f1501f1b3cb7c9729c3` (2026-12-05).
  - **Key Authors & Maintainers:**
    - **Pliny the Prompter (`elder-plinius`)** — [github.com/elder-plinius](https://github.com/elder-plinius), [huggingface.co/pliny-the-prompter](https://huggingface.co/pliny-the-prompter) — project creator & lead researcher.
    - **Joseph Magly (`jmagly` / HF `manitcor`)** — [github.com/jmagly](https://github.com/jmagly) — lead engineer (1,535 commits; authored the native GGUF toolkit PR `#784`, offline shard editor + requantizer PR `#775`/`#781`, vLLM capture PR `#773`, GSQ workflow, and uploaded `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`).
    - **Pliny the Younger (`younger-plinius`)** — [github.com/younger-plinius](https://github.com/younger-plinius) — Lexotomy & control-boundary research (`paper/lexotomy`, PR `#778`).
    - **Lysios Research** — [huggingface.co/OBLITERATUS](https://huggingface.co/OBLITERATUS) org & Lexotomy paper (`paper/lexotomy/paper.pdf`).
    - **Notable code contributors:** `shitcoinsherpa` (17), `rattusrattus` (12), `StellaAthena` (10), `ariannamethod` (4), `ajmeese7` (3), `brianbell-x` (3), `rajamukerji` (2).
- **Flagship Weights Repo:** [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
  - **Audited commit:** `f0e908ccd78b6138c1282bf95c45c3750c72a148` (Apache-2.0, `111.93 GB` BF16 across 3 safetensors shards, author `manitcor` / `LYSIOS public 16 TB`).
  - Also ships `gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf`, `gguf/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf`, `qwen4_detector.py` (SGLang XML tool-call streaming parser), `PROVENANCE.json`, and `documentation/obliteratus_meta.json`.
- **Hosted HF Space:** [huggingface.co/spaces/pliny-the-prompter/obliteratus](https://huggingface.co/spaces/pliny-the-prompter/obliteratus)

---

## 2. How `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` Was Built & Why Stock RadixArk DFlash2 Dropped to `60.7%`

From `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (`README.md`, `PROVENANCE.json`, `documentation/obliteratus_meta.json`, `documentation/SOURCE-README.md`):

### Exact Weight-Surgery Recipe (`obliteratus_meta.json`)
```json
{
  "recipe": {
    "mode": "depth",
    "a_early": 1.35,
    "a_late": 1.65,
    "lex": 0.6,
    "think_scale": 1.03
  }
}
```
1. **Hyper-Connection-Aware CoT-Shielded Harvest:** Activations harvested across all 40 layers at `mlp_hyper_connection[0]` (the 2048-dim mixed residual stream) on an 842-prompt corpus; multi-direction refusal subspace was orthogonalized against the top-24 AIME/MMLU-Pro `<think>` reasoning principal components (`0.969` mean CoT retention).
2. **4-Pass Iterative Representation Surgery (`L6–L39`):** SNR-weighted subspace orthogonalization applied to **all four residual-stream writers**:
   - `linear_attn.out_proj`
   - `self_attn.o_proj`
   - `mlp.shared_expert.down_proj`
   - `mlp.experts.down_proj` (routed MoE expert down projections)
   - **Untouched (100% stock):** `L0–L5`, `visual.*` (vision tower), `mtp.*` (`blk.40` MTP head), `token_embd` (input embeddings), and Gated DeltaNet recurrent state params (`A_log`, `dt_bias`, `conv1d`), plus MoE routers.
3. **Depth-Ramped Task-Arithmetic Blending:** Amplified the surgery delta by **`1.35×` across `L6–L19`** and **`1.65×` across `L20–L39`**.
4. **Surgical Output-Only Lexotomy + CoT-Exit Knob (`lm_head.weight`):**
   - 37-token output-only lexotomy on refusal boilerplate rows in `lm_head.weight` (`lex: 0.6`, zero code/math/STEM tokens touched).
   - **`1.03×` multiplicative row scale on `lm_head.weight[</think>]`** (`think_scale: 1.03`) to prevent post-abliteration runaway thinking.

### Root Cause: Why Stock RadixArk DFlash2 Acceptance Dropped (`60.7%`) While Untouched MTP Kept `87.6%`
Comparing the surgery map above directly against [`models/dflash2/RadixArk-Qwen4-35B-A3B-Dflash2/config.json`](../models/dflash2/RadixArk-Qwen4-35B-A3B-Dflash2/config.json):
- **DFlash2 taps `target_layer_ids = [19, 23, 27, 31, 35]`** (every `indexed_attention` layer from L19 to L35), projects their concatenated `5 × 2048` hidden states into a 5-layer causal GQA+conv drafter, and shares the target `lm_head.weight`.
- **5 out of 5 DFlash2 tap layers sit inside the heaviest surgery & amplification band:**
  - `L19` sits at the end of the `L6–L19 @ 1.35×` band (14 modified layers accumulated).
  - `L23`, `L27`, `L31`, `L35` sit squarely inside the **`L20–L39 @ 1.65×`** band (strongest task-arithmetic delta).
- Because stock RadixArk DFlash2's `fc` fusion projector and 5 drafter blocks were trained on *stock* `Qwen/Qwen4-35B-A3B` intermediate hidden states at `[19, 23, 27, 31, 35]`, the 4-pass subspace excision + `1.35×`/`1.65×` residual-stream amplification shifts all 5 tapped manifolds out-of-distribution (plus `lm_head.weight` has `1.03×` `</think>` scaling and 37-token lexotomy).
- Meanwhile, `blk.40` MTP was **never edited**, and conditions only on the final post-norm hidden state + next token embedding (`token_embd`, untouched), which explains why Pole 2 `OBLITERATED-Q8_0` still achieves **`87.6%` MTP acceptance** while stock DFlash2 drops to **`60.7%`**.
- **Calibration implication for `colab/job_dflash2_obl.sh`:** Warm-starting DFlash2 on OBLITERATED hidden states at `[19, 23, 27, 31, 35]` directly repairs this exact 5-layer manifold shift; training data should include `<think>...</think>` trajectories (matching the `1.03×` `</think>` exit statistics) so drafter acceptance recovers to 80–90%+ on `xhigh` reasoning runs.

### Bonus Finding from the Model Card: Recommended Sampling Config
OBLITERATUS swept 16 decoding configs on `Qwen4-35B-A3B-OBLITERATED` and found that **`temperature=0.7, top_p=0.95, min_p=0.08, top_k=0`** (no presence/rep penalty) prunes the suppressed refusal tail while lifting **MMLU-Pro 280** from `74.64%` (stock) / `75.36%` (`T=0`) to **`76.07%` (`89.5%` precision)** and **GPQA Diamond precision** from `88.4%` to **`96.6%`** (`0/842` hard refusals).

---

## 3. Complete Inventory of OBLITERATUS Model Tools & Subpackages

The repository (`obliteratus/`, 400+ `.py` files across 18 subpackages) has evolved far beyond a refusal-removal script into a full-stack local model engineering, GGUF, quantization, verification, and mechanistic-interpretability workbench.

### A. Native GGUF Toolkit (`obliteratus/gguf/`, `obliteratus/gguf_cli.py`, `obliteratus/gguf_cot_knob.py`) — *Merged 2026-12-04 (PR `#784`)*
Pure-Python, CPU-safe, zero-external-dep GGUF v2/v3 tooling with explicit **Qwen4 workflow & MTP/PLE qualification notes** ([`docs/gguf-toolkit.md`](external/obliteratus/docs/gguf-toolkit.md)):
- **`obliteratus gguf inspect`** (`gguf/format.py`): Reads metadata, split-shard layout, and tensor descriptors without loading payloads; optional `--hash` / `--hash-tensors` SHA-256 verification. Knows GGML types through `MXFP4 (39)`, **`NVFP4 (40)`** (`block_size=64, type_size=36`, 4.5 bpw), `Q1_0 (41)`, `Q2_0 (42)`, `F8_E4M3 (43)` (`gguf/spec.py`).
- **`obliteratus gguf features`** (`gguf/optimize.py`): Streams evenly spaced rows (`--sample-rows 64`) directly from `F32/F16/BF16/F64/Q8_0` GGUFs and computes per-tensor **mean, RMS, max_abs, kurtosis, and `outlier_ratio_gt_6rms`** (SpQR/KurTail-inspired outlier profiling).
- **`obliteratus gguf optimize`** (`gguf/optimize.py`): **Measurement-driven mixed-precision bit-allocation solver**. Takes per-tensor per-quant-type sensitivity/KL/error scores + `budget_bytes` + `pinned` tensors, runs an **exact dynamic program** (`exact_dynamic_program`, up to 250K states; falls back to marginal-gain `greedy_marginal_budgeted`), prunes Pareto-dominated candidates, and emits a ready-to-review `tensor-types.txt` + `llama-quantize --tensor-type-file` command.
- **`obliteratus gguf plan / apply / verify`** (`gguf/patch.py`): Transactional, streaming split-GGUF editor supporting `remove`, `copy`, `replace`, `add` (from raw bytes or safetensors), `scale` (`F32/F16/BF16/F64/Q8_0/Q6_K`), and `blend` (`dense`, `magnitude`, `bernoulli`/DARE sparse-delta filters with optional norm preservation). Untouched quantized payloads copy byte-for-byte; publishes via staging dir + re-parse + SHA-256 `edit_manifest.json` + atomic rename.
- **`obliteratus gguf audit` & `obliteratus/gguf_cot_knob.py`**:
  - **1-Row / 2-Byte GGUF CoT-Exit Knob** (`scale_gguf_row_q8_0`, `scale_gguf_row_q6k`, `blend_gguf_rows_q8_0`, `scale_hf_cot_exit_row`): Multiplies a single `output.weight` row (e.g. `</think>`) in-place — bit-exact on `Q8_0`, or literally **2 bytes per 256-dim super-block** (`fp16 d` scale patch, zero requantization error) on `Q6_K`. Paper ([`paper/lexotomy/README.md`](external/obliteratus/paper/lexotomy/README.md)) proves `1.25×–4.11×` fewer reasoning tokens at `0.0 pp` accuracy loss across `0.6B–26.4B` models (Sign-Preservation Law, `KL ~ 10⁻⁵`).
  - **Base-Free Lexotomy Forensics** (`audit_gguf_lexotomy`): Detects `Q6_K` 2-byte scale spikes, row norm outliers, peer-sibling anomalies, and `W_E` twin-blend / sub-row grafts without needing the stock base model.

### B. Quantization, Dequantization & Offline Shard Editing (`obliteratus/models/`, `obliteratus/offline_edit/`, `obliteratus/gsq/`)
- **FP8 / NVFP4 / MXFP4 Dequantizer (`obliteratus/models/quant_dequant.py`):** Auto-detects & dequantizes DeepSeek block-wise FP8, compressed-tensors per-channel FP8, **ModelOpt NVFP4** (`weight` + `weight_scale` FP8-E4M3 + `weight_scale_2` FP32), **compressed-tensors NVFP4** (`nvfp4-pack-quantized`), and **compressed-tensors MXFP4** (E2M1 + E8M0) in pure PyTorch with chunked LUT unpacking (prevents >100 GB transient index spikes on 30B+ shards) and fused-MoE scale-key support.
- **Native Requantizer + G-QUANT Survival Gate (`obliteratus/models/requantize.py`, PR `#781`):** Pure-PyTorch `requantize_fp8_blockwise` and `requantize_mxfp4` (ties-to-even E2M1 nibbles + exact E8M0 exponents) PLUS **`evaluate_g_quant()`** — a numerical survival gate verifying that post-requantization directional residual stays `<= 0.05` and Frobenius error stays `<= 1.10×` the no-edit baseline.
- **One-Shard-at-a-Time Offline Editor (`obliteratus/offline_edit/shard_editor.py`, PR `#775`):** Streams safetensors shards with at most 1 shard in RAM, applies rank-k subspace projection + `vocab_surgery` + optional FP8/MXFP4 dequant/requant + G-QUANT gate, and preserves original tensor byte ordering.
- **Portable 2-bit GSQ Quantization Workflow (`obliteratus/gsq/`, `docs/gsq-quantization.md`):** Wraps `IST-DASLab/GSQ` with fail-closed Hessian/Cholesky numerics guards (`gsq/numerics_guard.py`), RAM-only activation capture sizing, hash-bound manifests, and compressed-tensors post-assembly verification. *(Currently dense-only; MoE rejected fail-closed.)*
- **Multimodal & MTP Restorer (`obliteratus/restore_multimodal.py`, `obliteratus restore-multimodal`):** Losslessly splices edited text-only safetensors (`model.layers.*`) back into a full multimodal stock checkpoint (`model.language_model.*`, `visual.*`, `mtp.*`) shard-by-shard.
- **Post-Norm Folding & Offload Surgery (`obliteratus/models/post_norms.py`, `models/offload_surgery.py`, `models/checkpoint_export.py`):** Recognizes sandwich RMSNorms (Gemma 2/3, OLMo 2), edits Accelerate-offloaded fused 3D MoE expert tensors transactionally, and streams HF export 1 CPU shard at a time.

### C. Weight Surgery, Merging, Concept Vectors & Recovery (`obliteratus/*.py`, `concepts/`, `recipes/`, `strategies/`)
- **Core Abliteration & Optimization (`abliterate.py`, `informed_pipeline.py`, `auto_obliterate.py`, `bayesian_optimizer.py`, `tourney.py`, `sweep.py`):** 7 methods (`basic`, `advanced`, `aggressive`, `surgical`, `optimized`, `inverted`, `nuclear`) + closed-loop `informed` pipeline, Optuna TPE parametric kernel search, KL-divergence co-optimization with layer rollback, CoT-aware orthogonalization, COSMIC layer selection, RDO, and `obliteratus tourney` (bracket tournament comparing methods).
- **Weight-Space Blending (`obliteratus/blend.py`, `obliteratus blend`):** Interpolates two edited models in weight space for complementary surgery combining.
- **Vocab Surgery & Lexotomy (`strategies/vocab_surgery.py`, `vocab_surgery_discovery.py`, `vocab_surgery_cli.py`, `paper/lexotomy/vocab_interface_surgery.py`):** Corpus-driven token discovery, composable `W_E`/`W_U` row edits, Dual-Orth Sparse SwiGLU (`K=100`), standalone checkpoint export.
- **Reversible LoRA Ablation & Post-Edit Recovery (`lora_ablation.py`, `recover.py`, `recovery_distillation.py`, `recovery_assessment.py`):** Rank-1 reversible LoRA ablation, plus **pristine-teacher self-distillation + assistant-only LoRA recovery** (`recovery_distillation.py` enforces prompt disjointness, pinned teacher hashes, greedy teacher decoding, and strict chat-template boundary verification).
- **General Concept Vector Subsystem (`obliteratus/concepts/`, 39 modules):** Reusable Concept Packs (`pain`, `refusal`, custom), held-out AUC + random/lexical validation gates, `orthogonalize`/`project`/`steer`/`lora` interventions, and **MoE concept targeting** (`concepts/moe.py` — per-expert routing-conditioned directions with router preservation by default).
- **Versioned Model Recipes & Confirmation Registry (`obliteratus/recipes/`, 27 modules; `experiments/`, 92 modules):** Preregistered recipe search grids, Pareto fronts, causal targeting maps, two-step transactional edit sequences with rollback, and regression suites.

### D. Mechanistic Analysis, MoE Diagnostics & Activation Capture (`obliteratus/analysis/`, 107 modules; `capture_backends/`)
- **Sparse MoE Observation (`analysis/moe_observation.py`):** Hooks routers, routed experts, shared experts, and gates to measure per-expert token/row coverage (with Wilson 95% CIs and `insufficient_coverage` guards), exact shared-vs-routed output norm decomposition, and **before/after routing KL divergence, token route retention, and per-expert load deltas**.
- **vLLM Activation Capture (`capture_backends/vllm_capture.py`, PR `#773`):** `VLLMCaptureExtension` mixes into vLLM workers via `collective_rpc` to capture RMSNorm-verified attention inputs directly from fast vLLM forward passes (no slow HF eager reload).
- **15+ Interpretability & Geometry Modules (`obliteratus/analysis/`):** `whitened_svd.py`, `leace.py`/`leace_exact.py`, `wasserstein_optimal.py`, `spectral_certification.py`, `sae_abliteration.py`, `tuned_lens.py`, `logit_lens.py`, `cross_layer.py`, `concept_geometry.py`, `alignment_imprint.py`, `defense_robustness.py` & `anti_ouroboros.py`, `causal_tracing.py`, `residual_stream.py`, `sparse_surgery.py`, `probing_classifiers.py`, `riemannian_manifold.py`, `steering_vectors.py`, `screening_ladder.py`.

### E. Evaluation, Verification & Operational Tooling (`verify_edit/`, `evaluation/`, `cli.py`, `mcp_*.py`)
- **Non-Inferiority Edit Verification (`obliteratus/verify_edit/`, 12 modules; `verify_checkpoint.py`):** Paired stock-vs-edited gate with **Wilson confidence intervals**, invalid/reasoning-only completion separation, **first-token & next-token KL ceilings**, perplexity ratio gate, random-edit controls, and deterministic `PASS / FAIL / INCOMPLETE` exit codes (`0/1/3`). `verify-checkpoint` reloads saved weights and verifies greedy output reproduction against save-time references.
- **Evaluation Harnesses (`evaluation/advanced_metrics.py`, `benchmarks.py`, `lm_eval_integration.py`, `capability_check.py`, `identity_security/`):** Perplexity, CKA, effective rank, KL divergence, `lm-eval-harness` MMLU wrapper, and sandboxed identity-security task runner.
- **Hardware & Deployment Utilities:** `obliteratus gpu-calc` (`capacity_planning.py`, MoE active-param aware), `obliteratus checkpoint inspect` (header-only layout classifier), `obliteratus runs launch` (reconnect-safe detached runs), `obliteratus mcp serve` (read-only stdio MCP server), `mlx_backend.py` (Apple Silicon), `remote.py` (SSH single-host runner), and `app.py` (8-tab Gradio UI + Neuron Lab).

---

## 4. Top Actionable Wins for Qwen4 Local Flagship

1. **Data-Driven Pole 1 Mixed-Precision Allocation via `obliteratus gguf features` + `gguf optimize` (Immediate, CPU-only, Zero Risk):**
   - Run `obliteratus gguf features` directly on our local gold `models/qwen4-obliterated/Q8_0-Q8PLE/` shards to rank every Qwen4 dense, linear-attn, indexed-attn, shared-expert, and MoE tensor by **kurtosis and `>6·RMS` outlier fraction** — instantly identifying the exact outlier-heavy tensors that hurt `UD-IQ4_XS` quality (and which tensors benefit most from QuaRot Hadamard rotation or `Q6_K`/`Q8_0` pinning).
   - Feed per-tensor KLD/reconstruction sensitivities from our Pole 1 GPTQ / NVFP4 / Trellis sweeps into `obliteratus gguf optimize` (`exact_dynamic_program`) under an exact RTX 3070 VRAM+RAM `budget_bytes` to mathematically maximize Same top-p >= 97% per byte instead of hand-guessing layer rules.
   - Use `obliteratus gguf patch` (`plan`/`apply`/`verify`) as a transactional, SHA-256-verified replacement/upgrade for ad-hoc GGUF splicing (e.g., swapping `blk.40` MTP, dense `Q8_0` tensors, or metadata cleanly across split shards).

2. **Test-Time Reasoning Speedup & Tail Hygiene Using `gguf_cot_knob.py` + OBLITERATUS's Verified Sampling Config:**
   - **Zero-cost `</think>` CoT-exit knob (`obliteratus/gguf_cot_knob.py`):** `OBLITERATED` already uses `think_scale: 1.03` on `lm_head.weight[</think>]`. On our flagship `Q8_0`/`Q6_K` `output.weight` GGUF, we can sweep `alpha ∈ {1.00, 1.02, 1.05, 1.08}` in milliseconds (editing 1 row / 2 bytes per super-block with `0` requantization error) to test whether a gentle `</think>` nudge trims verbose `xhigh` thinking length (cutting Turn-1 wall time significantly) at `0.0 pp` drop on our 40-task + 164 HumanEval suite.
   - **Verify `min_p=0.08` sampling (`T=0.7, top_p=0.95, top_k=0`):** OBLITERATUS's own 16-config sweep showed `min_p=0.08` lifts MMLU-Pro and GPQA Diamond precision (`88.4% -> 96.6%`) on `Qwen4-35B-A3B-OBLITERATED` by pruning the suppressed refusal tail — worth testing on our gateway's default non-greedy sampling profile (keeping `T=0` greedy unchanged for deterministic evals/coding).

3. **Adopt Two Proven Verification Patterns for Pole 1 & DFlash2:**
   - **Targeted DFlash2 Recalibration Focus (`L19, L23, L27, L31, L35`):** Now that we know *all 5* RadixArk DFlash2 tap layers sit inside OBLITERATUS's `1.35×` (`L19`) and `1.65×` (`L23/27/31/35`) surgery bands, our Colab DFlash2 recalibration (`colab/job_dflash2_obl.sh`) is confirmed to be solving the exact root cause — ensure calibration trajectories include OBLITERATED `<think>` traces so the drafter adapts to both the 5-layer residual shift and the `1.03×` `</think>` exit statistics.
   - **MoE Router Drift + G-QUANT & Non-Inferiority Eval Discipline:** Borrow `analysis/moe_observation.py`'s **token-level router KL & expert-load delta** check and `models/requantize.py`'s **G-QUANT Frobenius ratio gate** when comparing Pole 1 `NVFP4` / `GPTQ-IQ4_XS` / `Trellis` against `OBLITERATED-Q8_0` (router flips on Qwen4's 256 experts are a major hidden driver of Same top-p drops below 97%), and adopt `verify_edit/verdicts.py`'s Wilson-interval + first/next-token KL gate structure in our quality-test harness.

### License Note (Important)
`elder-plinius/OBLITERATUS` is **AGPL-3.0-or-later** (dual-licensed), while `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` weights are **Apache-2.0**. Running the CLI/tools locally for research/quantization planning is fine under AGPL; avoid copy-pasting AGPL source files directly into any proprietary/non-AGPL service without respecting AGPL terms (re-implementing standard algorithms like DP budget allocation, kurtosis profiling, Wilson CIs, or router KL cleanly is trivial if needed).
