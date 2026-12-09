# Qwen4 Jon's Latest

One model, `Qwen4-35B-A3B-OBLITERATED` (an abliterated `Qwen4-35B-A3B`, 35B total / 3B active MoE), made to run on one ordinary gaming PC as close to full quality and as fast as that hardware allows: quality, cold load, reading a long prompt, first tool call, reply speed for one chat and total speed across many chats, all at once. This repo holds the tools, benchmarks, cloud job scripts, measurement logs and notes from that work. The project is finished as of 2026-12-09; it is published as it stood, including what did not work.

**The machine ("Jon's PC")**: RTX 3070 8 GB, Ryzen 9 3900X (12 cores), 64 GB DDR4, Windows 11, one NVMe drive. The model is ~21-31 GB; it does not fit on the card, so the engine keeps the hot experts in VRAM and streams the rest from RAM.

## The numbers (measured on that PC, cold, thinking mode `xhigh`)

Two builds are served under one name, `qwen4-jonslatest`:

| Build | Weights | Quality: KLD vs `Q8_0` (bar `<= 0.025`) | One chat | Notes |
|---|---|---|---|---|
| fast (default) | 4-bit `UD-IQ4_XS` experts + `Q8_0` per-layer embeddings | 0.057 (misses the bar) | ~66-70 tok/s | 4 chats at once 118 tok/s total |
| smart | 6-bit `DP-Q6Q8-29G` + `Q8_0` per-layer embeddings | 0.0230, 95.92% same top-p (meets it) | ~37-45 tok/s | 42-71 s to swap in |

Fast build, 2026-12-09, paired against the previous engine (3 runs each, medians, `docs/LOG.md` 04:21): first reasoning token **6.49 s** after a cold 15K-token prompt, first tool call 8.13 s, prompt read 2,337 tok/s, second turn 0.88 s, decode **70.5 tok/s** on identical forced text, 4 chats at once 118 tok/s total, 266,240-token context.

A real cold OpenCode first chat (19.6K-token prompt) reached first reasoning in 14.2 s on 2026-12-09 06:52 (12.6 s when the saved prompt start is reused).

Exams (fast build, earlier engine commits, 2026-12-06, temperature 0.6, 32K reasoning cap): GPQA Diamond **87.4%** (173/198; Qwen's official figure is 86.9%), AIME 2025 28/30, AIME 2026 29/30, LiveCodeBench v6 30 of the first 36 problems. Quick gate: 38-40 of 40 HumanEval + GSM8K tasks.

The quality bar: KLD vs unquantized weights no worse than `Q8_0` (calibrated 2026-12-06: BF16 vs `Q8_0` is KLD 0.0249, 95.21% same top-p), plus real exams. Every number and how it was measured is in [`docs/LOG.md`](docs/LOG.md), oldest first.

## What latest is right now

- Checkpoint: `qwen4-09-obl-iq4-poly-q8ple`
- Model file: `models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf` (4-bit `UD-IQ4_XS` weights, with the per-layer embeddings kept at 8-bit `Q8_0` in RAM)
- Engine: `research/external/PolyStrata/engine/build/strata-poly.exe`, built from branch `jonslatest` at commit `554d31b` (2026-12-09 06:55: `11b3f23` plus the engine putting itself back to Normal disk priority at start, so a Low-priority launcher such as a scheduled task can no longer make a cold PLE table read take 20-34 s (cold-table first chat started at Low: 40.4 -> 10.3 s), and the table-row wait as its own number in `read's wall`. `11b3f23` (05:50) was `63aea7c` plus the first-chat fix in `terminal/serve/server.py`: a chat that arrives while the warm-up read is running and starts with the same text now waits for it instead of throwing it away, 10.5 -> 8.1 s to first reasoning on a 19K OpenCode first chat sent at load; plus a `read's wall` timing line per prompt read and `STRATA_READ_TAIL_CALLS`, off. `63aea7c` (04:25) was `34a6698` plus lazy chat slots, `STRATA_LAZY_SLOTS=1`: slots 2-4 are made when a chat first uses them, in 11-15 ms each, so a 4th chat at once is served instead of queued and a lone chat keeps that VRAM for experts. `34a6698` was `8b0ed98` plus the server fix that stops a raw `<tool_call>` reply reaching the chat (daily task 23) and Native QSA past VRAM (`--kv q8_0 --kv-vram-rows N`, `STRATA_QSA_TC=1`), which stays off: as latest's default it read a 15K prompt 13% slower and 4 chats at once 38% slower than BasinKV 4K. `8b0ed98` was wave4's four speed branches, next-layer uploads kept on for a lone chat under `--batch 3` (`STRATA_POLY_AHEAD_BATCH=1`), halves beside them, unbatched CPU experts (`STRATA_CPU_NO_X4=1`), flash attention on BasinKV prompt pieces (`STRATA_FATTN_PIECES=1`, quality-gated), SuffixDrafter v5, `--window 3`)
- Settings: `tools/qwen4-gateway/polystrata-obliterated-iq4.json` (266,240-token context, 4 chats served at once, 8 saved conversations in RAM, the model's own next-token drafter)

`63aea7c` with 4 lazy slots vs `34a6698` with 3 slots, paired cold `xhigh` on this PC (3 runs each, medians, 2026-12-09; `docs/LOG.md` 2026-12-09 04:21): first reasoning **6.49 s** (was 6.57), first tool 8.13 s (was 8.20), 15K read 2,337 tok/s (was 2,308), second turn 0.88 s (same), 3 chats at once all done 12.98 s (was 13.23), decode on identical forced text **70.5 tok/s** (was 65.4, same text every run; a lone chat now keeps 2,206 experts on the card, was 2,050), 4 chats at once **118 tok/s** total on a busy PC (the 4th used to wait in line). All 10 many-chat answers at 1-4 chats are token-identical to before.

`34a6698` vs `8b0ed98`, paired cold `xhigh` on this PC (3 runs each, 2026-12-07; `docs/LOG.md` 2026-12-07 19:05): first reasoning **6.59–6.78 s** (was 6.67–6.76 warm), first tool 8.32–8.40 s (was 8.19–9.65), 15K read 2,236–2,304 tok/s (was 2,274), decode on identical forced text **65.9 tok/s** (was 63.8, same text every run).

Measured on this PC, cold, `xhigh`, paired against the previous latest `08db049` (3 runs each, 2026-12-07; `docs/LOG.md` 2026-12-07 07:45): first reasoning **6.86 s** (was 8.06), first tool **8.60 s** (was 10.07), 15K read **2,214 tok/s** (was 1,879), 3 chats at once all done **14.5 s** (was 15.8); decode on identical forced text **65.1 tok/s** (was 61.1).

Measured on this PC, cold, `xhigh` (engine `e7e4532`, 2026-12-06):

- Quality: **87.4%** (173/198) on GPQA Diamond (`xhigh`, vs Qwen's official 86.9%), 38–40 of 40 on the quick coding + math test, and KLD 0.0563 vs `Q8_0` (93.81% Same top-p), which misses the bar below. Quality bar (calibrated 2026-12-06): KLD vs BF16 no worse than `Q8_0` (`<= 0.025` on the same backend; unquantized BF16 vs Q8_0 is 95.21% / KLD 0.0249) plus real frontier evals. The best 6-bit candidate (`DP-Q6Q8-29G`) already hits KLD 0.0236 (95.47%) and is not latest yet.
- Load: 2.06–3.24 s from a cold chat (the engine alone is ready in 1.6 s).
- From a cold disk (both model files out of Windows' file cache, as after a reboot or a game; `51d910f`, 2026-12-06): engine ready 3.6 s (was 3.9), 15K prompt's first tool call 9.0 s (was 13.9), reply 71 tokens/s (was 58), 19.7 GB read from disk (was 30.5). The engine's memory footprint is 18 GB (was 38).
- Reading a 15K-token prompt: 7.07 s (2,131 tokens/s); first reasoning 7.10 s, first tool call 7.84 s.
- A real OpenCode chat (17.1K-token first prompt): read in 9.15 s, first reasoning 11.33 s, first tool call 12.38 s.
- Reply speed, one chat: 73.5 tokens/s on a real second turn (90 on the engine's own bench).
- Many chats at once, all writing: 2 = 89, 3 = 102, 4 = 124 tokens/s total. Three chats arriving together all answered in 13.9 s (23.3 tokens/s end to end).
- A reply that is streaming keeps streaming while another chat's 16K prompt is read: its longest pause 0.27 s (was 1.66 s), the new chat's first token 11.3 s after it was sent (was 20.0 s), both answers done in 31.7 s (was 39.4 s). Measured 2026-12-06 through the gateway, `e7e4532`.

## Where the pieces live

- **Model files**: Hugging Face `Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF` (folders `UD-IQ4_XS-Q8PLE/` and `DP-Q6Q8-29G/`; its card is [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md)). Apache-2.0, like the weights they come from.
- **Engine**: a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (itself built on [Strata](https://github.com/Niko1221/Strata)), branch `jonslatest`, at `https://github.com/Noisemaker111/PolyStrata`. The fork carries each branch as one commit on top of upstream's `df2c3ff` (`jonslatest` = what is served; the others are unpromoted experiments named in `docs/LOG.md`). The short engine commit ids in this repo's log and README (`34a6698`, `63aea7c`, `554d31b`, ...) are from the private working history and do not exist in the public fork; public `jonslatest` has the tree of `554d31b`. It keeps upstream's MIT license. The code here expects it checked out at `research/external/PolyStrata`.
- **This repo**: `tools/` (gateway, build, quant and KLD tools, the test suite), `bench/` (benchmarks and proofs), `colab/` and `vps/` (cloud job scripts), `dashboard/` (a Cloudflare Workers telemetry dashboard), `docs/` (the log, the engine map, research notes), `STATE.md` (the project's last live state and open list), `AGENTS.md` (the goal and the rules the AI agents that did most of this work followed).

## Run it

Windows with an NVIDIA card (built and tested on `sm_86`), Python 3.12, Bun, CUDA 12.x, and ~32 GB free RAM.

1. Clone the engine fork into `research/external/PolyStrata` and check out `jonslatest`; build it with `python tools/build_poly.py` (gives `engine/build/strata-poly.exe`).
2. Download the build you want from the Hugging Face repo into `models/qwen4-obliterated/` (same folder names as on the Hub). `bun tools/hf_verify.ts <repo> models/qwen4-obliterated --hash` checks the bytes.
3. Start the local server: `python tools/qwen4-gateway/gateway.py`. It serves an OpenAI-compatible API on `http://127.0.0.1:11435` with model `qwen4-jonslatest` (two modes: `xhigh` thinks, `none` uses Qwen4's non-thinking sampling). `python tools/qwen4-gateway/cli.py status` shows what is loaded; settings are in `tools/qwen4-gateway/polystrata-obliterated-iq4.json`.
4. Quality check: `python tools/qwen4-gateway/cli.py quality-test <checkpoint-id>`; tooling tests: `python tools/test_tooling.py`.

Paths, hosts and job runners in the scripts are the ones this project used: cloud jobs went through Google Colab, a CPU VPS and the author's own job pool (`compute`, `watch-run`), which are not part of this repo. Telemetry went to a private dashboard; its URL is replaced by `https://<your-dashboard>.workers.dev` (deploy your own from `dashboard/`).

## Unfinished, honestly

- The fast default misses the quality bar (KLD 0.057 vs 0.025). The build that meets it (smart) runs at ~0.6x the speed. Healing the 4-bit experts with a KL objective got 0.0573 -> 0.0538 and flattened; more bits (GPTQ at 20 and 24 GiB) had no verdict when the project closed.
- No frontier exam on the smart build or on a `Q8_0` yardstick run yet; the exam scores above are the 4-bit build on older engines, at temperature 0.6 instead of the model card's 1.0.
- 256K / 512K context: the engine fits it, but the RTX 3070 hit the 80 C guard at ~113K tokens of a 256K recall test.
- First reasoning under 1 s was a goal, not reached (6.5 s on a 15K prompt; see `docs/PERF_FIRST_REASONING.md`).
- Many chats at once: 118 tok/s on the engine (~80 through the gateway) against a modeled 212-290.
- A conversation restored from a saved prompt start (`--pin-dir`) can diverge from a fresh read at the first token; not promoted.
- The full open list as it stood is in [`STATE.md`](STATE.md) under "Open, in order".

## Credits and license

[`CREDITS.md`](CREDITS.md) names every engine, model, paper and recipe this builds on. This repo's own code and docs are MIT ([`LICENSE`](LICENSE)); third-party data and code inside it keep their own licenses, listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). The model weights are Apache-2.0 (Qwen, OBLITERATUS); the engine fork is MIT (PolyStrata/Strata).

The owner's working README, written for the live setup, is kept as [`docs/OWNER_README.md`](docs/OWNER_README.md). This export was generated from commit `45ed9a1` of the private working repo.
