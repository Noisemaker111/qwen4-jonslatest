# Qwen4 Jon's Latest

One model, `Qwen4-35B-A3B-OBLITERATED`, running on Jon's PC (RTX 3070 8 GB, Ryzen 9 3900X, 64 GB RAM), as close to full quality and as fast as this hardware allows, on every number at once: quality, cold load, reading a long prompt, first tool call, reply speed for one chat, and total speed across many chats. The full goal is in [AGENTS.md](AGENTS.md).

There is one name for what you run: **latest**, served as `qwen4-jonslatest`. Every build we try gets a numbered checkpoint id (`qwen4-NN-what-it-tried`), and latest points at one of them.

## Use it

- In OpenCode or T3, pick `ollama/jonmodel-fast` (alias of `ollama/qwen4-jonslatest`, 4-bit `UD-IQ4_XS` + `Q8_0` PLE, ~66-70 tok/s solo, 4 chats served at once) or `ollama/jonmodel-smart` (6-bit `DP-Q6Q8-29G` + `Q8_0` PLE, KLD 0.0230 Q8-grade quality, ~37–45 tok/s). Both support two variants only: `xhigh` (thinks) and `none` (no thinking, Qwen4's official non-thinking sampling: temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5). Older checkpoints stay in `checkpoints.json` for rollback.
- The local server is the gateway at `http://127.0.0.1:11435` (scheduled task `\Qwen4 local gateway` with auto-restart + 5-minute keepalive, or `python tools/qwen4-gateway/gateway.py`; `python tools/qwen4-gateway/cli.py status` shows what is loaded). It loads latest on startup, pre-warms it, and keeps it loaded in VRAM until an explicit unload (`POST /admin/unload`, freeing 100% VRAM without stopping the gateway); when another program uses the RTX 3070 (a game, an ARK test, a GPU job; measured by what it does on the card, not by its name) it gives the card back, answers chats at once with who has the card and since when (also in `/admin/status` under `card`), and loads again by itself when that program leaves; a heat or RAM stop comes back the same way once it clears.
- Live numbers and history: https://<your-dashboard>.workers.dev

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

## How latest changes

1. A new build gets the next checkpoint id in `tools/qwen4-gateway/checkpoints.json`.
2. It has to pass the proof gate: `python tools/qwen4-gateway/cli.py quality-test <id>` (plus the full test and the `Q8_0` comparison when the model file changes), the same tokens as before for engine changes (`bench/follow_ab.py`), and a cold `xhigh` chat in T3 that reports every number above. Losing on any number blocks it.
3. To promote it, move `"latest": true` to its entry, set `engine_commit`, update the section above and `STATE.md`, and log the run in `docs/LOG.md`. Engine changes land by moving branch `jonslatest` forward and rebuilding with `python tools/build_poly.py`.
4. To roll back, move `"latest": true` back to the previous checkpoint (it never gets deleted), and for the engine move `jonslatest` back to the last good commit and rebuild.

`python tools/test_tooling.py` fails if the section above stops matching `checkpoints.json` or the engine branch.

## Where things live

- `STATE.md`: who is working on what right now, and the ordered to-do list.
- `docs/LOG.md`: every measured run, oldest first.
- `docs/POLYSTRATA_MAP.md`: building, testing and profiling the engine.
- `AGENTS.md`: the goal and the rules agents follow.
- Off-PC copy of both live builds: private Hugging Face repo `Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF` (folders `UD-IQ4_XS-Q8PLE/` and `DP-Q6Q8-29G/`; its README is `docs/HF_MODEL_CARD.md`). After any upload, `bun tools/hf_verify.ts <repo> models/qwen4-obliterated --hash` proves the Hub holds the same bytes. Making it public is Jon's call.
