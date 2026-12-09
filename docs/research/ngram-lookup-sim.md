# Context n-gram (prompt-lookup) drafting: replay of real sessions (2026-12-06)

Follow-up to step 1 of `docs/research/osmantic-ods-audit.md`. Verdict: **gate failed, nothing to build.** PolyStrata already has the drafter; making its windows longer buys ~2–3% decode on real agent sessions on the RTX 3070, below run-to-run noise and far under the 15% bar.

## What PolyStrata already does

The audit said PolyStrata has no copy drafter. It does, and it is the ODS design:

- `engine/src/spec/suffix_drafter.cpp`: trigram index over prompt + accepted output, 4 most recent ends per trigram, longest match extended back up to 64 tokens, ties to the newer. On by default (`--lookup 3` = minimum match 3).
- `engine/src/poly/main.cpp` (`kCopyMatch = 8`, `kBlockWindow = 4`): a match of 8+ tokens may fill the whole `--window` (up to `DraftPolicy::kMaxT = 16`); shorter matches and MTP stay at 4.
- `engine/include/strata/spec/draft_policy.hpp`: per round, picks lookup or MTP by expected tokens per measured ms, with acceptance learned per match length.

Latest runs `--window 4`, so lookup drafts are capped at 3. The only open question was whether `--window 8/16` (one flag) or a 32/64 window (raise `kMaxT`) pays on this card.

## Method

`python tools/ngram_lookup_sim.py [--model-filter qwen4|""] [--windows 4,8,16,32,64] [--cost-model experts|linear]`

- Data: every OpenCode session on this PC (`~/.local/share/opencode/opencode.db`), 107 sessions, 9.27M tokens, **3.75M decode tokens** (Opus 5.5, GLM-5.3, DeepSeek v4.1, abliterated-large, 15 Qwen4 sessions). Decode = reasoning, answer text and tool calls rendered the way Qwen4's template writes them (raw parameter values, so `edit` old/new strings copy verbatim from earlier `read` output). Context = user/system text and tool results. Tokens from the Qwen4 BPE (gateway `vocab.json`/`merges.txt`).
- The drafter and window rule are mirrored line for line; the policy picks lookup only when its expected tokens/ms beat MTP's.
- MTP rounds: 4-token window, per-draft accept 0.72 (= the measured 2.73 tokens/round of `fx-iq4` decode probe).
- 3070 round cost: c(1) = 22 ms (measured 20–27), c(4) = 35.5 ms (`fx-iq4`: 2,094 ms / 59 rounds). Between and beyond, cost grows with the distinct experts the window touches (8 of 256 per layer per token; each miss costs CPU/PCIe): c(8) 51.8, c(16) 79.5, c(32) 120, c(64) 168 ms. `--cost-model linear` is the pessimistic bound.

## Results (all 107 sessions, 3.75M decode tokens)

- 39.0% of decode tokens follow a context match of 3+ tokens; **14.2%** sit inside exact copies the drafter finds with a match of 8+.
- Decode tokens committed as accepted lookup drafts: window 4 (latest) **16.4%**, 8 → 20.2%, 16 → 21.6%, 64 → 22.1%. Long windows add ~5.7 points, mostly tokens MTP would have taken anyway.
- Tokens per verify round 2.76 → 3.11 (w16) → 3.14 (w64); wasted draft tokens 150K → 638K → 808K.
- **Decode tok/s (expert cost model): 77.7 → 79.6 (w8, +2.5%) → 80.0 (w16, +3.0%) → 80.3 (w64, +3.4%).** Linear cost: +2.0 / +2.3 / +2.3%.
- Per session, median gain +1.7%; per turn (3,650 turns of 200+ tokens): median 0%, top 10% +14%, top 1% +42% (w16). Only 1.1% of decode tokens are in turns that would speed up 1.5x or more; the best turns (short rewrites of a block just read) reach 1.7–2.7x.
- With the policy forced to trust long matches (q = 0.97), w64 loses 4% pooled: rejected tails of long windows cost more than the copies save.
- Qwen4's own sessions: +0.2% pooled excluding one session where the model looped on the same sentence in its reasoning (that session alone showed +20% and made the first Qwen4-only run look like +11–19%).

## Why ODS saw 3–7x and we don't

ODS measured single requests that rewrite a 6K-token file on a 24–32 GB card, where a 64-token verify is nearly free. Real agent turns here are mostly reasoning, and OpenCode's `edit` tool sends only small old/new snippets, so whole-file copies are rare. On an 8 GB 3070 a 16-token window costs ~2.2x a 4-token MTP round, because ~40% of the experts a window touches miss VRAM (decode probes: 57–63% VRAM hits) and each extra token adds ~7 new experts per layer.

## Decision

Keep `--window 4 --lookup 3`. Not building longer lookup windows, a larger `kMaxT`, or per-sequence batch draft lengths. A ~3% estimate is inside `follow_ab` run-to-run spread (e.g. 71 vs 77 tok/s on identical tokens), and wider window graphs also take VRAM from the expert cache. Reopen only if agents start emitting whole-file rewrites (e.g. a `write` tool that echoes a file just read) as a large share of decode: then rerun this simulator on those sessions.
