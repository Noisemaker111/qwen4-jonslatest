# Many-chat throughput: physics and where the engine loses

*Many-chat total tok/s is one tracked metric beside quality (KLD vs BF16 no worse than Q8_0 + real evals), cold load, 15K prefill and solo decode; nothing here may make those worse. Numbers regenerate with `python tools/multichat_model.py [--locality shared] [--spec mtp]` (reads the GGUF and the real expert-use profile).*

## The hardware and the model, per decode step
- RTX 3070: 448 GB/s GDDR6 (~394 usable), ~6.8 GiB usable VRAM under WDDM, PCIe 4.0 x16 (~25 GB/s). Ryzen 9 3900X: 12 cores; 2 x DDR4-3200 = 51.2 GB/s (~45 usable). All RAM-side expert bytes, whether the CPU multiplies them or PCIe copies them to the card, come out of that one DDR4 bus.
- Read once per step whatever the chat count: 1.97 GiB of dense weights (attention, GDN, shared experts, router, output head).
- Read once per step per distinct expert picked: 1.625 MiB per routed expert (IQ4_XS gate/up + Q4_K down); 256 experts a layer, 8 picked per token, 40 layers.
- Per chat per step: 62.8 MiB fp32 GDN state read and written, plus attention rows (~50 MB at 16K context, estimate). Per slot in VRAM: 113 MiB (state + BasinKV slab), allocated at load for every `--batch` slot.
- Expert cache: ~1,100 experts fit at `--batch 3` (engine log). Expected distinct experts for N chats come from the profile's popularity (`tools/qwen4-gateway/obl-iq4.eprof`, 1.5M tokens), rows independent.

## Theoretical best total tok/s (one token a chat a step, CPU and GPU fully overlapped)
"Unrelated" = chats on different work, so the cache's locality is shared out (likely for subagents on different tasks); "same work" = chats keep the solo hit rate. Real use sits between.

| Chats | Unrelated: total / per chat | Same work: total / per chat | Bound |
|---|---|---|---|
| 1 | 145 / 145 | 145 / 145 | GPU memory (dense 1.97 GiB + cached experts) |
| 2 | 212 / 106 | 242 / 121 | DDR4 (unrelated) / GPU memory (same work) |
| 4 | 164 / 41 | 291 / 73 | DDR4 |
| 8 | 142 / 18 | 226 / 28 | DDR4 |
| 16 | 132 / 8 | 149 / 9 | DDR4 (16 slots also take 1.4 GiB of expert cache) |

- Past 2 chats the wall is DDR4: each extra chat adds experts that live only in RAM, and the 3070's cache shrinks by 113 MiB per slot. On this PC the total peaks at 2-4 chats (~210-290 tok/s) and more chats only split it thinner.
- Speculation under batch (each chat checks guesses) adds rows, so more distinct RAM experts: MTP (1 guess a chat) wins at 1-2 chats and is neutral at 4+; DFlash2 windows of 8 lose at 2+ chats (102 vs 212 tok/s at 2 unrelated chats). DFlash2 stays a solo tool.

## Measured on the 3070 (2026-12-09, latest `34a6698` code path, `bench/multichat_ab.ts`)
Total tok/s while every chat writes (`poly_bench --chats`, 2,048-token chats, 128 tokens each, temperature 0), medians of 5 alternating reps (mc3) unless marked; the PC was shared with other threads (RAM read 29-39 GB/s between runs, solo decode of one arm 22-60 tok/s), so read differences under ~10% as noise. `--batch N` = N slots; past N the gateway queues a chat, so live today serves 4 and 8 chats at the 3-slot rate.

| Chats | Live today (`--batch 3`) | `--batch 3 --batch-mtp` | `--batch 4` | `--batch 4 --batch-mtp` | `--batch 8` (mc2, 3 reps) |
|---|---|---|---|---|---|
| 1 in a slot (a lone chat itself writes alone with MTP drafts, ~50-60) | 41 | 47 | 43 | 42 | 37 |
| 2 | 68 | 69 | 67 | 69 | 56 |
| 3 | 79 | **87** | 83 | 82 | - |
| 4 | ~79 (3 at a time, not run) | ~87 (3 at a time, not run) | **93** | **95** | 59 (best rep 76) |
| 8 | ~79 (3 at a time, not run) | ~87 (not run) | ~93 (4 at a time, not run) | ~95 (not run) | 58 (best rep 92) |
| Solo decode / 15K read / solo after the chats | 49 / 2,164 / 60 | 52 / 2,222 / 61 | 48 / 2,231 / 58 | 49 / 2,237 / 56 | 54 / 2,186 / 43 |
| VRAM experts at load | 1,988 | 1,993 | 1,905 | 1,913 | 1,599 |

Where a step's time goes (`STRATA_STEP_STATS=1`, live placement with swaps; medians: VRAM share of picks / CPU-expert ms / step ms):

| Rows a step | `--batch 3` | `--batch 4` | `--batch 8` |
|---|---|---|---|
| 1 | 51% / 10.9 / 23.8 | 50% / 11.0 / 22.4 | 43% / 14.2 / 26.2 |
| 2 | 69% / 11.8 / 28.5 | 68% / 13.5 / 29.0 | 60% / 20.5 / 34.4 |
| 3 | 68% / 17.9 / 36.2 | 67% / 17.6 / 35.2 | - |
| 4 | - | 64% / 31.2 / 41.6 | 56% / 50.8 / 64.0 |
| 8 | - | - | 45% / 112.4 / 132.2 |

## Where the engine loses, measured (replaces the 2026-12-06 engine-shape model's "today" column)
1. **Slots, not the step, cap 4 and 8 chats today.** Live `--batch 3` runs 3 chats and queues the rest, so 4 and 8 chats get ~79. `--batch 4` measured 93 at 4 chats (5 reps 89-103) for 83 fewer VRAM experts at load (1,988 -> 1,905); solo decode and the 15K read showed no difference beyond noise. More slots lose: `--batch 8` loads 1,599 experts (every slot's recurrent state, 62.8 MiB, and caches are allocated at load), the VRAM pressure guard cuts the cache 45 times a run as the slots' attention caches grow, the VRAM share falls to 45% at 8 rows and 8 chats total 58 (best quiet rep 92). On this card the total peaks at 3-4 chats at once.
2. **`--batch-mtp` does not pay and breaks long reads.** mc3 (loaded PC) showed 79 -> 87 at 3 chats; the quiet promotion session (LOG 2026-12-09 03:42) showed 98 -> 97 at 3 chats and 80 -> 76 at 2, and 15K-token chats with `--batch-mtp` fail the second chat's multi-pack read (`ERR read: invalid argument`, conversation lost) at `--batch 3` and `--batch 4` alike; without it, `--batch 3` (staggered and together) and `--batch 4` pass 3 turns of 15K chats (LOG 2026-12-09 03:56, what is known about the bug). Quiet-PC numbers (promo, 4 reps): live 1/2/3 chats 47/80/98; `--batch 4` 4 chats 110 [106-114]; a lone chat's decode 66.8 -> 64.8 with 4 slots. Earlier mc3 detail: Its guesses add rows whose experts are mostly RAM reads (2 chats with guesses ran 3-4 row steps at ~48% VRAM share). At `--batch 8` it lost at every count, and after 8 chats it refused the next prompt (`ERR no VRAM for a prompt's buffers`: the guard had cut the expert cache to 0 MiB while 9 rollback states and 18-row step buffers held the VRAM). Keep it to 4 slots or fewer. Pricing guesses by the step's measured ms at the exact row count (in place of the line's slope) kept fewer guesses and was no faster (mc2); dropped.
2b. **Lazy slots take the 4th slot's cost off a lone chat** (`STRATA_LAZY_SLOTS=1`, `opt/multichat-step` `63aea7c`; LOG 2026-12-09 04:21). Slot 1 is made at load; slots 2 on are made when a chat first binds them (11.5-14.7 ms each, ~143 MiB from the expert cache, plus BasinKV's own 271 MiB slot in ~10 ms), so a lone chat keeps that VRAM for experts: `--batch 4` lazy loads 2,206 experts vs live `--batch 3`'s 2,050. Paired proof vs live: forced-token decode 65.4 -> 70.5 tok/s, same text; first reasoning, first tool, 15K read, turn 2 and 3 chats' finish (13.2 -> 13.0 s) equal; 4 chats 118 tok/s. The 3-chat finish 13.0 -> 5.4 s of the 03:42 session came from `--batch-mtp`, not the 4th slot.
3. **CPU experts are the step**: a row's RAM experts cost ~5-11 ms at 2-4 rows (CPU ms ~11 -> 31 from 1 to 4 rows), the rest of the step (card, launches, router waits, swaps) is ~10-13 ms and grows ~5 ms a row past 2. The "host cost 6.9 -> 1 ms" lever is at most that 10-13 ms, already partly shared by the rows: modeled +14% at 4 chats, not built here.
4. **`--check-batch`'s 20% VRAM share was its frozen cache** (`STRATA_FREEZE_EXPERTS`): live swaps hold 50-69%. Earlier batch speed A/Bs from `--check-batch` priced a cache the gateway never has; its token parity still holds.
5. CPU experts at DDR4 speed: Track F (LOG 2026-12-07 21:30) found no bit-exact change past noise; not redone.

## Branch, proof, sweep
- Branch `opt/multichat-step` in `research/external/PolyStrata/.worktrees/multichat-step` (on `jonslatest` `34a6698`): `STRATA_STEP_STATS=1` prints one `strata-poly: step stats:` line at each slot's end (decode steps' VRAM share, CPU-expert ms, steps and ms by rows); default path unchanged. `opt/multichat-throughput` (`3f1471e`) and `feat/qwen4-batch-mtp` (`daf823a`) are both inside `jonslatest` already (`--batch-mtp` flag off).
- 3070 A/B of arms, alternated rep by rep: `compute run --need rtx3070 -- bun bench/multichat_ab.ts --tag <t> --reps 5 --arm a=<exe> --arm b=<exe> [--arm-extra "b=--batch-mtp"] [--arm-chats a=1,2,3]` (each run `poly_bench --chats ... --solo-after --keep-log`, step stats on; summary `bench/logs/multichat_ab/<t>.json`). The 3070 takes final proofs only: iterate on a cloud card first. `bun bench/wait_card.ts` blocks until the pool's 3070 holder exits.
- `poly_bench --chats --parity` under live placement is not a parity check (latest's own chats differ from their solo answers when experts are placed by timing); token parity is `--check-batch` pinned: `colab/job_poly_branch_check.sh PHASE=kernel` (tree `k`, `CB_KS=2,3,4`) on a 3070-sized pool, or `bench/check_batch_local.py`.

## Open ends (2026-12-09 09:05, project paused; each is a stranger's starting point)
1. **4 chats: 118 tok/s on the engine bench, ~80 through the gateway, modeled 212-290.** Engine side: at 4 rows a step takes ~37.6 ms (`STRATA_STEP_STATS=1`: CPU experts ~31 ms of it, VRAM share 50-69%), i.e. the CPU experts and the card run mostly one after the other, where the model assumes them fully overlapped and DDR4-bound. Look first at overlapping the RAM experts' CPU work with the card's (`STRATA_POLY_STEP_HALVES`, the step's two halves, is the existing seam), then at the RAM experts' ms a row (5-11 ms at 2-4 rows against the DDR4 floor, `bench/mem_read_bw.py`), then at the VRAM share across unrelated chats. Gateway side (unmeasured guess): with 300-token answers its end-to-end number carries each chat's read, first token and the sampling path, which poly_bench's decode-only total leaves out; split `bun bench/gateway_chats.ts` by phase before changing anything.
2. **`--batch-mtp` loses a conversation on a multi-pack read** (`ERR read: invalid argument` while a 15K prompt is read in 8 packs and another slot writes; 2K one-call prompts and `--check-batch` pass). Repro: `compute run --need rtx3070 -- bun bench/long_chats_check.ts --exe <exe> --tag x --arms mtp-stagger`. Likely place: `draft_many()` (`end_read()`, `ensure_step_snaps()`) run by a step taken between packs (`ReadAside`), surfaced by the sync in `Engine::read()`. First tests: `STRATA_STEPS_IN_READ=0`, then `CUDA_LAUNCH_BLOCKING=1`. Off in latest; its 3-chat finish 13.0 -> 5.4 s is the prize.
3. **Four chats past 131K tokens at once has never run.** Each slot's BasinKV index doubles (~95 MB) by `cudaMalloc` out of the 640 MiB reserve alone, inside `engine.step()`, where a throw ends the engine and every chat in flight. The 3070 soak (LOG 05:19) got one chat to 114K with the VRAM pool's slack falling 610 -> 284 MiB in 45 min. PolyStrata `fix/card-room` `2c4a63c` (on `63aea7c`; rebase on `jonslatest` first) makes room before every BasinKV and slot `cudaMalloc` (`Engine::make_card_room`, `BasinKvPool::grow_gpu_bytes`) and prints a Linux crash backtrace; it builds and has never run on a GPU. Its cloud soak: `bun colab/frontier_eval_run.ts fast --run soak-b4-room --commit <sha> --candidate --env BENCHES=aime26 --env LIMIT=8 --env PARALLEL=4 --env BATCH=4 --env RESERVE=640 --env CARD_FREE_MIB=7087 --env STRATA_VRAM_TRACE=1 --env STRATA_LAZY_SLOTS=1`; then one 3070 lease of `bun bench/long_think_soak.ts --tag <t> --exe <fix exe>` with a longer `--minutes`. The 8-slot Q8_0 SIGSEGV on an L4 (`bench/logs/frontier_eval/exit_8slot_q8.md`) is unexplained; that backtrace is how to find it.
