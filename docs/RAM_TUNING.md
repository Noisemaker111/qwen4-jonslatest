# Host RAM: what faster memory buys, and the BIOS settings

*The DDR4 bus is the wall for 6-bit decode and for many chats (docs/MULTICHAT_THROUGHPUT.md, LOG 2026-12-07 Track F).
This page says what this PC's RAM is, what it can run at, what each setting is measured to buy on this engine, and the
exact BIOS steps. BIOS changes are Jon's hands only; no agent changes clocks, voltages or BIOS.*

## What is in the PC (2026-12-09, `Win32_PhysicalMemory`, crucial.com, ASUS manual)

| Part | Value |
|---|---|
| DIMMs | 2 x Crucial Pro **CP32G4DFRA32A.C16FF**, 32 GB each, slots DIMM_A2 + DIMM_B2 (right for 2 sticks) |
| Rated / XMP | DDR4-3200 **CL22**-22-22 at 1.20 V (crucial.com: "CAS Latency 22", "Supports Intel XMP 2.0" = the rated 3200 CL22, so D.O.C.P. buys nothing). STATE's "CL16" was wrong. |
| Chips | dual-rank x8, Micron 16 Gb rev. F (D8CJV, MT40A2G8SA-062E:F, as reported for this `C16FF` kit; SPD itself needs admin to read) |
| Running now | 3200 MT/s, 1.20 V, JEDEC timings |
| Board / BIOS | ASUS TUF GAMING X570-PLUS (WI-FI), BIOS 5021 (2024-09-28) |
| CPU | Ryzen 9 3900X (Zen 2): memory runs 1:1 with the Infinity Fabric (FCLK) up to FCLK 1800 MHz on most 3900X samples (DDR4-3600); past that it is chip luck |
| Read bandwidth now | 41.5-42.3 GB/s of 51.2 nominal (`bench/mem_read_bw.py`, 12 threads), 82% |

Reported for the same rev. F chips (owners' tuning threads, r/overclocking): 2 x 32 GB `C16FF` kit to 3770 CL18 on a
5800X3D; 16 GB rev. F sticks at 3600 17-19-19-40 / 1.30 V and 3600 18-21-21-43 under 1.40 V; four 32 GB sticks at
3200 16-20-20-42 / 1.35 V (four sticks failed 3600). Two sticks on a 3900X at 3600 is the usual, not certain, result.

## Settings -> bandwidth -> tok/s

Measured slope (`compute run --need rtx3070 -- bun bench/ram_slope.ts --models fast`, 2026-12-09 1:52 AM,
`bench/logs/ram_slope/20261209T065252.json`): 512 identical forced tokens (follow_ab, every run the same text), 3 reps each.

| Beside the engine | fast decode tok/s (each) | ms a token | CPU experts ms / MB / GB/s |
|---|---|---|---|
| nothing | **62.5** (58.4 / 62.5 / 63.0) | 16.0 | 9.4 / 213 / 23.1 |
| 6 threads reading L2 only (no DRAM: the cores-busy control) | 62.5 (59.1 / 62.5 / 65.0) | 16.0 | 8.8 / 212 / 23.7 |
| 6 threads reading DRAM (took 24-29 GB/s) | 33.3 (39.4 / 20.1 / 33.3) | 30.0 | 18.3 / 209 / 11.6 |

Smart (`DP-Q6Q8-29G`, `--ram-experts-mib 30720`), the same way, 2 reps (`bun bench/host_mem_proof.ts` step `slope`,
2026-12-09 3:05 AM, `bench/logs/ram_slope/20261209T080102.json`):

| Beside the engine | smart decode tok/s (each) | ms a token | CPU experts ms / MB / GB/s |
|---|---|---|---|
| nothing | **43.5** (42.5 / 44.5) | 23.0 | 17.3 / 495 / 28.7 |
| 6 threads reading L2 only | 45.8 (44.5 / 47.2) | 21.8 | 16.7 / 500 / 30.1 |
| 6 threads reading DRAM (took 26.8-26.9 GB/s) | 23.0 / 11.8 | 43.4 / 84.9 | 34.6 / 492 / 14.2 (rep 1) |

Smart's fit from rep 1 (rep 2 queued far worse, 7.4 GB/s): A = 11.4 ms, B / 42 = 11.6 ms, so **50% of a smart token scales
with RAM bandwidth** (the earlier scaled guess said 69%).

Busy cores cost nothing; taken bandwidth costs a lot. Fit ms = A + B / GB/s left (42 now, ~14 beside the hog): A = 8.9 ms,
B / 42 = 7.1 ms, so **44% of a fast token scales with RAM bandwidth**. The CPU experts reach only 23 GB/s of the bus's 42 while
decoding (small calls, ~7 experts each), so decode is not purely bandwidth-bound and faster RAM buys less than its own %.

| Setting | expected read GB/s (82% of nominal, as now) | fast tok/s (measured slope) | smart tok/s (measured slope) | 4 chats total (DDR4-bound model, upper bound) |
|---|---|---|---|---|
| now: 3200 CL22 1.20 V | 42 (measured 41.5-42.3) | 62.6 | 43.5 | 100 |
| 3200 with tighter timings | ~43.3 | 63.5 (+1.4%) | 44.2 (+1.7%) | ~103 |
| 3466, FCLK 1733 (fallback) | ~45.5 | 64.8 (+3.5%) | 45.3 (+4.2%) | ~108 |
| **3600, FCLK 1800, 18-22-22-42, 1.35 V** | **~47.2** | **65.9 (+5.2%)** | **46.1 (+6.0%)** | **~112** |
| 3600 + Trfc 630 | ~48.6 | 66.6 (+6.4%) | 46.8 (+7.5%) | ~116 |

- Smart: its own measured fit above (A 11.4 ms, B 486 MB/GB/s), 2 reps, so softer than fast's 3.
- 4 chats: `docs/MULTICHAT_THROUGHPUT.md` has 4+ chats DDR4-bound, so total x bandwidth; solo decode is only 44%
  bandwidth-scaled, so this is the ceiling of the gain, not the expectation.
- 15K read: card-bound (`docs/PERF_FIRST_REASONING.md`, experiment 1): ~0%. Turn 2's host copy (2.1 s at 7.2 GB/s) scales
  with bandwidth: about -0.2 s at 3600; the pinned copy (`STRATA_POLY_MIRROR=lazy`) removes that copy instead.
- Not measured: the lower latency of CL18 at 3600 (a bandwidth hog cannot show it), so 3600's row may be a few % low.

## The BIOS steps (in the order Jon enters them)

Before anything: **Tool -> ASUS User Profile -> save the current settings as profile 1** ("stock"). That is the undo.

Step 1, the big one (DDR4-3600, fabric 1:1). Press Del at boot, F7 for Advanced Mode, **Ai Tweaker**:
1. Ai Overclock Tuner: **Manual** (D.O.C.P. would load the sticks' own 3200 CL22).
2. Memory Frequency: **DDR4-3600MHz**
3. FCLK Frequency: **1800MHz**
4. DRAM Timing Control: DRAM CAS# Latency **18**, Trcdrd **22**, Trcdwr **22**, DRAM RAS# PRE Time **22**, DRAM RAS# ACT Time
   **42**, Trc **64**; everything else **Auto**; Gear Down Mode **Enabled**.
5. DRAM Voltage: **1.35**
6. Leave SoC voltage on Auto (the board raises it for FCLK 1800; the manual shows no SoC voltage item for this board).
7. F10, save and reboot.

If it does not boot: the board retries and then says "Overclocking failed", F1 into setup, load profile 1. If it boots
but fails the test below: try Memory Frequency **DDR4-3466MHz** with FCLK **1733MHz**, same timings and voltage.

Step 2, only after step 1 passed the test (same frequency, refresh faster): DRAM Timing Control -> Trfc **630**
(350 ns at 3600; Auto at 3600 is about 990 for 16 Gb chips, which spends ~7% of the time refreshing). Retest.

## Checking it is stable (before trusting the PC with work)

1. **TestMem5** with the **anta777 "Extreme"** config, 3 cycles (about 1.5-2 h for 64 GB): 0 errors.
2. **Event Viewer -> Windows Logs -> System**, filter source **WHEA-Logger**: none after the change (FCLK 1800 trouble shows
   as WHEA 19 / "corrected hardware error" even when TestMem5 passes).
3. `python bench/mem_read_bw.py` shows the new bandwidth; `compute run --need rtx3070 -- bun bench/ram_slope.ts` re-measures.
4. A normal gaming session.

A silent memory error corrupts files (a model, a git repo) without a crash: no long jobs until 1 and 2 pass.

## Undo

F5 (Load Optimized Defaults) or Tool -> ASUS User Profile -> load profile 1, then F10. If it will not reach the BIOS: power
off, unplug, short the two **CLRTC** pins for 10 s (or take the coin battery out for 5 min), boot, load profile 1.
