import { Schema } from "effect";
import { describe, expect, it } from "vitest";
import { deriveMeasuredLatestSummary, deriveQualityFrontier, isDegradedColdChatRun } from "./quality.ts";
import { HistoryPointSchema, TelemetrySnapshotSchema } from "./schema.ts";
import {
  createBaselineSnapshot,
  extractHistoryPoint,
  formatConcurrencyHeadline,
  getFreshnessStatus,
  getSnapshotFreshness,
  normalizeRawGatewayStatus,
  resolveConcurrencyView,
} from "./snapshot.ts";
import { parseStateMd } from "./state-md.ts";

const SAMPLE_STATE_MD = `# Qwen4 Jon's Latest — Live State
*Updated: 2026-12-05 14:48 EST | Single source of truth*

## Latest (\`ollama/qwen4-jonslatest\`)
- **Model**: \`qwen4-09-obl-iq4-poly-q8ple\`
- **Engine**: PolyStrata BasinKV
- **Measured cold \`xhigh\`**: load **3.59 s** | decode **71–83 tok/s**
- **Targets**: **97%+ Same top-p**

## Active now
| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |
|---|---|---|---|---|
| Local RTX 3070 | \`<thread>\` | Running A/B | \`bench/ab_unified_poly.py\` | 14:51 |
| PolyStrata C++ | *built* | Unified binary ready | \`strata-poly.exe\` | 14:44 |

## Recent Landed
- **\`STRATA_FAST_LOAD=1\`**: pinned double-buffered upload

## Open, in order
1. **97%+ Same top-p model**: finish VPS KLD + H100 GPTQ
2. **Prove unified binary**: run cold xhigh + 40-task gate
`;

const ALL_BUSY_STATE_MD = `# Qwen4 Jon's Latest — Live State
*Updated: 2026-12-05 15:10 EST*

## Active now
| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |
|---|---|---|---|---|
| Local RTX 3070 | \`thread-1\` | Cold xhigh proof | \`bench/ab.py\` | 15:09 |
| Colab | \`thread-2\` | Running H100 GPTQ | \`colab/job.sh\` | 15:08 |
| VPS | \`thread-3\` | Running 32-chunk KLD | \`vps/job.sh\` | 15:07 |
`;

const ALL_IDLE_STATE_MD = `# Qwen4 Jon's Latest — Live State
*Updated: 2026-12-05 15:12 EST*

## Active now
| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |
|---|---|---|---|---|
| Local RTX 3070 | *free (compute run --need rtx3070)* | Idle | — | 15:12 |
| VPS | idle | Ready | — | 15:12 |
`;

describe("telemetry normalizer and Effect schemas", () => {
  it("parses STATE.md ownership, queue, and landed sections", () => {
    const parsed = parseStateMd(SAMPLE_STATE_MD);
    expect(parsed.updated).toBe("2026-12-05 14:48 EST");
    expect(parsed.latest.alias).toBe("ollama/qwen4-jonslatest");
    expect(parsed.activeNow).toHaveLength(2);
    expect(parsed.activeNow[0]?.isIdle).toBe(false);
    expect(parsed.activeNow[1]?.isIdle).toBe(true);
    expect(parsed.openQueue).toHaveLength(2);
    expect(parsed.openQueue[0]?.rank).toBe(1);
    expect(parsed.recentLanded).toHaveLength(1);
  });

  it("handles valid all-busy, all-idle, and empty fleet ownership tables", () => {
    const allBusy = parseStateMd(ALL_BUSY_STATE_MD);
    expect(allBusy.activeNow).toHaveLength(3);
    expect(allBusy.activeNow.every((r) => !r.isIdle)).toBe(true);

    const allIdle = parseStateMd(ALL_IDLE_STATE_MD);
    expect(allIdle.activeNow).toHaveLength(2);
    expect(allIdle.activeNow.every((r) => r.isIdle)).toBe(true);

    const empty = parseStateMd("");
    expect(empty.activeNow).toEqual([]);
    expect(empty.openQueue).toEqual([]);
  });

  it("normalizes gateway status, chat_timings, updated_ts, and derives measured latest provenance", () => {
    const raw = {
      seq: 42,
      updated_ts: { pc: 1_765_000_000, colab: 1_764_999_900, vps: 1_764_999_500 },
      pc: {
        gpu: ["36", "2640", "8192", "49", "42.86", "705"],
        ram: { used_gb: 22.0, total_gb: 68.6, pct: 32.1 },
        runs: [
          { n: 1, label: "poly_q8ple", tps: 83.3, prefill: 1770, load_s: 3.59, ctx: 266240 },
          {
            n: 413,
            label: "qwen4-10 eval",
            eval: { avg_decode_tps: 71.4, avg_prefill_tps: 180.3, draft_accept_rate: 85.9 },
          },
        ],
        chat_timings: [
          {
            n: 423,
            model: "qwen4-jonslatest",
            load: "cold",
            reasoning_effort: "xhigh",
            ready_s: 3.468,
            prefill_s: 8.129,
            first_reasoning_s: 11.828,
            first_answer_or_tool_s: 12.796,
            wall_s: 13.14,
            prompt_tokens: 16354,
            new_prompt_tokens: 16354,
            completion_tokens: 84,
            decode_tps: 63.7,
            at_ms: 1_765_000_000_000,
            source_ref: "bench/results.jsonl#L424",
          },
          {
            n: 424,
            model: "qwen4-jonslatest",
            load: "warm",
            reasoning_effort: "xhigh",
            ready_s: 0.391,
            prefill_s: 2.786,
            first_reasoning_s: 3.187,
            first_answer_or_tool_s: 5.422,
            wall_s: 6.344,
            prompt_tokens: 19075,
            new_prompt_tokens: 2638,
            completion_tokens: 231,
            decode_tps: 73.3,
            at_ms: 1_765_000_007_000,
            source_ref: "bench/results.jsonl#L425",
          },
        ],
        procs: [{ name: "pythonw.exe", cmd: "gateway.py", age_s: 120, ram_mb: 24 }],
      },
      colab: { balance: 1098.24, rate: 0.0, sessions: [] },
      vps: {
        load: ["15.13 11.30 8.40", "47 10"],
        step: "kld_obl_q6_97plus.log",
        results: [{ label: "obl_q6_hq", kld: 0.024, top: 95.233, source: "vps" }],
      },
      project: { checkpoints: [], commits: [] },
    };

    const snap = normalizeRawGatewayStatus(raw, {
      source: "live-gateway",
      receivedAtMs: 1_765_000_010_000,
      stateMdText: ALL_BUSY_STATE_MD,
    });

    const decoded = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(snap);
    expect(decoded.pc.gpu.vramUsedMib).toBe(2640);
    expect(decoded.vps.loadavg).toEqual([15.13, 11.3, 8.4]);
    expect(decoded.vps.ramTotalGb).toBe(47);
    expect(decoded.liveState.activeNow).toHaveLength(3);
    expect(decoded.pc.chatTimings).toHaveLength(2);
    expect(decoded.pc.runs[1]?.tps).toBe(71.4);
    expect(decoded.meta.updatedTs?.["pc"]).toBe(1_765_000_000_000);

    const summary = deriveMeasuredLatestSummary(decoded);
    expect(summary.coldLoadS.kind).toBe("measured");
    expect(summary.coldLoadS.value).toBeCloseTo(3.468, 3);
    expect(summary.coldLoadS.sourceRef).toBe("bench/results.jsonl#L424");
    expect(summary.firstToolS.value).toBeCloseTo(12.796, 3);
    expect(summary.decodeTpsCold.value).toBe(63.7);
    expect(summary.decodeTpsWarm?.value).toBe(73.3);
    expect(summary.bestVpsTopP.kind).toBe("measured");
    expect(summary.bestVpsTopP.value).toBeCloseTo(95.233, 3);

    const pt = Schema.decodeUnknownSync(HistoryPointSchema)(extractHistoryPoint(decoded));
    expect(pt.gpuTempC).toBe(49);
    expect(pt.colabCu).toBe(1098.24);
    expect(pt.latestDecodeTps).toBe(63.7);
  });

  it("reads snapshots stored before the 2026-12-05 rename (flagship/best keys) as latest", () => {
    const snap = normalizeRawGatewayStatus(
      {
        live_state: {
          flagship: { alias: "ollama/qwen4-jonslatest", items: [{ label: "Model", value: "qwen4-09" }] },
          active_now: [{ area: "Local RTX 3070", owner: "free", doing: "", files: "", updated: "" }],
        },
        project: {
          facts: { flagship: { name: "Old facts name", context_slot: 123456 } },
          checkpoints: [{ id: "qwen4-09-obl-iq4-poly-q8ple", name: "Qwen4 09", best: true, installed: true }],
        },
      },
      { source: "d1-snapshot", receivedAtMs: 1_796_506_005_000 },
    );
    expect(snap.liveState.latest.alias).toBe("ollama/qwen4-jonslatest");
    expect(snap.liveState.latest.items[0]?.value).toBe("qwen4-09");
    expect(snap.project.facts.latest.name).toBe("Old facts name");
    expect(snap.project.facts.latest.contextSlot).toBe(123456);
    expect(snap.project.checkpoints[0]?.latest).toBe(true);
  });

  it("classifies freshness across fresh, aging, stale, and offline baseline states", () => {
    const now = 1_765_000_600_000;
    expect(getFreshnessStatus(now - 10_000, now).level).toBe("fresh");
    expect(getFreshnessStatus(now - 120_000, now).level).toBe("aging");
    expect(getFreshnessStatus(now - 400_000, now).level).toBe("stale");
    expect(getFreshnessStatus(null, now).level).toBe("unavailable");

    const baseline = createBaselineSnapshot(now);
    const decoded = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(baseline);
    expect(decoded.meta.source).toBe("baseline");
    expect(decoded.project.facts.stepAnatomy.length).toBeGreaterThan(0);
    expect(getSnapshotFreshness(decoded.meta, now).level).toBe("unavailable");

    const refSummary = deriveMeasuredLatestSummary(decoded);
    expect(refSummary.coldLoadS.kind).toBe("reference");
    expect(refSummary.firstToolS.kind).toBe("reference");
  });

  it("excludes degraded outlier cold runs from headline latest KPIs and extracts STATE.md Q6-97Plus quality", () => {
    const stateMd = `# Qwen4 Jon's Latest — Live State
*Updated: 2026-12-05 15:30 EST*

## Latest (\`ollama/qwen4-jonslatest\`)
- **Measured cold \`xhigh\`**: load **2.75 s** (engine) / **3.25 s** (hot-standby) | prefill **8.13 s** (16.4K, **2,012 tok/s**)

## Active now
| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |
|---|---|---|---|---|
| VPS (\`ssh gpu-host\`) | \`<thread>\` | \`OBLITERATED-Q6-97Plus\` 32/32 KLD done (\`95.404%\` Same top-p, \`0.02147\` KLD) | \`vps/job.sh\` | 15:29 |
`;

    const raw = {
      seq: 99,
      pc: {
        runs: [
          {
            n: 390,
            label: "qwen4-09-obl-iq4-poly-q8ple HumanEval and GSM8K sample",
            model: "qwen4-09-obl-iq4-poly-q8ple",
            eval: { avg_decode_tps: 83.33, avg_prefill_tps: 206.88, draft_accept_rate: 83.3 },
          },
        ],
        chat_timings: [
          {
            n: 423,
            model: "qwen4-jonslatest",
            load: "cold",
            reasoning_effort: "xhigh",
            ready_s: 3.468,
            prefill_s: 8.129,
            first_reasoning_s: 11.828,
            first_answer_or_tool_s: 12.796,
            wall_s: 13.14,
            prompt_tokens: 16354,
            new_prompt_tokens: 16354,
            completion_tokens: 84,
            decode_tps: 63.7,
            source_ref: "bench/results.jsonl#L424",
          },
          {
            n: 425,
            model: "qwen4-jonslatest",
            load: "cold",
            reasoning_effort: "xhigh",
            ready_s: 3.313,
            prefill_s: 25.921,
            first_reasoning_s: 29.329,
            first_answer_or_tool_s: 30.11,
            wall_s: 30.407,
            prompt_tokens: 16540,
            new_prompt_tokens: 16540,
            completion_tokens: 64,
            decode_tps: 59.0,
            source_ref: "bench/results.jsonl#L426",
          },
        ],
      },
      vps: { results: [] },
    };

    const snap = normalizeRawGatewayStatus(raw, {
      source: "d1-snapshot",
      receivedAtMs: 1_765_000_000_000,
      stateMdText: stateMd,
    });

    expect(snap.pc.chatTimings?.[1] ? isDegradedColdChatRun(snap.pc.chatTimings[1]) : false).toBe(true);
    const summary = deriveMeasuredLatestSummary(snap);
    expect(summary.degradedColdCount).toBe(1);
    expect(summary.prefill15kS.value).toBeCloseTo(8.129, 3);
    expect(summary.prefill15kS.sourceRef).toBe("bench/results.jsonl#L424");
    expect(summary.firstToolS.value).toBeCloseTo(12.796, 3);
    expect(summary.coldLoadEngineS).toBeCloseTo(2.75, 2);
    expect(summary.decodeTpsEvalLatest.value).toBeCloseTo(83.33, 2);
    expect(summary.bestVpsTopP.kind).toBe("measured");
    expect(summary.bestVpsTopP.value).toBeCloseTo(95.404, 3);
    expect(summary.bestVpsKld).toBeCloseTo(0.02147, 5);

    const frontier = deriveQualityFrontier(snap);
    expect(frontier.some((p) => p.shortLabel === "Q6-97Plus" && Math.abs(p.sameTopP - 95.404) < 0.01)).toBe(true);
    expect(frontier.some((p) => p.shortLabel === "Q8_0 Ref" && p.sameTopP === 100)).toBe(true);
  });
});


describe("multi-chat concurrency normalization", () => {
  it("normalizes workbench.concurrency in both snake_case and camelCase plus multi-entry inFlight", () => {
    const snakeRaw = {
      seq: 201,
      pc: {
        gpu: ["78", "6820", "8192", "63", "188.5", "1845"],
        ram: { used_gb: 44.2, total_gb: 64.0, pct: 69.1 },
      },
      workbench: {
        in_flight: [
          {
            request_id: "req-a",
            model_id: "qwen4-jonslatest",
            path: "/v1/chat/completions",
            phase: "reasoning",
            load_kind: "warm",
            started_at_ms: 1_796_506_000_000,
            elapsed_ms: 4200,
            prompt_tokens: 16400,
            cached_tokens: 14200,
            gen_tokens: 95,
            decode_tps: 44.2,
            prefill_tps: 1920,
            slot_id: 0,
          },
          {
            request_id: "req-b",
            model_id: "qwen4-jonslatest",
            path: "/v1/chat/completions",
            phase: "generating",
            load_kind: "warm",
            started_at_ms: 1_796_506_001_500,
            elapsed_ms: 2700,
            prompt_tokens: 8200,
            cached_tokens: 8000,
            gen_tokens: 64,
            decode_tps: 41.8,
            prefill_tps: 2050,
            slot_id: 1,
          },
        ],
        concurrency: {
          active_chats: 2,
          max_batch_slots: 4,
          queued_chats: 1,
          parked_conversations: 2,
          parked_tokens: 32800,
          parked_mib: 412,
          recent_503_count_15m: 4,
          slots: [
            {
              slot_id: 0,
              state: "active",
              phase: "reasoning",
              request_id: "req-a",
              model_id: "qwen4-jonslatest",
              prompt_tokens: 16400,
              cached_tokens: 14200,
              gen_tokens: 95,
              decode_tps: 44.2,
              elapsed_s: 4.2,
            },
            {
              slot_id: 1,
              state: "active",
              phase: "generating",
              request_id: "req-b",
              model_id: "qwen4-jonslatest",
              prompt_tokens: 8200,
              cached_tokens: 8000,
              gen_tokens: 64,
              decode_tps: 41.8,
              elapsed_s: 2.7,
            },
          ],
          last_retry_chain: {
            ts_ms: 1_796_505_822_384,
            model_id: "qwen4-jonslatest",
            retry_count: 4,
            retry_wait_ms: 15480,
            engine_ttft_ms: 11610,
            user_perceived_ttft_ms: 27090,
            engine_wall_ms: 14360,
            user_perceived_wall_ms: 29840,
            last_error: "overlapping engine process running: strata-poly.exe",
            statuses: ["guard_refused"],
          },
        },
      },
    };

    const snapSnake = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(
      normalizeRawGatewayStatus(snakeRaw, { source: "live-gateway", receivedAtMs: 1_796_506_005_000 }),
    );
    expect(snapSnake.pc.inFlight).toHaveLength(2);
    expect(snapSnake.pc.concurrency?.activeChats).toBe(2);
    expect(snapSnake.pc.concurrency?.maxBatchSlots).toBe(4);
    expect(snapSnake.pc.concurrency?.queuedChats).toBe(1);
    expect(snapSnake.pc.concurrency?.parkedConversations).toBe(2);
    expect(snapSnake.pc.concurrency?.parkedTokens).toBe(32800);
    expect(snapSnake.pc.concurrency?.parkedMib).toBe(412);
    expect(snapSnake.pc.concurrency?.recent503Count15m).toBe(4);
    expect(snapSnake.pc.concurrency?.lastRetryChain?.retryCount).toBe(4);
    expect(formatConcurrencyHeadline(snapSnake.pc.concurrency!, 6820, true)).toContain(
      "Scaling: 2 / 4 active + 1 queued",
    );

    // camelCase payload
    const camelRaw = {
      seq: 202,
      workbench: {
        concurrency: {
          activeChats: 2,
          maxBatchSlots: 4,
          queuedChats: 0,
          parkedConversations: 1,
          parkedTokens: 16400,
          parkedMib: 227,
          recent503Count15m: 0,
          slots: [
            {
              slotId: 0,
              state: "active",
              phase: "answering",
              promptTokens: 12000,
              cachedTokens: 10000,
              genTokens: 140,
              decodeTps: 62.5,
              elapsedS: 3.1,
            },
          ],
          lastRetryChain: null,
        },
      },
    };

    const snapCamel = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(
      normalizeRawGatewayStatus(camelRaw, { source: "d1-snapshot", receivedAtMs: 1_796_506_010_000 }),
    );
    expect(snapCamel.pc.concurrency?.activeChats).toBe(2);
    expect(snapCamel.pc.concurrency?.parkedTokens).toBe(16400);
    expect(snapCamel.pc.concurrency?.slots[0]?.decodeTps).toBe(62.5);
    expect(formatConcurrencyHeadline(snapCamel.pc.concurrency!, 6800, true)).toBe(
      "2 / 4 active slots · 1 parked in RAM (16.4K tok, 227 MiB)",
    );

    // Legacy snapshot without concurrency field validates cleanly and falls back gracefully
    const legacySnap = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(
      normalizeRawGatewayStatus(
        { seq: 50, pc: { gpu: ["5", "620", "8192", "42", "14.2", "210"] } },
        { source: "d1-snapshot", receivedAtMs: 1_796_506_020_000 },
      ),
    );
    expect(legacySnap.pc.concurrency).toBeUndefined();
    const fallback = resolveConcurrencyView(legacySnap.pc);
    expect(fallback.activeChats).toBe(0);
    expect(fallback.maxBatchSlots).toBe(2);
    expect(formatConcurrencyHeadline(fallback, legacySnap.pc.gpu.vramUsedMib, false)).toBe(
      "Idle · ready for 2+ concurrent chats (0 MiB engine VRAM standby)",
    );
  });


  it("normalizes gateway last_retry_chain seconds and outcomes fields", () => {
    const nowMs = 1_765_057_000_000;
    const snap = normalizeRawGatewayStatus(
      {
        workbench: {
          concurrency: {
            batch_slots: 3,
            active_chats: 1,
            last_retry_chain: {
              at: 1_765_056_990,
              model: "qwen4-jonslatest",
              retry_count: 2,
              retry_wait_s: 14.5,
              first_reasoning_s: 4.2,
              user_perceived_first_reasoning_s: 18.7,
              wall_s: 9.0,
              user_perceived_wall_s: 23.5,
              outcomes: ["guard_refused", "guard_refused"],
              error: "guard refused",
            },
          },
        },
      },
      { source: "live-gateway", receivedAtMs: nowMs },
    );
    const chain = snap.pc.concurrency?.lastRetryChain;
    expect(chain).not.toBeNull();
    expect(chain?.retryCount).toBe(2);
    expect(chain?.retryWaitMs).toBe(14_500);
    expect(chain?.engineTtftMs).toBe(4_200);
    expect(chain?.userPerceivedTtftMs).toBe(18_700);
    expect(chain?.engineWallMs).toBe(9_000);
    expect(chain?.userPerceivedWallMs).toBe(23_500);
    expect(chain?.statuses).toEqual(["guard_refused", "guard_refused"]);
  });
});
