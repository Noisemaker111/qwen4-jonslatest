import { describe, expect, it } from "vitest";
import {
  analyzeInferenceReliability,
  computePercentiles,
  computeTelemetryPercentiles,
  mergeTurnSamples,
} from "./percentiles.ts";
import type { ChatTimingRun, InferenceEvent } from "./schema.ts";

describe("percentile math and telemetry percentile reports", () => {
  it("handles empty, single-point, non-finite, and skewed distributions accurately", () => {
    const empty = computePercentiles([]);
    expect(empty).toEqual({ n: 0, p50: null, p95: null, p99: null, min: null, max: null });

    const onlyBad = computePercentiles([null, undefined, Number.NaN, Number.POSITIVE_INFINITY]);
    expect(onlyBad.n).toBe(0);
    expect(onlyBad.p50).toBeNull();

    const single = computePercentiles([42.5]);
    expect(single).toEqual({ n: 1, p50: 42.5, p95: 42.5, p99: 42.5, min: 42.5, max: 42.5 });

    // Skewed distribution: 19 fast runs (1.0..1.9s) + 1 severe tail outlier (30.0s)
    const skewedValues = [
      ...Array.from({ length: 19 }, (_, i) => 1 + i * 0.05),
      30.0,
    ];
    const skewed = computePercentiles(skewedValues);
    expect(skewed.n).toBe(20);
    expect(skewed.min).toBeCloseTo(1.0, 5);
    expect(skewed.max).toBe(30.0);
    expect(skewed.p50).toBeCloseTo(1.475, 3);
    // rank for p95 on n=20 -> 0.95 * 19 = 18.05 -> 1.90 + 0.05 * (30.0 - 1.90) = 3.305
    expect(skewed.p95).toBeCloseTo(3.305, 3);
    // rank for p99 on n=20 -> 0.99 * 19 = 18.81 -> 1.90 + 0.81 * (30.0 - 1.90) = 24.661
    expect(skewed.p99).toBeCloseTo(24.661, 3);
  });

  it("deduplicates backfilled inference events against chat timings and filters by window, scope, and model", () => {
    const nowMs = Date.UTC(2026, 11, 5, 18, 0, 0);
    const chatTimings: ChatTimingRun[] = [
      {
        n: 423,
        model: "qwen4-jonslatest",
        load: "cold",
        reasoningEffort: "xhigh",
        readyS: 3.47,
        prefillS: 8.13,
        firstReasoningS: 11.83,
        firstAnswerOrToolS: 12.8,
        wallS: 13.14,
        promptTokens: 16354,
        newPromptTokens: 16354,
        completionTokens: 84,
        decodeTps: 63.7,
        prefillTps: 2011.6,
        atMs: nowMs - 2 * 3_600_000,
        sourceRef: "bench/results.jsonl#L424",
      },
      {
        n: 424,
        model: "qwen4-jonslatest",
        load: "warm",
        reasoningEffort: "xhigh",
        readyS: 0.0,
        prefillS: 2.5,
        firstReasoningS: 2.6,
        firstAnswerOrToolS: 4.1,
        wallS: 4.7,
        promptTokens: 18345,
        newPromptTokens: 1742,
        completionTokens: 148,
        decodeTps: 73.3,
        prefillTps: 696.8,
        atMs: nowMs - 3_600_000,
        sourceRef: "bench/results.jsonl#L425",
      },
      {
        n: 365,
        model: "qwen4-obliterated-iq4",
        load: "cold",
        reasoningEffort: "xhigh",
        readyS: 12.0,
        prefillS: 32.5,
        firstReasoningS: 45.0,
        firstAnswerOrToolS: 49.1,
        wallS: 51.9,
        promptTokens: 14836,
        newPromptTokens: 14836,
        completionTokens: 100,
        decodeTps: 28.1,
        prefillTps: 456.5,
        atMs: nowMs - 4 * 86_400_000,
        sourceRef: "bench/results.jsonl#L366",
      },
    ];

    // Duplicate of L424 arriving from D1 inference_events with MTP counts
    const inferenceEvents: InferenceEvent[] = [
      {
        id: "results-L424",
        tsMs: nowMs - 2 * 3_600_000,
        modelId: "qwen4-jonslatest",
        source: "gateway-cold",
        status: "completed",
        promptTokens: 16354,
        genTokens: 84,
        loadMs: 3470,
        prefillMs: 8130,
        firstReasoningMs: 11830,
        firstToolMs: 12800,
        decodeMs: 1318,
        decodeTps: 63.7,
        prefillTps: 2011.6,
        mtpAccepted: 85,
        mtpDrafted: 100,
        wallMs: 13140,
        error: null,
      },
    ];

    const merged = mergeTurnSamples(inferenceEvents, chatTimings);
    expect(merged).toHaveLength(3);
    const l424 = merged.find((t) => t.canonicalKey === "results-L424");
    expect(l424?.newPromptTokens).toBe(16354);
    expect(l424?.mtpAccepted).toBe(85);

    // 24h window excludes the 4-day-old run
    const report24h = computeTelemetryPercentiles({
      inferenceEvents,
      chatTimings,
      range: "24h",
      scope: "all",
      nowMs,
    });
    expect(report24h.turnCount).toBe(2);
    // Warm 0.0s load excluded in "all" mode so cold load tail is visible
    expect(report24h.loadS.n).toBe(1);
    expect(report24h.loadS.p50).toBeCloseTo(3.47, 2);
    expect(report24h.decodeTps.n).toBe(2);
    expect(report24h.decodeTps.p50).toBeCloseTo(68.5, 1);

    // Cold-only + all-history includes both cold runs
    const reportCold = computeTelemetryPercentiles({
      inferenceEvents,
      chatTimings,
      range: "all",
      scope: "cold",
      nowMs,
    });
    expect(reportCold.turnCount).toBe(2);
    expect(reportCold.firstToolS.p50).toBeCloseTo((12.8 + 49.1) / 2, 2);

    // Model filter isolates qwen4-obliterated-iq4
    const reportObl = computeTelemetryPercentiles({
      inferenceEvents,
      chatTimings,
      range: "all",
      modelFilter: "qwen4-obliterated-iq4",
      nowMs,
    });
    expect(reportObl.turnCount).toBe(1);
    expect(reportObl.decodeTps.p50).toBeCloseTo(28.1, 1);
  });
});


describe("honest retry/503 reliability reconstruction", () => {
  it("reconstructs the real 16:23:42..16:24:12 4x guard_refused retry chain and computes user-perceived wait", () => {
    const events: InferenceEvent[] = [
      {
        id: "live-1796505822383-2cbb5f2f",
        tsMs: 1_796_505_822_447,
        modelId: "qwen4-jonslatest",
        source: "gateway-error",
        status: "guard_refused",
        promptTokens: null,
        genTokens: null,
        loadMs: null,
        prefillMs: null,
        firstReasoningMs: null,
        firstToolMs: null,
        decodeMs: null,
        decodeTps: null,
        prefillTps: null,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 63,
        error: "not starting qwen4-09-obl-iq4-poly-q8ple: GPU already busy (util 54%, 6714 MiB used)",
      },
      {
        id: "live-1796505822397-90d278ce",
        tsMs: 1_796_505_822_508,
        modelId: "qwen4-jonslatest",
        source: "gateway-error",
        status: "guard_refused",
        promptTokens: null,
        genTokens: null,
        loadMs: null,
        prefillMs: null,
        firstReasoningMs: null,
        firstToolMs: null,
        decodeMs: null,
        decodeTps: null,
        prefillTps: null,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 109,
        error: "not starting qwen4-09-obl-iq4-poly-q8ple: GPU already busy (util 54%, 6714 MiB used)",
      },
      {
        id: "live-1796505824523-60d57dbb",
        tsMs: 1_796_505_824_609,
        modelId: "qwen4-jonslatest",
        source: "gateway-error",
        status: "guard_refused",
        promptTokens: null,
        genTokens: null,
        loadMs: null,
        prefillMs: null,
        firstReasoningMs: null,
        firstToolMs: null,
        decodeMs: null,
        decodeTps: null,
        prefillTps: null,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 78,
        error: "not starting qwen4-09-obl-iq4-poly-q8ple: GPU already busy (util 54%, 6642 MiB used)",
      },
      {
        id: "live-1796505829318-22c19587",
        tsMs: 1_796_505_829_376,
        modelId: "qwen4-jonslatest",
        source: "gateway-error",
        status: "guard_refused",
        promptTokens: null,
        genTokens: null,
        loadMs: null,
        prefillMs: null,
        firstReasoningMs: null,
        firstToolMs: null,
        decodeMs: null,
        decodeTps: null,
        prefillTps: null,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 46,
        error: "not starting qwen4-09-obl-iq4-poly-q8ple: overlapping engine process running: strata-poly.exe (pid 8556)",
      },
      {
        id: "live-1796505837872-01ab0cdf",
        tsMs: 1_796_505_852_224,
        modelId: "qwen4-jonslatest",
        source: "gateway-cold",
        status: "completed",
        promptTokens: 16349,
        genTokens: 168,
        loadMs: 3172,
        prefillMs: 8316,
        firstReasoningMs: 11610,
        firstToolMs: 13735,
        decodeMs: 2737.9,
        decodeTps: 61.4,
        prefillTps: 1966,
        mtpAccepted: 78,
        mtpDrafted: 109,
        wallMs: 14360,
        error: null,
      },
      {
        id: "live-1796505852975-41a8b3ee",
        tsMs: 1_796_505_862_794,
        modelId: "qwen4-jonslatest",
        source: "gateway-warm",
        status: "completed",
        promptTokens: 16607,
        genTokens: 432,
        loadMs: 0,
        prefillMs: 3003,
        firstReasoningMs: 3015,
        firstToolMs: 6969,
        decodeMs: 6801,
        decodeTps: 63.5,
        prefillTps: 1438.1,
        mtpAccepted: 205,
        mtpDrafted: 293,
        wallMs: 9812,
        error: null,
      },
    ];

    const report = analyzeInferenceReliability(events, { nowMs: 1_796_506_200_000 });
    expect(report.totalAttempts).toBe(6);
    expect(report.completedCount).toBe(2);
    expect(report.failedCount).toBe(4);
    expect(report.successRatePct).toBeCloseTo(33.3, 1);
    expect(report.failures1h).toBe(4);
    expect(report.failures24h).toBe(4);
    expect(report.failuresAll).toBe(4);
    expect(report.statusCounts["guard_refused"]).toBe(4);
    expect(report.retryChains).toHaveLength(1);

    const chain = report.retryChains[0]!;
    expect(chain.completedEventId).toBe("live-1796505837872-01ab0cdf");
    expect(chain.retryCount).toBe(4);
    // First failure start = 1796505822447 - 63 = 1796505822384; success start = 1796505852224 - 14360 = 1796505837864
    expect(chain.retryWaitMs).toBe(15480);
    expect(chain.engineTtftMs).toBe(11610);
    expect(chain.userPerceivedTtftMs).toBe(27090);
    expect(chain.engineWallMs).toBe(14360);
    expect(chain.userPerceivedWallMs).toBe(29840);
    expect(chain.statuses).toEqual(["guard_refused"]);
    expect(chain.lastError).toContain("overlapping engine process");

    // Percentile report excludes 4 failed attempts from latency turns, surfaces them in reliability,
    // and includes user-perceived TTFT/wall with retry wait.
    const pct = computeTelemetryPercentiles({
      inferenceEvents: events,
      range: "all",
      scope: "all",
      nowMs: 1_796_506_200_000,
    });
    expect(pct.turnCount).toBe(2);
    expect(pct.reliability.failedCount).toBe(4);
    expect(pct.reliability.successRatePct).toBeCloseTo(33.3, 1);
    expect(pct.reliability.retriedTurns).toBe(1);
    expect(pct.firstReasoningS.max).toBeCloseTo(11.61, 2);
    expect(pct.userPerceivedTtftS.max).toBeCloseTo(27.09, 2);
    expect(pct.userPerceivedWallS.max).toBeCloseTo(29.84, 2);
  });

  it("prefers explicit gateway retry fields when present on a completed event", () => {
    const explicitEvent: InferenceEvent = {
      id: "live-explicit-1",
      tsMs: 1_796_507_000_000,
      modelId: "qwen4-jonslatest",
      source: "gateway-cold",
      status: "completed",
      promptTokens: 16000,
      genTokens: 100,
      loadMs: 3200,
      prefillMs: 8100,
      firstReasoningMs: 11500,
      firstToolMs: 12900,
      decodeMs: 1500,
      decodeTps: 66.7,
      prefillTps: 1975,
      mtpAccepted: 80,
      mtpDrafted: 100,
      wallMs: 13200,
      error: null,
      retryCount: 3,
      retryWaitMs: 16400,
      userPerceivedFirstReasoningMs: 27900,
      userPerceivedWallMs: 29600,
    };

    const report = analyzeInferenceReliability([explicitEvent], { nowMs: 1_796_507_050_000 });
    expect(report.retryChains).toHaveLength(1);
    expect(report.retryChains[0]?.explicit).toBe(true);
    expect(report.retryChains[0]?.retryCount).toBe(3);
    expect(report.retryChains[0]?.retryWaitMs).toBe(16400);
    expect(report.retryChains[0]?.userPerceivedTtftMs).toBe(27900);
    expect(report.retryChains[0]?.userPerceivedWallMs).toBe(29600);
  });

  it("does not misattribute an overlapping concurrent chat failure as a retry of a parallel turn", () => {
    const events: InferenceEvent[] = [
      // Concurrent request A failed at t+26s while request B had already started at t+0s and finished at t+102s
      {
        id: "concurrent-fail",
        tsMs: 1_796_507_026_000,
        modelId: "qwen4-jonslatest",
        source: "gateway-error",
        status: "proxy_error",
        promptTokens: null,
        genTokens: null,
        loadMs: null,
        prefillMs: null,
        firstReasoningMs: null,
        firstToolMs: null,
        decodeMs: null,
        decodeTps: null,
        prefillTps: null,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 500,
        error: "connection aborted",
      },
      {
        id: "concurrent-ok",
        tsMs: 1_796_507_102_000,
        modelId: "qwen4-jonslatest",
        source: "gateway-cold",
        status: "completed",
        promptTokens: 488,
        genTokens: 62,
        loadMs: 25_000,
        prefillMs: 47_000,
        firstReasoningMs: 92_800,
        firstToolMs: 95_000,
        decodeMs: 7_000,
        decodeTps: 8.8,
        prefillTps: 10.4,
        mtpAccepted: null,
        mtpDrafted: null,
        wallMs: 102_000,
        error: null,
      },
    ];

    const report = analyzeInferenceReliability(events, { nowMs: 1_796_507_120_000 });
    expect(report.failedCount).toBe(1);
    expect(report.retryChains).toHaveLength(0);
    expect(report.recentFailures).toHaveLength(1);
  });
});

