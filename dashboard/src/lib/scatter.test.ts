import { describe, expect, it } from "vitest";
import {
  extractAcceptDecodeScatter,
  extractHardwareDecodeScatter,
  extractPromptPrefillScatter,
} from "./scatter.ts";
import type { BenchmarkRun, ChatTimingRun, HistoryPoint, InferenceEvent } from "./schema.ts";

describe("correlation scatter dataset extractors", () => {
  it("extracts prompt-vs-prefill, draft-accept-vs-decode, and hardware-vs-decode scatter datasets", () => {
    const baseMs = Date.UTC(2026, 11, 5, 15, 0, 0);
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
        atMs: baseMs,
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
        prefillTps: null,
        atMs: baseMs + 60_000,
        sourceRef: "bench/results.jsonl#L425",
      },
    ];

    const inferenceEvents: InferenceEvent[] = [
      {
        id: "live-1",
        tsMs: baseMs + 120_000,
        modelId: "qwen4-jonslatest",
        source: "gateway",
        status: "completed",
        promptTokens: 4000,
        genTokens: 120,
        loadMs: 0,
        prefillMs: 2000,
        firstReasoningMs: 2100,
        firstToolMs: 3200,
        decodeMs: 1500,
        decodeTps: 80.0,
        prefillTps: 2000.0,
        mtpAccepted: 84,
        mtpDrafted: 100,
        wallMs: 3600,
        error: null,
      },
    ];

    const runs: BenchmarkRun[] = [
      {
        n: 347,
        label: "ctx256_uvakv_q8_sfx",
        model: "./models/qwen4-iq2_xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        tps: 149.46,
        code: 139.64,
        prose: 159.28,
        edit: 210.26,
        prefill: 108.35,
        accept: 80.2,
        loadS: 7.6,
        vram: 7647,
        ctx: 262144,
        kv: "q8_0",
        spec: "ngram-suffix,draft-dflash2",
        bin: "llama-q4-uva-kv",
        ts: "2026-12-05T00:26:21Z",
        sourceRef: "bench/results.jsonl#L348",
      },
      {
        n: 390,
        label: "qwen4-09-obl-iq4-poly-q8ple HumanEval and GSM8K sample",
        model: "qwen4-09-obl-iq4-poly-q8ple",
        tps: 83.33,
        code: null,
        prose: null,
        edit: null,
        prefill: 206.88,
        accept: 83.3,
        loadS: null,
        vram: null,
        ctx: null,
        kv: null,
        spec: null,
        bin: null,
        ts: "2026-12-05T11:08:43Z",
        sourceRef: "bench/results.jsonl#L391",
      },
    ];

    const history: HistoryPoint[] = [
      {
        ts: baseMs + 10_000,
        gpuUtil: 92,
        gpuVramMib: 6600,
        gpuTempC: 61,
        gpuPowerW: 195,
        ramUsedGb: 48.2,
        colabCu: 1098,
        colabRate: 0,
        vpsLoad1m: 1.2,
        vpsDiskFreeGb: 40,
        latestDecodeTps: 78.5,
      },
    ];

    const promptPts = extractPromptPrefillScatter(inferenceEvents, chatTimings);
    expect(promptPts).toHaveLength(3);
    expect(promptPts[0]?.promptTokens).toBe(16354);
    expect(promptPts[0]?.group).toBe("IQ4-Poly (cold)");
    expect(promptPts[1]?.promptTokens).toBe(1742);
    expect(promptPts[1]?.prefillTps).toBeCloseTo(696.8, 1);

    const acceptPts = extractAcceptDecodeScatter(runs, inferenceEvents);
    expect(acceptPts).toHaveLength(3);
    expect(acceptPts.find((p) => p.id.startsWith("bench-347"))?.group).toBe("Suffix + DFlash2");
    expect(acceptPts.find((p) => p.id.startsWith("bench-390"))?.group).toBe("PolyStrata + MTP");
    expect(acceptPts.find((p) => p.id === "inf-live-1")?.acceptPct).toBe(84);

    const hw = extractHardwareDecodeScatter({ runs, history, inferenceEvents, chatTimings });
    // VRAM points: bench-347 (7647 MiB) + live D1 active snapshot (6600 MiB)
    expect(hw.vramPoints).toHaveLength(2);
    expect(hw.vramPoints.some((p) => p.vramMib === 7647 && p.group === "256K / UvaKV")).toBe(true);
    expect(hw.vramPoints.some((p) => p.vramMib === 6600 && p.sourceKind === "snapshot")).toBe(true);
    // Temp points: 3 live turns matched to nearby history snapshot + 1 active D1 snapshot
    expect(hw.tempPoints.filter((p) => p.sourceKind === "live-matched")).toHaveLength(3);
    expect(hw.tempPoints.filter((p) => p.sourceKind === "snapshot")).toHaveLength(1);

    // Graceful empty handling
    const emptyHw = extractHardwareDecodeScatter({});
    expect(emptyHw.tempPoints).toEqual([]);
    expect(emptyHw.vramPoints).toEqual([]);
  });
});

