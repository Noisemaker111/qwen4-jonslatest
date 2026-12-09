import { Schema } from "effect";
import { describe, expect, it } from "vitest";
import { resolveColabOverview } from "./colab.ts";
import {
  assignMilestoneLabels,
  formatCompactTokens,
  formatDetroitDateTime,
  formatDetroitFull,
  formatDetroitTime,
  formatDetroitTimeSec,
  formatHostRamGib,
  formatMilestoneBase,
  formatStateTimestampDetroit,
  normalizeHostRamGib,
} from "./format.ts";
import { type HistoryPoint, TelemetrySnapshotSchema } from "./schema.ts";
import { normalizeRawGatewayStatus } from "./snapshot.ts";

describe("human-readable milestone labels", () => {
  it("maps checkpoints, quants, speculative modes, and variants to concise milestone labels", () => {
    expect(formatMilestoneBase({ model: "qwen4-09-obl-iq4-poly-q8ple" })).toBe("IQ4-Poly");
    expect(formatMilestoneBase({ model: "qwen4-jonslatest" })).toBe("IQ4-Poly");
    expect(formatMilestoneBase({ model: "qwen4-10-obl-q4-hq-poly" })).toBe("Q4HQ-Poly");
    expect(formatMilestoneBase({ model: "OBLITERATED-Q6-97Plus" })).toBe("Q6-97Plus");
    expect(formatMilestoneBase({ model: "OBLITERATED-Q8_0" })).toBe("Q8-Ref");
    expect(formatMilestoneBase({ label: "loop-t2 experiment" })).toBe("Loop-T2");
    expect(
      formatMilestoneBase({
        model: "./models/qwen4-iq2_xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        spec: "draft-dflash2",
      }),
    ).toBe("DFlash2");
    expect(
      formatMilestoneBase({
        model: "./models/qwen4-iq2_xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        label: "ctx256_uvakv_q8_sfx",
        bin: "llama-q4-uva-kv",
      }),
    ).toBe("IQ2-UvaKV");
    expect(formatMilestoneBase({ model: "qwen4-obliterated-iq4" })).toBe("IQ4-OBL");
    expect(formatMilestoneBase({ model: "qwen4-stock-iq4" })).toBe("IQ4-XS");
    expect(formatCompactTokens(16354)).toBe("16.4K");
    expect(formatCompactTokens(266240)).toBe("266K");
    expect(formatCompactTokens(473)).toBe("473");
  });

  it("disambiguates duplicate milestones deterministically without raw #NNN line IDs", () => {
    const baseMs = Date.UTC(2026, 11, 5, 14, 10, 0);
    const series = [
      { id: 375, model: "qwen4-obliterated-iq4", tsMs: baseMs, sourceRef: "bench/results.jsonl#L375" },
      { id: 420, model: "qwen4-jonslatest", tsMs: baseMs + 60_000, sourceRef: "bench/results.jsonl#L420" },
      { id: 421, model: "qwen4-jonslatest", tsMs: baseMs + 120_000, sourceRef: "bench/results.jsonl#L421" },
      { id: 422, model: "qwen4-jonslatest", tsMs: baseMs + 120_000, sourceRef: "bench/results.jsonl#L422" },
      { id: 424, model: "qwen4-10-obl-q4-hq-poly", tsMs: baseMs + 180_000, sourceRef: "bench/results.jsonl#L424" },
    ];

    const labeled = assignMilestoneLabels(
      series,
      (x) => ({ model: x.model, tsMs: x.tsMs, sourceRef: x.sourceRef }),
    );

    // 2026-12-05 14:11 UTC == 9:11 AM America/Detroit (EST, UTC-5)
    expect(labeled.map((l) => l.axisLabel)).toEqual([
      "IQ4-OBL",
      "IQ4-Poly 9:11 AM",
      "IQ4-Poly 9:12 AM ·1",
      "IQ4-Poly 9:12 AM ·2",
      "Q4HQ-Poly",
    ]);

    // Never falls back to raw #NNN line numbers or 24-hour UTC and every axis label is unique
    const unique = new Set(labeled.map((l) => l.axisLabel));
    expect(unique.size).toBe(series.length);
    for (const l of labeled) {
      expect(l.axisLabel).not.toMatch(/^#\d+$/);
      expect(l.axisLabel).not.toMatch(/\b14:1[12]\b/);
    }
  });

  it("includes Detroit EST date in duplicate timestamps when series spans >24h and uses ordinals when timestamps are absent", () => {
    const day1 = Date.UTC(2026, 11, 4, 9, 5, 0); // Dec 4, 4:05 AM EST
    const day2 = Date.UTC(2026, 11, 6, 22, 0, 0); // Dec 6, 5:00 PM EST (never 17:00 or 22:00)
    const multiDay = assignMilestoneLabels(
      [
        { model: "qwen4-jonslatest", tsMs: day1 },
        { model: "qwen4-jonslatest", tsMs: day2 },
      ],
      (x) => x,
    );
    expect(multiDay.map((m) => m.axisLabel)).toEqual([
      "IQ4-Poly Dec 4, 4:05 AM",
      "IQ4-Poly Dec 6, 5:00 PM",
    ]);

    const noTs = assignMilestoneLabels(
      [{ model: "qwen4-jonslatest" }, { model: "qwen4-jonslatest" }],
      (x) => x,
    );
    expect(noTs.map((m) => m.axisLabel)).toEqual(["IQ4-Poly ·1", "IQ4-Poly ·2"]);
  });
});


describe("America/Detroit EST timezone formatting, GiB host RAM, and Colab session status", () => {
  it("formats all timestamps in America/Detroit 12-hour EST/EDT — never 17:00 or UTC", () => {
    // 2026-12-05T22:00:00Z == 5:00 PM EST in Detroit (never 17:00 or 22:00 or UTC)
    const utc5pmDetroit = Date.UTC(2026, 11, 5, 22, 0, 42);
    expect(formatDetroitTime(utc5pmDetroit)).toBe("5:00 PM");
    expect(formatDetroitTimeSec(utc5pmDetroit)).toBe("5:00:42 PM");
    expect(formatDetroitDateTime(utc5pmDetroit)).toBe("Dec 5, 5:00 PM");
    const full = formatDetroitFull(utc5pmDetroit);
    expect(full).toContain("Dec 5");
    expect(full).toContain("5:00:42 PM");
    expect(full).toContain("EST");
    expect(full).not.toContain("17:00");
    expect(full).not.toContain("UTC");

    // 17:00 UTC in December == 12:00 PM EST in Detroit
    const utc1700 = Date.UTC(2026, 11, 5, 17, 0, 0);
    expect(formatDetroitTime(utc1700)).toBe("12:00 PM");
    expect(formatDetroitTime(utc1700)).not.toContain("17:00");

    // Embedded STATE.md / git 24-hour strings normalize cleanly to Detroit 12-hour EST
    expect(formatStateTimestampDetroit("2026-12-05 16:14 EST")).toBe("Dec 5, 4:14 PM EST");
    expect(formatStateTimestampDetroit("17:00")).toBe("5:00 PM");
    expect(formatStateTimestampDetroit("16:59")).toBe("4:59 PM");
    expect(formatStateTimestampDetroit("00:05")).toBe("12:05 AM");
    expect(formatStateTimestampDetroit("2026-12-05T22:00:00Z")).toBe("Dec 5, 5:00 PM EST");
    expect(formatStateTimestampDetroit("2026-12-04 03:29:15 -0500")).toBe("Dec 4, 3:29 AM EST");
  });

  it("converts decimal 68.6 GB host RAM readings to consistent 63.9 GiB", () => {
    const norm = normalizeHostRamGib({ usedGb: 23.3, totalGb: 68.6, pct: 34.0 });
    expect(norm?.totalGib).toBeCloseTo(63.9, 1);
    expect(norm?.usedGib).toBeCloseTo(21.7, 1);
    expect(formatHostRamGib({ usedGb: 23.3, totalGb: 68.6, pct: 34.0 })).toBe("21.7 / 63.9 GiB (34%)");

    // Already binary GiB values stay untouched
    const binary = normalizeHostRamGib({ usedGb: 24.0, totalGb: 64.0, pct: 37.5 });
    expect(binary?.totalGib).toBe(64.0);
    expect(binary?.usedGib).toBe(24.0);
  });

  it("marks active Colab sessions as Running without contradiction when probe_status is active or CU burn > 0", () => {
    const raw = {
      seq: 300,
      colab: {
        balance: 1097.87,
        rate: 2.17,
        session_details: [
          {
            session: "qwen4_t4",
            hardware: "T4",
            alive: false,
            probe_status: "active",
            active_job: { job_name: "job_obl_t4_gptq" },
          },
        ],
      },
    };

    const snap = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(
      normalizeRawGatewayStatus(raw, { source: "d1-snapshot", receivedAtMs: 1_796_508_000_000 }),
    );
    expect(snap.colab.sessions).toHaveLength(1);
    expect(snap.colab.sessions[0]?.alive).toBe(true);
    expect(snap.colab.sessions[0]?.activeJob).toBe("job_obl_t4_gptq");

    const overview = resolveColabOverview(snap.colab, [], snap.liveState);
    expect(overview.activeSessionCount).toBe(1);
    expect(overview.sessions[0]?.running).toBe(true);
    expect(overview.sessions[0]?.stage).toBe("job_obl_t4_gptq");

    // Transient null Colab snapshot falls back to D1 history without showing 0 active / 0.00 CU/h
    const nullSnap = normalizeRawGatewayStatus(
      { seq: 301, colab: {} },
      { source: "d1-snapshot", receivedAtMs: 1_796_508_015_000 },
    );
    const historyFallback: HistoryPoint[] = [
      {
        ts: 1_796_508_000_000,
        gpuUtil: 10,
        gpuVramMib: 860,
        gpuTempC: 41,
        gpuPowerW: 11,
        ramUsedGb: 21.0,
        colabCu: 1097.33,
        colabRate: 2.17,
        vpsLoad1m: 1.5,
        vpsDiskFreeGb: 33.3,
        latestDecodeTps: 63.5,
      },
    ];
    const resolvedFallback = resolveColabOverview(nullSnap.colab, historyFallback, nullSnap.liveState);
    expect(resolvedFallback.balance).toBe(1097.33);
    expect(resolvedFallback.rate).toBe(2.17);
    expect(resolvedFallback.activeSessionCount).toBe(1);
    expect(resolvedFallback.fromHistoryFallback).toBe(true);
  });
});

