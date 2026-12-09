import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";
import { QUALITY_KLD_BAR, bestByKld, meetsQualityBar, qualityBarPct } from "./goal";
import { deriveQualityFrontier, parseLatestQuality } from "./quality";
import { normalizeRawGatewayStatus } from "./snapshot";
import type { AgentRun, LiveState } from "./schema";

const SRC = join(import.meta.dirname, "..");

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return sourceFiles(p);
    return /\.(ts|tsx)$/.test(name) && !/\.test\.ts$|routeTree\.gen\.ts$/.test(name) ? [p] : [];
  });
}

// The retired goal was "97% Same top-p vs Q8_0". Old model names like Q6-97Plus are history and
// stay; any 97 used as a goal, target, threshold or chart line is the old goal coming back.
const RETIRED_GOAL_PATTERNS: ReadonlyArray<[string, RegExp]> = [
  ["97 named as goal/target", /\b97(\.0+)?\s*%?\s*\+?\s*(goal|target)/i],
  ["goal/target naming 97", /(goal|target)\b[^\n]{0,24}\b97(\.0+)?\s*%/i],
  ["comparison against 97", /(>=|<=|[<>]|-|\+)\s*97(\.0+)?\b(?![\d.])/],
  ["chart line or tick at 97", /(y=\{\s*97|ticks=\{\[[^\]]*\b97\b)/],
];

describe("quality goal", () => {
  it("no dashboard source brings back the retired 97% Same top-p goal", () => {
    const hits: string[] = [];
    for (const file of sourceFiles(SRC)) {
      readFileSync(file, "utf8")
        .split("\n")
        .forEach((line, i) => {
          for (const [why, re] of RETIRED_GOAL_PATTERNS) {
            if (re.test(line)) hits.push(`${relative(SRC, file)}:${i + 1} (${why}): ${line.trim()}`);
          }
        });
    }
    expect(hits, "The quality goal is the KLD bar in src/lib/goal.ts, not 97% Same top-p").toEqual([]);
  });

  it("marks measured candidates at or under the KLD bar as meeting it", () => {
    expect(QUALITY_KLD_BAR).toBe(0.025);
    expect(meetsQualityBar({ kld: 0.0236 })).toBe(true);
    expect(meetsQualityBar({ kld: 0.025 })).toBe(true);
    expect(meetsQualityBar({ kld: 0.0563 })).toBe(false);
    expect(meetsQualityBar({ kld: 0 })).toBe(false);
    expect(meetsQualityBar({ kld: 0.0249, isReference: true })).toBe(false);
    expect(qualityBarPct(0.05)).toBe(50);
    expect(qualityBarPct(0.02)).toBe(100);
    expect(
      bestByKld([
        { kld: 0.0563 },
        { kld: 0.0236 },
        { kld: 0, isReference: true },
        { kld: 0 },
      ])?.kld,
    ).toBe(0.0236);
  });

  it("reads latest's own KLD from STATE.md so the headline shows what Jon runs", () => {
    const live = {
      latest: {
        model: "qwen4-09-obl-iq4-poly-q8ple (UD-IQ4_XS, xhigh) — 93.81% Same top-p (KLD 0.0563, measured on 3070 in 83 s)",
        measured: null,
      },
    } as unknown as LiveState;
    expect(parseLatestQuality(live)).toEqual({ sameTopP: 93.81, kld: 0.0563 });
    expect(meetsQualityBar({ kld: 0.0563 })).toBe(false);
  });

  it("scores the pinned-gate rows as builds vs the bar, never Q8_0 backend checks or other base models", () => {
    const run = (runId: string, modelId: string | null, sameTopP: number, kldMean: number): AgentRun => ({
      runId,
      tsMs: 1_796_600_000_000,
      host: "vps",
      kind: "kld",
      modelId,
      stage: "kld",
      status: "ok",
      scorePct: null,
      kldMean,
      sameTopP,
      decodeTps: null,
      prefillTps: null,
      cuUsed: null,
      artifactPath: null,
      artifactSha256: null,
      notes: null,
      payloadJson: null,
    });
    // Rows as stored live in D1 on 2026-12-07 (older gate first, pinned gate after)
    const runs = [
      run("dp-local-kld-dp-q6q8-29g", "OBLITERATED-DP-Q6Q8-29G", 95.772, 0.022337),
      run("job_satv2_dp_a100-x-satv2_dp_q6q8_29g_gptqd1", "satv2_dp_q6q8_29g_gptqd1", 95.907, 0.022029),
      run("calib-dpq6q8_vs_q8cpu-20261207", null, 95.466, 0.023638),
      run("calib-bf16_vs_q8cpu-20261207", null, 95.208, 0.024862),
      run("calib-q8cuda3070_vs_q8cpu-20261207", null, 95.858, 0.020868),
      run("calib-q8cpu_faoff_vs_q8cpu-20261207", null, 96.115, 0.016584),
    ];
    const snap = normalizeRawGatewayStatus({}, { source: "d1-snapshot", receivedAtMs: 1_796_600_000_000 });
    const frontier = deriveQualityFrontier(snap, runs);
    const byId = new Map(frontier.map((p) => [p.id, p]));
    expect(byId.get("bf16")).toMatchObject({ kld: 0.024862, isReference: true });
    expect(byId.get("dp-q6q8-29g")).toMatchObject({ kld: 0.023638, sameTopP: 95.466 });
    expect(frontier.some((p) => /q8cuda|faoff|satv2/i.test(`${p.id} ${p.label}`))).toBe(false);
    expect(meetsQualityBar(byId.get("dp-q6q8-29g")!)).toBe(true);
  });
});
