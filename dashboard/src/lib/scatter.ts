import {
  formatMilestoneBase,
} from "./format.ts";
import { parseIsoOrNullMs } from "./coerce.ts";
import { mergeTurnSamples } from "./percentiles.ts";
import type {
  BenchmarkRun,
  ChatTimingRun,
  HistoryPoint,
  InferenceEvent,
} from "./schema";

export interface PromptPrefillScatterPoint {
  id: string;
  milestone: string;
  group: string;
  model: string;
  load: "cold" | "warm" | "unknown";
  sourceRef: string;
  promptTokens: number;
  totalPromptTokens: number | null;
  prefillS: number;
  prefillTps: number;
  tsMs: number | null;
  isOutlier: boolean;
}

export function extractPromptPrefillScatter(
  inferenceEvents: readonly InferenceEvent[] = [],
  chatTimings: readonly ChatTimingRun[] = [],
): PromptPrefillScatterPoint[] {
  const turns = mergeTurnSamples(inferenceEvents, chatTimings);
  const out: PromptPrefillScatterPoint[] = [];

  for (const t of turns) {
    const tokens = t.newPromptTokens ?? t.promptTokens;
    if (tokens === null || tokens <= 0 || t.prefillS === null || t.prefillS <= 0) continue;
    const prefillTps =
      t.prefillTps !== null && t.prefillTps > 0
        ? t.prefillTps
        : Math.round((tokens / t.prefillS) * 10) / 10;

    const group =
      t.load === "cold"
        ? `${t.milestone} (cold)`
        : t.load === "warm"
          ? `${t.milestone} (warm)`
          : t.milestone;

    out.push({
      id: t.canonicalKey,
      milestone: t.milestone,
      group,
      model: t.model,
      load: t.load,
      sourceRef: t.sourceRef,
      promptTokens: Math.round(tokens),
      totalPromptTokens: t.promptTokens !== null ? Math.round(t.promptTokens) : null,
      prefillS: Math.round(t.prefillS * 100) / 100,
      prefillTps: Math.round(prefillTps * 10) / 10,
      tsMs: t.tsMs,
      isOutlier: t.isOutlier,
    });
  }

  return out;
}

export interface AcceptDecodeScatterPoint {
  id: string;
  milestone: string;
  group: string;
  model: string;
  spec: string;
  bin: string;
  label: string;
  sourceRef: string;
  acceptPct: number;
  decodeTps: number;
  vramMib: number | null;
  ctx: number | null;
  tsMs: number | null;
}

function classifySpecGroup(run: { model: string | null; label: string; spec: string | null; bin: string | null }): string {
  const hay = `${run.model ?? ""} ${run.label} ${run.spec ?? ""} ${run.bin ?? ""}`.toLowerCase();
  if (hay.includes("poly") || hay.includes("jonslatest") || hay.includes("qwen4-09") || hay.includes("qwen4-10")) {
    return "PolyStrata + MTP";
  }
  if (hay.includes("suffix") || hay.includes("sfx")) {
    return "Suffix + DFlash2";
  }
  if (hay.includes("dflash")) {
    return "DFlash2";
  }
  return "MTP / Speculative";
}

export function extractAcceptDecodeScatter(
  runs: readonly BenchmarkRun[] = [],
  inferenceEvents: readonly InferenceEvent[] = [],
): AcceptDecodeScatterPoint[] {
  const out: AcceptDecodeScatterPoint[] = [];

  for (const r of runs) {
    if (r.accept === null || r.accept <= 0 || r.tps === null || r.tps <= 0) continue;
    const milestone = formatMilestoneBase({
      model: r.model,
      label: r.label,
      bin: r.bin,
      spec: r.spec,
      sourceRef: r.sourceRef,
    });
    out.push({
      id: `bench-${r.n}-${r.label}`,
      milestone,
      group: classifySpecGroup(r),
      model: r.model ?? "unknown",
      spec: r.spec ?? (milestone.includes("Poly") ? "blk.40 MTP" : "speculative"),
      bin: r.bin ?? (milestone.includes("Poly") ? "polystrata" : "llama.cpp"),
      label: r.label,
      sourceRef: r.sourceRef ?? `bench/results.jsonl#L${r.n + 1}`,
      acceptPct: Math.round(r.accept * 10) / 10,
      decodeTps: Math.round(r.tps * 10) / 10,
      vramMib: r.vram,
      ctx: r.ctx,
      tsMs: parseIsoOrNullMs(r.ts),
    });
  }

  for (const e of inferenceEvents) {
    if (
      e.mtpDrafted === null ||
      e.mtpDrafted <= 0 ||
      e.mtpAccepted === null ||
      e.decodeTps === null ||
      e.decodeTps <= 0
    ) {
      continue;
    }
    const acceptPct = Math.round((e.mtpAccepted / e.mtpDrafted) * 1000) / 10;
    const milestone = formatMilestoneBase({ model: e.modelId, sourceRef: e.id });
    out.push({
      id: `inf-${e.id}`,
      milestone,
      group: "Live Gateway MTP",
      model: e.modelId,
      spec: `MTP (${e.mtpAccepted}/${e.mtpDrafted})`,
      bin: "polystrata",
      label: `${e.modelId} (${e.source})`,
      sourceRef: e.id,
      acceptPct,
      decodeTps: Math.round(e.decodeTps * 10) / 10,
      vramMib: null,
      ctx: e.promptTokens,
      tsMs: e.tsMs,
    });
  }

  return out;
}

export interface HardwareDecodeScatterPoint {
  id: string;
  milestone: string;
  group: string;
  sourceRef: string;
  label: string;
  decodeTps: number;
  gpuTempC: number | null;
  vramMib: number | null;
  gpuUtilPct: number | null;
  gpuPowerW: number | null;
  tsMs: number | null;
  sourceKind: "bench" | "live-matched" | "snapshot";
}

function classifyHardwareBenchGroup(r: BenchmarkRun, milestone: string): string {
  const binLow = (r.bin ?? "").toLowerCase();
  if (binLow.includes("poly") || milestone.includes("Poly")) return "PolyStrata";
  if (binLow.includes("ctx256") || binLow.includes("uva") || binLow.includes("suffix")) return "256K / UvaKV";
  if (binLow.includes("custom")) return "llama-custom (IQ2)";
  return "llama.cpp (IQ4)";
}

export function extractHardwareDecodeScatter(opts: {
  runs?: readonly BenchmarkRun[];
  history?: readonly HistoryPoint[];
  inferenceEvents?: readonly InferenceEvent[];
  chatTimings?: readonly ChatTimingRun[];
  matchWindowMs?: number;
}): {
  tempPoints: HardwareDecodeScatterPoint[];
  vramPoints: HardwareDecodeScatterPoint[];
} {
  const runs = opts.runs ?? [];
  const history = opts.history ?? [];
  const turns = mergeTurnSamples(opts.inferenceEvents ?? [], opts.chatTimings ?? []);
  const matchWindowMs = opts.matchWindowMs ?? 300_000;

  const vramPoints: HardwareDecodeScatterPoint[] = [];
  const tempPoints: HardwareDecodeScatterPoint[] = [];

  for (const r of runs) {
    if (r.vram === null || r.vram <= 0 || r.tps === null || r.tps <= 0) continue;
    const milestone = formatMilestoneBase({
      model: r.model,
      label: r.label,
      bin: r.bin,
      spec: r.spec,
      sourceRef: r.sourceRef,
    });
    vramPoints.push({
      id: `vram-bench-${r.n}`,
      milestone,
      group: classifyHardwareBenchGroup(r, milestone),
      sourceRef: r.sourceRef ?? `bench/results.jsonl#L${r.n + 1}`,
      label: r.label,
      decodeTps: Math.round(r.tps * 10) / 10,
      gpuTempC: null,
      vramMib: Math.round(r.vram),
      gpuUtilPct: null,
      gpuPowerW: null,
      tsMs: parseIsoOrNullMs(r.ts),
      sourceKind: "bench",
    });
  }

  const historyWithTemp = history.filter((h) => h.gpuTempC !== null);
  if (historyWithTemp.length > 0) {
    for (const t of turns) {
      if (t.tsMs === null || t.decodeTps === null || t.decodeTps <= 0) continue;
      let nearest: HistoryPoint | null = null;
      let bestDist = matchWindowMs + 1;
      for (const h of historyWithTemp) {
        const dist = Math.abs(h.ts - t.tsMs);
        if (dist < bestDist) {
          bestDist = dist;
          nearest = h;
        }
      }
      if (nearest && nearest.gpuTempC !== null) {
        tempPoints.push({
          id: `temp-turn-${t.canonicalKey}`,
          milestone: t.milestone,
          group: `${t.milestone} (turn)`,
          sourceRef: t.sourceRef,
          label: `${t.model} (${t.load})`,
          decodeTps: Math.round(t.decodeTps * 10) / 10,
          gpuTempC: Math.round(nearest.gpuTempC * 10) / 10,
          vramMib: nearest.gpuVramMib !== null ? Math.round(nearest.gpuVramMib) : null,
          gpuUtilPct: nearest.gpuUtil,
          gpuPowerW: nearest.gpuPowerW,
          tsMs: t.tsMs,
          sourceKind: "live-matched",
        });
      }
    }
  }

  for (const h of history) {
    if (h.latestDecodeTps === null || h.latestDecodeTps <= 0) continue;
    const isActive = (h.gpuUtil ?? 0) >= 20;
    if (h.gpuTempC !== null && h.gpuTempC > 0) {
      tempPoints.push({
        id: `temp-snap-${h.ts}`,
        milestone: isActive ? "GPU Active" : "GPU Standby",
        group: isActive ? "D1 Active (≥20% util)" : "D1 Standby (<20% util)",
        sourceRef: new Date(h.ts).toISOString(),
        label: `D1 telemetry snapshot (${h.gpuUtil !== null ? `${Math.round(h.gpuUtil)}% GPU` : "idle"})`,
        decodeTps: Math.round(h.latestDecodeTps * 10) / 10,
        gpuTempC: Math.round(h.gpuTempC * 10) / 10,
        vramMib: h.gpuVramMib !== null ? Math.round(h.gpuVramMib) : null,
        gpuUtilPct: h.gpuUtil,
        gpuPowerW: h.gpuPowerW,
        tsMs: h.ts,
        sourceKind: "snapshot",
      });
    }
    if (h.gpuVramMib !== null && h.gpuVramMib > 0 && isActive) {
      vramPoints.push({
        id: `vram-snap-${h.ts}`,
        milestone: "IQ4-Poly (live)",
        group: "Live D1 Active",
        sourceRef: new Date(h.ts).toISOString(),
        label: `D1 live active (${h.gpuUtil !== null ? `${Math.round(h.gpuUtil)}% GPU` : ""})`,
        decodeTps: Math.round(h.latestDecodeTps * 10) / 10,
        gpuTempC: h.gpuTempC,
        vramMib: Math.round(h.gpuVramMib),
        gpuUtilPct: h.gpuUtil,
        gpuPowerW: h.gpuPowerW,
        tsMs: h.ts,
        sourceKind: "snapshot",
      });
    }
  }

  return { tempPoints, vramPoints };
}
