import {
  formatMilestoneBase,
} from "./format.ts";
import { parseIsoOrNullMs, TIME_RANGE_MS } from "./coerce.ts";
import { isDegradedColdChatRun } from "./quality.ts";
import type {
  BenchmarkRun,
  ChatTimingRun,
  InferenceEvent,
  TimeRange,
} from "./schema";

export interface PercentileSummary {
  n: number;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  min: number | null;
  max: number | null;
}

function linearPercentile(sortedAsc: readonly number[], p: number): number {
  const len = sortedAsc.length;
  if (len === 1) return sortedAsc[0] ?? 0;
  const clamped = Math.min(Math.max(p, 0), 100);
  const rank = (clamped / 100) * (len - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const loVal = sortedAsc[lo] ?? 0;
  const hiVal = sortedAsc[hi] ?? loVal;
  if (lo === hi) return loVal;
  return loVal + (rank - lo) * (hiVal - loVal);
}

/**
 * Compute linear-interpolated p50 / p95 / p99 percentiles along with sample count `n`
 * and min/max. Ignores null, undefined, and non-finite numbers.
 */
export function computePercentiles(values: ReadonlyArray<number | null | undefined>): PercentileSummary {
  const clean: number[] = [];
  for (const v of values) {
    if (typeof v === "number" && Number.isFinite(v)) {
      clean.push(v);
    }
  }
  const n = clean.length;
  if (n === 0) {
    return { n: 0, p50: null, p95: null, p99: null, min: null, max: null };
  }
  clean.sort((a, b) => a - b);
  return {
    n,
    p50: linearPercentile(clean, 50),
    p95: linearPercentile(clean, 95),
    p99: linearPercentile(clean, 99),
    min: clean[0] ?? null,
    max: clean[n - 1] ?? null,
  };
}

export type PercentileScope = "all" | "cold" | "warm" | "bench";

export interface UnifiedTurnSample {
  canonicalKey: string;
  sourceRef: string;
  model: string;
  milestone: string;
  load: "cold" | "warm" | "unknown";
  tsMs: number | null;
  loadS: number | null;
  prefillS: number | null;
  prefillTps: number | null;
  firstReasoningS: number | null;
  firstToolS: number | null;
  wallS: number | null;
  decodeTps: number | null;
  promptTokens: number | null;
  newPromptTokens: number | null;
  genTokens: number | null;
  mtpAccepted: number | null;
  mtpDrafted: number | null;
  isOutlier: boolean;
  retryCount: number;
  retryWaitS: number;
  userPerceivedTtftS: number | null;
  userPerceivedWallS: number | null;
}

export interface ReconstructedRetryChain {
  tsMs: number;
  completedTsMs: number;
  completedEventId: string;
  modelId: string;
  retryCount: number;
  retryWaitMs: number;
  engineTtftMs: number | null;
  userPerceivedTtftMs: number | null;
  engineWallMs: number | null;
  userPerceivedWallMs: number | null;
  failedEventIds: string[];
  statuses: string[];
  lastError: string | null;
  explicit: boolean;
}

export interface InferenceReliabilityReport {
  totalAttempts: number;
  completedCount: number;
  failedCount: number;
  successRatePct: number | null;
  retriedTurns: number;
  totalRetryWaitMs: number;
  failures1h: number;
  failures24h: number;
  failuresAll: number;
  statusCounts: Record<string, number>;
  retryChains: ReconstructedRetryChain[];
  retryByEventId: Record<string, ReconstructedRetryChain>;
  recentFailures: InferenceEvent[];
}

export function isFailedInferenceEvent(e: Pick<InferenceEvent, "status">): boolean {
  return (e.status || "completed").trim().toLowerCase() !== "completed";
}

function eventStartMs(e: Pick<InferenceEvent, "tsMs" | "wallMs">): number {
  if (e.wallMs !== null && Number.isFinite(e.wallMs) && e.wallMs > 0) {
    return Math.max(0, Math.round(e.tsMs - e.wallMs));
  }
  return e.tsMs;
}

function deriveEngineTtftMs(e: InferenceEvent): number | null {
  if (e.firstReasoningMs !== null && Number.isFinite(e.firstReasoningMs)) return e.firstReasoningMs;
  if (e.firstToolMs !== null && Number.isFinite(e.firstToolMs)) return e.firstToolMs;
  if (e.loadMs !== null || e.prefillMs !== null) {
    return (e.loadMs ?? 0) + (e.prefillMs ?? 0);
  }
  return null;
}

/**
 * Compute honest reliability metrics and automatically reconstruct client retry chains
 * (e.g. 4x HTTP 503 `guard_refused` preceding a completed request on the same model within 45s).
 * Prefers explicit gateway fields (`retryCount`, `retryWaitMs`, `userPerceivedFirstReasoningMs`,
 * `userPerceivedWallMs`) when present.
 */
export function analyzeInferenceReliability(
  events: readonly InferenceEvent[] = [],
  opts?: { retryWindowMs?: number; nowMs?: number; allEventsForWindows?: readonly InferenceEvent[] },
): InferenceReliabilityReport {
  const retryWindowMs = opts?.retryWindowMs ?? 45_000;
  const sorted = [...events].sort((a, b) => a.tsMs - b.tsMs);
  const nowMs = opts?.nowMs ?? Date.now();

  let completedCount = 0;
  let failedCount = 0;
  const statusCounts: Record<string, number> = {};
  const recentFailures: InferenceEvent[] = [];
  const pendingByModel = new Map<string, InferenceEvent[]>();
  const retryChains: ReconstructedRetryChain[] = [];
  const retryByEventId: Record<string, ReconstructedRetryChain> = {};

  for (const ev of sorted) {
    const statusKey = (ev.status || "unknown").trim();
    statusCounts[statusKey] = (statusCounts[statusKey] ?? 0) + 1;

    if (isFailedInferenceEvent(ev)) {
      failedCount += 1;
      recentFailures.push(ev);
      const prevList = pendingByModel.get(ev.modelId) ?? [];
      const prev = prevList[prevList.length - 1];
      if (prev && eventStartMs(ev) - prev.tsMs <= retryWindowMs) {
        prevList.push(ev);
      } else {
        pendingByModel.set(ev.modelId, [ev]);
      }
      continue;
    }

    completedCount += 1;
    const engineTtftMs = deriveEngineTtftMs(ev);
    const pending = pendingByModel.get(ev.modelId) ?? [];
    const lastPending = pending[pending.length - 1];
    const startMs = eventStartMs(ev);
    const gapFromLastFailMs = lastPending !== undefined ? startMs - lastPending.tsMs : Number.POSITIVE_INFINITY;
    // Only link failures that finished before (or within 500ms jitter of) this request starting,
    // so an overlapping concurrent chat failing mid-turn is never miscounted as a retry of a parallel turn.
    const hasPendingChain =
      pending.length > 0 &&
      lastPending !== undefined &&
      gapFromLastFailMs >= -500 &&
      gapFromLastFailMs <= retryWindowMs &&
      ev.tsMs >= lastPending.tsMs;

    const explicitRetryCount = ev.retryCount !== undefined && ev.retryCount !== null && ev.retryCount > 0 ? ev.retryCount : null;
    const explicitRetryWaitMs = ev.retryWaitMs !== undefined && ev.retryWaitMs !== null && ev.retryWaitMs > 0 ? ev.retryWaitMs : null;

    if (explicitRetryCount !== null || explicitRetryWaitMs !== null || hasPendingChain) {
      const firstFail = hasPendingChain ? pending[0] : undefined;
      const firstFailStartMs = firstFail ? eventStartMs(firstFail) : startMs;
      const inferredWaitMs = hasPendingChain ? Math.max(0, startMs - firstFailStartMs) : 0;
      const retryCount = explicitRetryCount ?? (hasPendingChain ? pending.length : 1);
      const retryWaitMs = explicitRetryWaitMs ?? inferredWaitMs;

      const userPerceivedTtftMs =
        ev.userPerceivedFirstReasoningMs !== undefined && ev.userPerceivedFirstReasoningMs !== null
          ? ev.userPerceivedFirstReasoningMs
          : engineTtftMs !== null
            ? Math.round(engineTtftMs + retryWaitMs)
            : null;
      const userPerceivedWallMs =
        ev.userPerceivedWallMs !== undefined && ev.userPerceivedWallMs !== null
          ? ev.userPerceivedWallMs
          : ev.wallMs !== null
            ? Math.round(ev.wallMs + retryWaitMs)
            : null;

      const chain: ReconstructedRetryChain = {
        tsMs: firstFail ? firstFailStartMs : Math.max(0, startMs - retryWaitMs),
        completedTsMs: ev.tsMs,
        completedEventId: ev.id,
        modelId: ev.modelId,
        retryCount,
        retryWaitMs,
        engineTtftMs,
        userPerceivedTtftMs,
        engineWallMs: ev.wallMs,
        userPerceivedWallMs,
        failedEventIds: hasPendingChain ? pending.map((f) => f.id) : [],
        statuses: hasPendingChain ? [...new Set(pending.map((f) => f.status))] : ["retry"],
        lastError: hasPendingChain
          ? ([...pending].reverse().find((f) => f.error)?.error ?? null)
          : ev.error,
        explicit: explicitRetryCount !== null || explicitRetryWaitMs !== null,
      };
      retryChains.push(chain);
      retryByEventId[ev.id] = chain;
    }

    pendingByModel.delete(ev.modelId);
  }

  const windowSource = opts?.allEventsForWindows ?? sorted;
  let failures1h = 0;
  let failures24h = 0;
  let failuresAll = 0;
  for (const ev of windowSource) {
    if (!isFailedInferenceEvent(ev)) continue;
    failuresAll += 1;
    if (ev.tsMs >= nowMs - 3_600_000) failures1h += 1;
    if (ev.tsMs >= nowMs - 24 * 3_600_000) failures24h += 1;
  }

  const totalAttempts = completedCount + failedCount;
  const successRatePct = totalAttempts > 0 ? Math.round((completedCount / totalAttempts) * 1000) / 10 : null;
  const totalRetryWaitMs = retryChains.reduce((sum, c) => sum + c.retryWaitMs, 0);

  return {
    totalAttempts,
    completedCount,
    failedCount,
    successRatePct,
    retriedTurns: retryChains.length,
    totalRetryWaitMs,
    failures1h,
    failures24h,
    failuresAll,
    statusCounts,
    retryChains: [...retryChains].sort((a, b) => b.completedTsMs - a.completedTsMs),
    retryByEventId,
    recentFailures: [...recentFailures].sort((a, b) => b.tsMs - a.tsMs),
  };
}

function canonicalTurnKey(refOrId: string): string {
  const m = /(?:results\.jsonl#L|results-L)(\d+)$/i.exec(refOrId.trim());
  if (m?.[1]) return `results-L${m[1]}`;
  return refOrId.trim();
}

function inferLoadKind(source: string | null | undefined, loadMs: number | null): "cold" | "warm" | "unknown" {
  const low = (source ?? "").toLowerCase();
  if (low.includes("cold")) return "cold";
  if (low.includes("warm")) return "warm";
  if (loadMs !== null) return loadMs >= 1000 ? "cold" : "warm";
  return "unknown";
}

function isOutlierTurn(sample: {
  load: "cold" | "warm" | "unknown";
  prefillTps: number | null;
  prefillS: number | null;
  firstToolS: number | null;
  newPromptTokens: number | null;
}): boolean {
  return isDegradedColdChatRun({
    load: sample.load,
    prefillTps: sample.prefillTps,
    prefillS: sample.prefillS,
    firstAnswerOrToolS: sample.firstToolS,
    newPromptTokens: sample.newPromptTokens,
  });
}

/**
 * Merge live D1 `InferenceEvent[]` and `ChatTimingRun[]` into one deduplicated series.
 * Backfilled `results-L426` and `bench/results.jsonl#L426` collapse into a single turn
 * while preserving `newPromptTokens` from chat timings and `mtpAccepted/mtpDrafted` from D1.
 */
export function mergeTurnSamples(
  inferenceEvents: readonly InferenceEvent[] = [],
  chatTimings: readonly ChatTimingRun[] = [],
): UnifiedTurnSample[] {
  const byKey = new Map<string, UnifiedTurnSample>();
  const reliability = analyzeInferenceReliability(inferenceEvents);

  for (const c of chatTimings) {
    const key = canonicalTurnKey(c.sourceRef);
    const load: "cold" | "warm" | "unknown" =
      c.load === "cold" ? "cold" : c.load === "warm" ? "warm" : "unknown";
    const engineTtftS = c.firstReasoningS;
    const sample: UnifiedTurnSample = {
      canonicalKey: key,
      sourceRef: c.sourceRef,
      model: c.model,
      milestone: formatMilestoneBase({ model: c.model, load: c.load, sourceRef: c.sourceRef }),
      load,
      tsMs: c.atMs,
      loadS: c.readyS,
      prefillS: c.prefillS,
      prefillTps: c.prefillTps,
      firstReasoningS: c.firstReasoningS,
      firstToolS: c.firstAnswerOrToolS,
      wallS: c.wallS,
      decodeTps: c.decodeTps,
      promptTokens: c.promptTokens,
      newPromptTokens: c.newPromptTokens,
      genTokens: c.completionTokens,
      mtpAccepted: null,
      mtpDrafted: null,
      isOutlier: isDegradedColdChatRun(c),
      retryCount: 0,
      retryWaitS: 0,
      userPerceivedTtftS: engineTtftS,
      userPerceivedWallS: c.wallS,
    };
    byKey.set(key, sample);
  }

  for (const e of inferenceEvents) {
    if (isFailedInferenceEvent(e)) continue;
    const key = canonicalTurnKey(e.id);
    const existing = byKey.get(key);
    const load = existing?.load ?? inferLoadKind(e.source, e.loadMs);
    const loadS = e.loadMs !== null ? e.loadMs / 1000 : existing?.loadS ?? null;
    const prefillS = e.prefillMs !== null ? e.prefillMs / 1000 : existing?.prefillS ?? null;
    const firstReasoningS = e.firstReasoningMs !== null ? e.firstReasoningMs / 1000 : existing?.firstReasoningS ?? null;
    const firstToolS = e.firstToolMs !== null ? e.firstToolMs / 1000 : existing?.firstToolS ?? null;
    const wallS = e.wallMs !== null ? e.wallMs / 1000 : existing?.wallS ?? null;
    const newPromptTokens = existing?.newPromptTokens ?? null;
    const prefillTps =
      e.prefillTps ??
      existing?.prefillTps ??
      (prefillS !== null && prefillS > 0 && (newPromptTokens ?? e.promptTokens)
        ? Math.round((((newPromptTokens ?? e.promptTokens) as number) / prefillS) * 10) / 10
        : null);

    const retryChain = reliability.retryByEventId[e.id];
    const retryCount = retryChain?.retryCount ?? 0;
    const retryWaitS = retryChain ? Math.round((retryChain.retryWaitMs / 1000) * 100) / 100 : 0;
    // Match the exact same sample set as firstReasoningS so userPerceivedTtftS >= firstReasoningS monotonically
    const userPerceivedTtftS =
      firstReasoningS !== null
        ? retryChain?.userPerceivedTtftMs !== null && retryChain?.userPerceivedTtftMs !== undefined
          ? Math.round((retryChain.userPerceivedTtftMs / 1000) * 100) / 100
          : Math.round((firstReasoningS + retryWaitS) * 100) / 100
        : null;
    const userPerceivedWallS =
      wallS !== null
        ? retryChain?.userPerceivedWallMs !== null && retryChain?.userPerceivedWallMs !== undefined
          ? Math.round((retryChain.userPerceivedWallMs / 1000) * 100) / 100
          : Math.round((wallS + retryWaitS) * 100) / 100
        : null;

    const merged: UnifiedTurnSample = {
      canonicalKey: key,
      sourceRef: existing?.sourceRef ?? e.id,
      model: e.modelId || existing?.model || "unknown",
      milestone: formatMilestoneBase({ model: e.modelId || existing?.model, load, sourceRef: e.id }),
      load,
      tsMs: e.tsMs || existing?.tsMs || null,
      loadS,
      prefillS,
      prefillTps,
      firstReasoningS,
      firstToolS,
      wallS,
      decodeTps: e.decodeTps ?? existing?.decodeTps ?? null,
      promptTokens: e.promptTokens ?? existing?.promptTokens ?? null,
      newPromptTokens,
      genTokens: e.genTokens ?? existing?.genTokens ?? null,
      mtpAccepted: e.mtpAccepted ?? existing?.mtpAccepted ?? null,
      mtpDrafted: e.mtpDrafted ?? existing?.mtpDrafted ?? null,
      isOutlier: isOutlierTurn({ load, prefillTps, prefillS, firstToolS, newPromptTokens }),
      retryCount,
      retryWaitS,
      userPerceivedTtftS,
      userPerceivedWallS,
    };
    byKey.set(key, merged);
  }

  return [...byKey.values()].sort((a, b) => (a.tsMs ?? 0) - (b.tsMs ?? 0));
}

function matchesTimeWindow(tsMs: number | null, range: TimeRange, nowMs: number): boolean {
  if (range === "all") return true;
  if (tsMs === null || !Number.isFinite(tsMs)) return false;
  return tsMs >= nowMs - TIME_RANGE_MS[range];
}

export interface TelemetryPercentileReport {
  sampleCount: number;
  turnCount: number;
  benchCount: number;
  availableModels: string[];
  loadS: PercentileSummary;
  prefillS: PercentileSummary;
  prefillTps: PercentileSummary;
  firstReasoningS: PercentileSummary;
  firstToolS: PercentileSummary;
  wallS: PercentileSummary;
  decodeTps: PercentileSummary;
  userPerceivedTtftS: PercentileSummary;
  userPerceivedWallS: PercentileSummary;
  reliability: {
    totalAttempts: number;
    completedCount: number;
    failedCount: number;
    successRatePct: number | null;
    retriedTurns: number;
    totalRetryWaitS: number;
    statusCounts: Record<string, number>;
  };
}

export function computeTelemetryPercentiles(opts: {
  inferenceEvents?: readonly InferenceEvent[];
  chatTimings?: readonly ChatTimingRun[];
  runs?: readonly BenchmarkRun[];
  range?: TimeRange;
  modelFilter?: string;
  scope?: PercentileScope;
  nowMs?: number;
}): TelemetryPercentileReport {
  const range = opts.range ?? "all";
  const scope = opts.scope ?? "all";
  const modelFilter = (opts.modelFilter ?? "all").trim();
  const nowMs = opts.nowMs ?? Date.now();

  const allInferenceEvents = opts.inferenceEvents ?? [];
  const allTurns = mergeTurnSamples(allInferenceEvents, opts.chatTimings ?? []);
  const allRuns = opts.runs ?? [];

  const modelSet = new Set<string>();
  for (const t of allTurns) {
    if (t.model) modelSet.add(t.model);
  }
  for (const e of allInferenceEvents) {
    if (e.modelId) modelSet.add(e.modelId);
  }
  for (const r of allRuns) {
    if (r.model) modelSet.add(formatMilestoneBase({ model: r.model, label: r.label, bin: r.bin, spec: r.spec }));
  }

  const matchesModel = (model: string | null | undefined, milestone: string): boolean => {
    if (!modelFilter || modelFilter === "all") return true;
    const low = modelFilter.toLowerCase();
    return (model ?? "").toLowerCase() === low || milestone.toLowerCase() === low;
  };

  const filteredTurns =
    scope === "bench"
      ? []
      : allTurns.filter((t) => {
          if (!matchesTimeWindow(t.tsMs, range, nowMs)) return false;
          if (scope === "cold" && t.load !== "cold") return false;
          if (scope === "warm" && t.load !== "warm") return false;
          return matchesModel(t.model, t.milestone);
        });

  const filteredFailedEvents =
    scope === "bench"
      ? []
      : allInferenceEvents.filter((e) => {
          if (!isFailedInferenceEvent(e)) return false;
          if (!matchesTimeWindow(e.tsMs, range, nowMs)) return false;
          const milestone = formatMilestoneBase({ model: e.modelId, sourceRef: e.id });
          return matchesModel(e.modelId, milestone);
        });

  const filteredRuns =
    scope === "cold" || scope === "warm"
      ? []
      : allRuns.filter((r) => {
          const tsMs = parseIsoOrNullMs(r.ts);
          if (range !== "all" && !matchesTimeWindow(tsMs, range, nowMs)) return false;
          const milestone = formatMilestoneBase({ model: r.model, label: r.label, bin: r.bin, spec: r.spec });
          return matchesModel(r.model, milestone);
        });

  const includeBench = scope === "bench";

  // In "all" turn scope, report cold load latency only so warm turns (0.00-0.39s) do not skew cold startup stats.
  const loadValues: Array<number | null> = includeBench
    ? filteredRuns.map((r) => (r.loadS !== null && r.loadS > 0 ? r.loadS : null))
    : filteredTurns.map((t) => {
        if (t.loadS === null) return null;
        if (scope === "all" && t.load === "warm") return null;
        return t.loadS;
      });

  const prefillSValues: Array<number | null> = includeBench
    ? filteredRuns.map((r) => (r.prefillMs !== null && r.prefillMs !== undefined && r.prefillMs > 0 ? r.prefillMs / 1000 : null))
    : filteredTurns.map((t) => (t.prefillS !== null && t.prefillS > 0 ? t.prefillS : null));

  const prefillTpsValues: Array<number | null> = includeBench
    ? filteredRuns.map((r) => (r.prefill !== null && r.prefill > 0 ? r.prefill : null))
    : filteredTurns.map((t) => (t.prefillTps !== null && t.prefillTps > 0 ? t.prefillTps : null));

  const firstReasoningValues: Array<number | null> = includeBench
    ? []
    : filteredTurns.map((t) => (t.firstReasoningS !== null && t.firstReasoningS > 0 ? t.firstReasoningS : null));

  const firstToolValues: Array<number | null> = includeBench
    ? filteredRuns.map((r) => (r.firstAnswerS !== null && r.firstAnswerS !== undefined && r.firstAnswerS > 0 ? r.firstAnswerS : null))
    : filteredTurns.map((t) => (t.firstToolS !== null && t.firstToolS > 0 ? t.firstToolS : null));

  const wallValues: Array<number | null> = includeBench
    ? []
    : filteredTurns.map((t) => (t.wallS !== null && t.wallS > 0 ? t.wallS : null));

  const decodeValues: Array<number | null> = includeBench
    ? filteredRuns.map((r) => (r.tps !== null && r.tps > 0 ? r.tps : null))
    : filteredTurns.map((t) => (t.decodeTps !== null && t.decodeTps > 0 ? t.decodeTps : null));

  const userPerceivedTtftValues: Array<number | null> = includeBench
    ? []
    : filteredTurns.map((t) => (t.userPerceivedTtftS !== null && t.userPerceivedTtftS > 0 ? t.userPerceivedTtftS : null));

  const userPerceivedWallValues: Array<number | null> = includeBench
    ? []
    : filteredTurns.map((t) => (t.userPerceivedWallS !== null && t.userPerceivedWallS > 0 ? t.userPerceivedWallS : null));

  const statusCounts: Record<string, number> = {};
  if (filteredTurns.length > 0) statusCounts["completed"] = filteredTurns.length;
  for (const f of filteredFailedEvents) {
    const key = (f.status || "error").trim();
    statusCounts[key] = (statusCounts[key] ?? 0) + 1;
  }
  const completedCount = filteredTurns.length;
  const failedCount = filteredFailedEvents.length;
  const totalAttempts = completedCount + failedCount;
  const retriedTurns = filteredTurns.filter((t) => t.retryCount > 0).length;
  const totalRetryWaitS = Math.round(filteredTurns.reduce((sum, t) => sum + t.retryWaitS, 0) * 100) / 100;

  return {
    sampleCount: includeBench ? filteredRuns.length : filteredTurns.length,
    turnCount: filteredTurns.length,
    benchCount: filteredRuns.length,
    availableModels: [...modelSet].sort((a, b) => a.localeCompare(b)),
    loadS: computePercentiles(loadValues),
    prefillS: computePercentiles(prefillSValues),
    prefillTps: computePercentiles(prefillTpsValues),
    firstReasoningS: computePercentiles(firstReasoningValues),
    firstToolS: computePercentiles(firstToolValues),
    wallS: computePercentiles(wallValues),
    decodeTps: computePercentiles(decodeValues),
    userPerceivedTtftS: computePercentiles(userPerceivedTtftValues),
    userPerceivedWallS: computePercentiles(userPerceivedWallValues),
    reliability: {
      totalAttempts,
      completedCount,
      failedCount,
      successRatePct: totalAttempts > 0 ? Math.round((completedCount / totalAttempts) * 1000) / 10 : null,
      retriedTurns,
      totalRetryWaitS,
      statusCounts,
    },
  };
}
