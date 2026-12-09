import { useMemo, useState } from "react";
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  formatAgeMs,
  formatCompactTokens,
  formatDetroitFull,
  formatDetroitTimeSec,
  formatInt,
  formatNum,
} from "@/lib/format";
import { analyzeInferenceReliability, computePercentiles, isFailedInferenceEvent } from "@/lib/percentiles";
import { formatConcurrencyHeadline, resolveConcurrencyView } from "@/lib/snapshot";
import { useInferenceEvents } from "@/lib/query";
import type {
  ChatTimingRun,
  ConcurrencyState,
  InFlightInference,
  InferenceEvent,
  TimeRange,
} from "@/lib/schema";
import {
  AXIS_TICK_STYLE,
  CHART_COLORS,
  TimeRangeSelector,
  filterByTimeRange,
  formatRangeTime,
} from "./chartTheme";

interface Props {
  inFlight: readonly InFlightInference[];
  concurrency?: ConcurrencyState | null;
  vramUsedMib?: number | null;
  hasRunningEngine?: boolean;
  lastInference: InferenceEvent | null;
  fallbackChatTimings: readonly ChatTimingRun[];
  allInferenceEvents?: readonly InferenceEvent[];
  nowMs: number;
}

type InferenceView = "decode" | "latency" | "tokens";

interface InferenceDatum {
  key: string;
  tLabel: string;
  tsMs: number;
  modelId: string;
  source: string;
  loadLabel: string;
  status: string;
  isFailed: boolean;
  decodeTps: number | null;
  prefillTps: number | null;
  prefillS: number | null;
  ttftS: number | null;
  userPerceivedTtftS: number | null;
  firstReasoningS: number | null;
  firstToolS: number | null;
  wallS: number | null;
  userPerceivedWallS: number | null;
  // Capped plot series for legible latency chart (exact values always shown in tooltip)
  plotTtftS: number | null;
  plotUserTtftS: number | null;
  plotWallS: number | null;
  isLatencyOutlier: boolean;
  retryCount: number;
  retryWaitS: number;
  promptTokens: number | null;
  genTokens: number | null;
  mtpAcceptPct: number | null;
  mtpAccepted: number | null;
  mtpDrafted: number | null;
  error: string | null;
  errorMarkerDecode: number | null;
  errorMarkerLatency: number | null;
  errorMarkerTok: number | null;
}

function chatTimingToFallbackEvent(c: ChatTimingRun): InferenceEvent {
  return {
    id: c.sourceRef,
    tsMs: c.atMs ?? Date.now(),
    modelId: c.model,
    source: `gateway-${c.load}`,
    status: "completed",
    promptTokens: c.promptTokens ?? c.newPromptTokens,
    genTokens: c.completionTokens,
    loadMs: c.readyS !== null ? Math.round(c.readyS * 1000) : null,
    prefillMs: c.prefillS !== null ? Math.round(c.prefillS * 1000) : null,
    firstReasoningMs: c.firstReasoningS !== null ? Math.round(c.firstReasoningS * 1000) : null,
    firstToolMs: c.firstAnswerOrToolS !== null ? Math.round(c.firstAnswerOrToolS * 1000) : null,
    decodeMs: null,
    decodeTps: c.decodeTps,
    prefillTps: c.prefillTps,
    mtpAccepted: null,
    mtpDrafted: null,
    wallMs: c.wallS !== null ? Math.round(c.wallS * 1000) : null,
    error: null,
  };
}

function computeMtpPct(accepted: number | null, drafted: number | null): number | null {
  if (accepted === null || drafted === null || drafted <= 0) return null;
  return Math.round((accepted / drafted) * 1000) / 10;
}

function inferLoadBadge(e: InferenceEvent): string {
  const low = (e.source ?? "").toLowerCase();
  if (low.includes("cold")) return "Cold";
  if (low.includes("warm")) return "Warm";
  if (e.loadMs !== null) return e.loadMs >= 1000 ? "Cold" : "Warm";
  return "Turn";
}

function InferenceTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: InferenceDatum }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2.5 text-xs shadow-lg mono max-w-[340px]">
      <div className="flex items-center justify-between gap-3 border-b border-[var(--rule)] pb-1.5 mb-1.5">
        <span className="font-semibold text-[var(--ink)]">{formatDetroitFull(pt.tsMs)}</span>
        <span
          className={`text-[10.5px] font-medium ${
            !pt.isFailed ? "text-[var(--ok)]" : "text-[var(--danger)]"
          }`}
        >
          {pt.isFailed ? pt.status : pt.loadLabel}
        </span>
      </div>
      <div className="text-[11px] text-[var(--ink-muted)] mb-1.5">
        {pt.modelId} · {pt.source}
      </div>

      {pt.isFailed ? (
        <div className="space-y-1.5 text-[11px]">
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Attempt duration</span>
            <span className="text-[var(--danger)] font-semibold">{formatNum(pt.wallS, 2, " s")}</span>
          </div>
          <div className="text-[var(--danger)] pt-1 border-t border-[var(--rule)] whitespace-normal break-words leading-snug">
            {pt.error ?? `Request failed (${pt.status})`}
          </div>
        </div>
      ) : (
        <div className="space-y-1 text-[11px]">
          {pt.retryCount > 0 ? (
            <div className="rounded bg-[var(--danger-soft)] text-[var(--danger)] px-2 py-1 mb-1.5 text-[10.5px]">
              Preceded by {pt.retryCount} retr{pt.retryCount === 1 ? "y" : "ies"} (+{pt.retryWaitS.toFixed(1)}s wait)
            </div>
          ) : null}
          {pt.isLatencyOutlier ? (
            <div className="rounded bg-[var(--warn-soft)] text-[var(--warn)] px-2 py-0.5 mb-1 text-[10.5px]">
              Latency outlier (plotted at axis cap; exact values below)
            </div>
          ) : null}
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Decode</span>
            <span style={{ color: CHART_COLORS.blue }} className="font-semibold">
              {formatNum(pt.decodeTps, 1, " tok/s")}
            </span>
          </div>
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Prefill</span>
            <span style={{ color: CHART_COLORS.emerald }}>
              {pt.prefillS !== null ? `${pt.prefillS.toFixed(2)} s` : "—"}
              {pt.prefillTps !== null ? ` (${Math.round(pt.prefillTps).toLocaleString("en-US")} tok/s)` : ""}
            </span>
          </div>
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Engine TTFT / 1st tool</span>
            <span style={{ color: CHART_COLORS.amber }}>
              {formatNum(pt.ttftS, 2, " s")}
              {pt.firstToolS !== null && pt.firstToolS !== pt.ttftS ? ` / ${pt.firstToolS.toFixed(2)} s` : ""}
            </span>
          </div>
          {pt.retryCount > 0 && pt.userPerceivedTtftS !== null ? (
            <div className="flex justify-between gap-6">
              <span className="text-[var(--danger)]">Real User TTFT</span>
              <span className="text-[var(--danger)] font-semibold">{pt.userPerceivedTtftS.toFixed(2)} s</span>
            </div>
          ) : null}
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">
              {pt.retryCount > 0 ? "Real / Engine wall" : "Wall latency"}
            </span>
            <span style={{ color: CHART_COLORS.violet }}>
              {pt.retryCount > 0 && pt.userPerceivedWallS !== null
                ? `${pt.userPerceivedWallS.toFixed(2)} s / ${formatNum(pt.wallS, 2, " s")}`
                : formatNum(pt.wallS, 2, " s")}
            </span>
          </div>
          <div className="flex justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Tokens (in → out)</span>
            <span className="text-[var(--ink)]">
              {formatInt(pt.promptTokens)} → {formatInt(pt.genTokens)}
            </span>
          </div>
          {pt.mtpAcceptPct !== null ? (
            <div className="flex justify-between gap-6">
              <span className="text-[var(--ink-secondary)]">MTP accept</span>
              <span className="text-[var(--ok)]">
                {pt.mtpAcceptPct.toFixed(1)}% ({pt.mtpAccepted}/{pt.mtpDrafted})
              </span>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}

export function LiveInferenceChart({
  inFlight,
  concurrency,
  vramUsedMib = null,
  hasRunningEngine = false,
  lastInference,
  fallbackChatTimings,
  allInferenceEvents,
  nowMs,
}: Props) {
  const [range, setRange] = useState<TimeRange>("all");
  const [view, setView] = useState<InferenceView>("decode");
  const [showFullLatencySpikes, setShowFullLatencySpikes] = useState(false);
  const { data: infData } = useInferenceEvents(range);

  const d1Events = infData?.events ?? [];
  const fallbackEvents =
    d1Events.length === 0 && (infData?.totalCount ?? 0) === 0
      ? filterByTimeRange(fallbackChatTimings.map(chatTimingToFallbackEvent), (e) => e.tsMs, range, nowMs)
      : [];
  const events = d1Events.length > 0 ? d1Events : fallbackEvents;
  const fullWindowSource = allInferenceEvents && allInferenceEvents.length > 0 ? allInferenceEvents : events;

  const reliability = useMemo(
    () =>
      analyzeInferenceReliability(events, {
        nowMs,
        allEventsForWindows: fullWindowSource,
      }),
    [events, fullWindowSource, nowMs],
  );

  const resolvedConc = resolveConcurrencyView({ inFlight, concurrency: concurrency ?? undefined });
  const concHeadline = formatConcurrencyHeadline(resolvedConc, vramUsedMib, hasRunningEngine);
  const activeCount = Math.max(inFlight.length, resolvedConc.activeChats);
  const isGenerating = activeCount > 0;
  const latestEvent = infData?.latest ?? lastInference ?? events[events.length - 1] ?? null;

  const minTs = events[0]?.tsMs ?? nowMs;
  const maxTs = events[events.length - 1]?.tsMs ?? nowMs;
  const spanMs = Math.max(0, maxTs - minTs);

  // Compute a sensible P90-based latency Y-cap so a single 421s spike never flattens 6s–15s turns
  const completedWallsS = events
    .filter((e) => !isFailedInferenceEvent(e) && e.wallMs !== null && e.wallMs > 0)
    .map((e) => {
      const chain = reliability.retryByEventId[e.id];
      return (chain?.userPerceivedWallMs ?? e.wallMs ?? 0) / 1000;
    });
  const wallPct = computePercentiles(completedWallsS);
  const rawMaxWallS = wallPct.max ?? 20;
  const autoLatencyCapS = (() => {
    const anchor = wallPct.p50 !== null ? Math.max(wallPct.p50 * 3, 30) : 40;
    const p95Based = wallPct.p95 !== null ? Math.min(wallPct.p95 * 1.15, 60) : anchor;
    const chosen = Math.max(25, Math.min(60, Math.ceil(Math.min(anchor, p95Based) / 5) * 5));
    return rawMaxWallS > chosen * 1.35 ? chosen : Math.ceil(Math.max(rawMaxWallS, 15) / 5) * 5;
  })();
  const latencyCapS = showFullLatencySpikes ? Math.ceil(Math.max(rawMaxWallS, 20) / 10) * 10 : autoLatencyCapS;
  const latencyOutlierCount = completedWallsS.filter((w) => w > autoLatencyCapS).length;

  const maxDecodeTps = Math.max(
    100,
    ...events.filter((e) => !isFailedInferenceEvent(e)).map((e) => Math.ceil((e.decodeTps ?? 0) / 10) * 10 + 10),
  );
  const errorMarkerDecode = Math.max(12, Math.round(maxDecodeTps * 0.22));
  const errorMarkerLatency = Math.max(4, Math.round(latencyCapS * 0.24 * 10) / 10);
  const maxPromptTokens = events.reduce((acc, e) => Math.max(acc, e.promptTokens ?? 0), 4000);
  const errorMarkerTok = Math.max(1500, Math.round(maxPromptTokens * 0.24));

  const series: InferenceDatum[] = events.map((e) => {
    const failed = isFailedInferenceEvent(e);
    const chain = reliability.retryByEventId[e.id];
    const firstReasoningS = e.firstReasoningMs !== null ? Math.round((e.firstReasoningMs / 1000) * 100) / 100 : null;
    const firstToolS = e.firstToolMs !== null ? Math.round((e.firstToolMs / 1000) * 100) / 100 : null;
    const prefillS = e.prefillMs !== null ? Math.round((e.prefillMs / 1000) * 100) / 100 : null;
    const ttftRawMs =
      e.firstReasoningMs ??
      e.firstToolMs ??
      (e.loadMs !== null || e.prefillMs !== null ? (e.loadMs ?? 0) + (e.prefillMs ?? 0) : null);
    const ttftS = ttftRawMs !== null ? Math.round((ttftRawMs / 1000) * 100) / 100 : null;
    const wallS = e.wallMs !== null ? Math.round((e.wallMs / 1000) * 100) / 100 : null;
    const userPerceivedTtftS =
      chain?.userPerceivedTtftMs !== null && chain?.userPerceivedTtftMs !== undefined
        ? Math.round((chain.userPerceivedTtftMs / 1000) * 100) / 100
        : ttftS;
    const userPerceivedWallS =
      chain?.userPerceivedWallMs !== null && chain?.userPerceivedWallMs !== undefined
        ? Math.round((chain.userPerceivedWallMs / 1000) * 100) / 100
        : wallS;

    const isLatencyOutlier =
      !failed &&
      !showFullLatencySpikes &&
      ((wallS !== null && wallS > latencyCapS) ||
        (ttftS !== null && ttftS > latencyCapS) ||
        (userPerceivedTtftS !== null && userPerceivedTtftS > latencyCapS));

    const clampLat = (v: number | null) => (v === null ? null : Math.min(v, latencyCapS));

    return {
      key: `${e.id}-${e.tsMs}`,
      tLabel: formatRangeTime(e.tsMs, spanMs),
      tsMs: e.tsMs,
      modelId: e.modelId,
      source: e.source,
      loadLabel: inferLoadBadge(e),
      status: e.status,
      isFailed: failed,
      decodeTps: failed ? null : e.decodeTps,
      prefillTps: failed ? null : e.prefillTps,
      prefillS: failed ? null : prefillS,
      ttftS: failed ? null : ttftS,
      userPerceivedTtftS: failed ? null : userPerceivedTtftS,
      firstReasoningS: failed ? null : firstReasoningS,
      firstToolS: failed ? null : firstToolS,
      wallS,
      userPerceivedWallS: failed ? null : userPerceivedWallS,
      plotTtftS: failed ? null : clampLat(ttftS),
      plotUserTtftS: failed ? null : clampLat(userPerceivedTtftS),
      plotWallS: failed ? null : clampLat(wallS),
      isLatencyOutlier,
      retryCount: chain?.retryCount ?? 0,
      retryWaitS: chain ? Math.round((chain.retryWaitMs / 1000) * 10) / 10 : 0,
      promptTokens: failed ? null : e.promptTokens,
      genTokens: failed ? null : e.genTokens,
      mtpAcceptPct: failed ? null : computeMtpPct(e.mtpAccepted, e.mtpDrafted),
      mtpAccepted: e.mtpAccepted,
      mtpDrafted: e.mtpDrafted,
      error: e.error,
      errorMarkerDecode: failed ? errorMarkerDecode : null,
      errorMarkerLatency: failed ? errorMarkerLatency : null,
      errorMarkerTok: failed ? errorMarkerTok : null,
    };
  });

  const hasRetryOverlay = series.some((d) => d.retryCount > 0);
  const recentTurns = [...series].reverse().slice(0, 8);
  const totalCount = infData?.totalCount ?? events.length;

  const failureStatusParts = Object.entries(reliability.statusCounts)
    .filter(([status]) => status.toLowerCase() !== "completed")
    .sort((a, b) => b[1] - a[1]);

  const activeSlots = inFlight.length > 0
    ? inFlight.map((req, idx) => ({
        key: req.requestId,
        slotLabel: `S${req.slotId ?? idx}`,
        phase: req.phase,
        modelId: req.modelId,
        promptTokens: req.promptTokens,
        genTokens: req.genTokens,
        decodeTps: req.decodeTps,
        elapsedS: Math.round((req.elapsedMs / 1000) * 10) / 10,
      }))
    : resolvedConc.slots
        .filter((s) => s.state !== "idle" && s.state !== "empty")
        .map((s) => ({
          key: `${s.slotId}-${s.requestId ?? s.state}`,
          slotLabel: `S${s.slotId}`,
          phase: s.phase ?? s.state,
          modelId: s.modelId ?? "qwen4-jonslatest",
          promptTokens: s.promptTokens,
          genTokens: s.genTokens,
          decodeTps: s.decodeTps,
          elapsedS: s.elapsedS,
        }));

  return (
    <section className="panel overflow-hidden">
      {/* Header + Controls */}
      <div className="px-4 py-3 border-b border-[var(--rule)] flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">Live Model &amp; Multi-Chat</h2>
            <span className="inline-flex items-center gap-1.5 text-xs mono text-[var(--ink-secondary)]">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${isGenerating ? "animate-pulse" : ""}`}
                style={{
                  backgroundColor:
                    resolvedConc.queuedChats > 0
                      ? "var(--warn)"
                      : isGenerating
                        ? "var(--ok)"
                        : "var(--accent)",
                }}
              />
              <span>{concHeadline}</span>
              {!isGenerating && latestEvent ? (
                <span className="text-[var(--ink-dim)]">· last {formatAgeMs(latestEvent.tsMs, nowMs)}</span>
              ) : null}
            </span>
          </div>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            {totalCount} request{totalCount === 1 ? "" : "s"} ({range === "all" ? "all history" : range})
            {reliability.failedCount > 0 ? (
              <span className="text-[var(--danger)]">
                {" "}
                · {reliability.completedCount} ok, {reliability.failedCount} failed
              </span>
            ) : (
              <span className="text-[var(--ok)]"> · 100% ok</span>
            )}
            {resolvedConc.parkedConversations > 0
              ? ` · ${resolvedConc.parkedConversations} RAM-parked (${formatCompactTokens(resolvedConc.parkedTokens)} tok)`
              : ""}
            {" · "}Detroit EST
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono"
            role="group"
            aria-label="Live inference chart metric"
          >
            {(
              [
                ["decode", "Decode tok/s"],
                ["latency", "Latency (s)"],
                ["tokens", "Tokens"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setView(id)}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  view === id
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <TimeRangeSelector value={range} onChange={setRange} />
        </div>
      </div>

      {/* Expanded Live Multi-Chat Progress Strip (only shown when chats are active or parked) */}
      {activeSlots.length > 0 ? (
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs mono">
            <span className="font-semibold text-[var(--ok)]">
              Active slots: {resolvedConc.activeChats}/{resolvedConc.maxBatchSlots}
              {resolvedConc.queuedChats > 0 ? ` (+${resolvedConc.queuedChats} queued)` : ""}
            </span>
            <span className="text-[var(--ink-muted)]">
              RAM parked: {resolvedConc.parkedConversations}
            </span>
          </div>
          <div className="space-y-1.5">
            {activeSlots.map((slot) => (
              <div
                key={slot.key}
                className="grid grid-cols-1 sm:grid-cols-12 items-center gap-2 text-xs mono py-1 border-t border-[var(--rule)]/70 first:border-t-0"
              >
                <div className="sm:col-span-3 flex items-center gap-2 min-w-0">
                  <span className="font-semibold text-[var(--ink)]">{slot.slotLabel}</span>
                  <span className="text-[11px] text-[var(--accent-bright)]">{slot.phase}</span>
                  <span className="text-[var(--ink-muted)] truncate">{slot.modelId}</span>
                </div>
                <div className="sm:col-span-5">
                  <div className="h-1.5 w-full rounded-full bg-[var(--rule)] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${Math.min(100, Math.max(12, ((slot.genTokens ?? 16) / 256) * 100))}%`,
                        backgroundColor: "var(--ok)",
                      }}
                    />
                  </div>
                </div>
                <div className="sm:col-span-4 flex items-center justify-end gap-3 text-[11px] text-[var(--ink-secondary)]">
                  <span>{formatCompactTokens(slot.promptTokens)} → {formatInt(slot.genTokens)}</span>
                  <span className="font-semibold text-[var(--accent-bright)]">
                    {formatNum(slot.decodeTps, 1, " tok/s")}
                  </span>
                  <span className="text-[var(--ink-muted)]">{slot.elapsedS !== null ? `${slot.elapsedS.toFixed(1)}s` : "—"}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Concise Honest Retry / Failure Banner (only when failures or retries exist) */}
      {reliability.failedCount > 0 || reliability.retryChains.length > 0 ? (
        <div className="px-4 py-2 border-b border-[var(--rule)] bg-[var(--danger-soft)]/50 text-xs mono flex flex-col gap-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
              <span className="font-semibold text-[var(--danger)]">
                {reliability.successRatePct !== null ? `${reliability.successRatePct.toFixed(1)}% ok` : "Failures"}
                {" "}({reliability.completedCount}/{reliability.totalAttempts})
              </span>
              <span className="text-[var(--ink-secondary)]">
                Failed / 503: <strong>{reliability.failures1h}</strong> (1h) ·{" "}
                <strong>{reliability.failures24h}</strong> (24h) ·{" "}
                <strong>{reliability.failuresAll}</strong> (all)
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--danger)]">
              {failureStatusParts.map(([status, count]) => (
                <span key={status} className="font-medium">
                  {count}× {status}
                </span>
              ))}
            </div>
          </div>

          {reliability.retryChains.slice(0, 2).map((chain) => {
            const waitS = (chain.retryWaitMs / 1000).toFixed(1);
            const realTtftS =
              chain.userPerceivedTtftMs !== null ? (chain.userPerceivedTtftMs / 1000).toFixed(1) : null;
            const engTtftS = chain.engineTtftMs !== null ? (chain.engineTtftMs / 1000).toFixed(1) : null;
            return (
              <div
                key={`${chain.completedEventId}-${chain.tsMs}`}
                className="text-[11px] text-[var(--ink-secondary)] flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5"
              >
                <span>
                  <span className="text-[var(--ink-muted)]">{formatDetroitTimeSec(chain.tsMs)} EST</span>
                  {" — "}
                  <strong className="text-[var(--danger)]">
                    {chain.retryCount} {chain.retryCount === 1 ? "retry" : "retries"} (+{waitS}s wait)
                  </strong>
                  {realTtftS && engTtftS ? (
                    <span>
                      {" → "}
                      <strong className="text-[var(--warn)]">{realTtftS}s real wait</strong> vs {engTtftS}s engine
                    </span>
                  ) : null}
                </span>
                {chain.lastError ? (
                  <span className="text-[var(--ink-muted)] break-words max-w-full sm:max-w-[460px] truncate" title={chain.lastError}>
                    {chain.lastError}
                  </span>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}

      {/* Main Chart */}
      <div className="p-4">
        {view === "latency" && latencyOutlierCount > 0 ? (
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] mono text-[var(--ink-muted)]">
            <span>
              {showFullLatencySpikes
                ? `Showing full uncapped spikes up to ${rawMaxWallS.toFixed(1)}s`
                : `Y-axis scaled to 0–${autoLatencyCapS}s so normal 3–20s turns stay legible · ${latencyOutlierCount} spike${latencyOutlierCount === 1 ? "" : "s"} >${autoLatencyCapS}s (max ${rawMaxWallS.toFixed(1)}s)`}
            </span>
            <button
              type="button"
              onClick={() => setShowFullLatencySpikes((prev) => !prev)}
              className="text-[var(--accent-bright)] hover:underline cursor-pointer"
            >
              {showFullLatencySpikes ? `Cap at ${autoLatencyCapS}s` : "Show full spikes"}
            </button>
          </div>
        ) : null}

        <div className="h-[230px] w-full">
          {series.length === 0 ? (
            <div className="h-full flex items-center justify-center text-xs mono text-[var(--ink-muted)] border border-dashed border-[var(--rule)] rounded-md">
              No inference events recorded in the {range} window yet. Select All to view full history.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={series} margin={{ top: 8, right: 32, left: -4, bottom: 2 }}>
                <defs>
                  <linearGradient id="liveInfBlue" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={CHART_COLORS.blue} stopOpacity={0.2} />
                    <stop offset="95%" stopColor={CHART_COLORS.blue} stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="tLabel"
                  tick={AXIS_TICK_STYLE}
                  axisLine={{ stroke: "var(--rule)" }}
                  tickLine={false}
                  interval="preserveStartEnd"
                  minTickGap={60}
                  padding={{ left: 8, right: 16 }}
                />

                {view === "decode" ? (
                  <>
                    <YAxis
                      domain={[0, maxDecodeTps]}
                      tick={AXIS_TICK_STYLE}
                      axisLine={false}
                      tickLine={false}
                      width={46}
                    />
                    <Tooltip content={<InferenceTooltip />} />
                    <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                    <ReferenceLine
                      y={83.3}
                      stroke={CHART_COLORS.emerald}
                      strokeDasharray="4 4"
                      strokeWidth={1}
                      label={{
                        value: "83.3 eval",
                        position: "insideTopRight",
                        fill: CHART_COLORS.emerald,
                        fontSize: 10,
                        fontFamily: "var(--mono)",
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="decodeTps"
                      name="Decode tok/s"
                      stroke={CHART_COLORS.blue}
                      strokeWidth={2}
                      fill="url(#liveInfBlue)"
                      dot={series.length <= 75 ? { r: 2.5, fill: CHART_COLORS.blue, strokeWidth: 0 } : false}
                      activeDot={{ r: 5, fill: CHART_COLORS.blue }}
                      connectNulls
                      isAnimationActive={false}
                    />
                    {reliability.failedCount > 0 ? (
                      <Bar
                        dataKey="errorMarkerDecode"
                        name="503 / Failed"
                        fill={CHART_COLORS.red}
                        fillOpacity={0.85}
                        maxBarSize={8}
                        radius={[2, 2, 0, 0]}
                        isAnimationActive={false}
                      />
                    ) : null}
                  </>
                ) : null}

                {view === "latency" ? (
                  <>
                    <YAxis
                      domain={[0, latencyCapS]}
                      tick={AXIS_TICK_STYLE}
                      axisLine={false}
                      tickLine={false}
                      unit="s"
                      width={44}
                    />
                    <Tooltip content={<InferenceTooltip />} />
                    <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                    <Line
                      type="monotone"
                      dataKey="plotTtftS"
                      name="Engine TTFT (s)"
                      stroke={CHART_COLORS.amber}
                      strokeWidth={2}
                      dot={series.length <= 75 ? { r: 2.2, fill: CHART_COLORS.amber, strokeWidth: 0 } : false}
                      connectNulls
                      isAnimationActive={false}
                    />
                    {hasRetryOverlay ? (
                      <Line
                        type="monotone"
                        dataKey="plotUserTtftS"
                        name="Real User TTFT (s)"
                        stroke={CHART_COLORS.red}
                        strokeWidth={1.75}
                        strokeDasharray="3 2"
                        dot={false}
                        connectNulls
                        isAnimationActive={false}
                      />
                    ) : null}
                    <Line
                      type="monotone"
                      dataKey="plotWallS"
                      name="Wall (s)"
                      stroke={CHART_COLORS.violet}
                      strokeWidth={1.75}
                      strokeDasharray="4 3"
                      dot={(dotProps: { cx?: number; cy?: number; payload?: InferenceDatum }) => {
                        if (!dotProps.payload?.isLatencyOutlier || dotProps.cx === undefined || dotProps.cy === undefined) {
                          return <g key={`empty-${dotProps.payload?.key ?? ""}`} />;
                        }
                        return (
                          <circle
                            key={`outlier-${dotProps.payload.key}`}
                            cx={dotProps.cx}
                            cy={dotProps.cy}
                            r={4.5}
                            fill="var(--surface)"
                            stroke={CHART_COLORS.red}
                            strokeWidth={2}
                          />
                        );
                      }}
                      connectNulls
                      isAnimationActive={false}
                    />
                    {reliability.failedCount > 0 ? (
                      <Bar
                        dataKey="errorMarkerLatency"
                        name="503 / Failed"
                        fill={CHART_COLORS.red}
                        fillOpacity={0.85}
                        maxBarSize={8}
                        radius={[2, 2, 0, 0]}
                        isAnimationActive={false}
                      />
                    ) : null}
                  </>
                ) : null}

                {view === "tokens" ? (
                  <>
                    <YAxis
                      yAxisId="left"
                      tick={AXIS_TICK_STYLE}
                      axisLine={false}
                      tickLine={false}
                      width={50}
                      tickFormatter={(v: number) => formatCompactTokens(v)}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tick={{ ...AXIS_TICK_STYLE, fill: CHART_COLORS.emerald }}
                      axisLine={false}
                      tickLine={false}
                      width={44}
                    />
                    <Tooltip content={<InferenceTooltip />} />
                    <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                    <Bar
                      yAxisId="left"
                      dataKey="promptTokens"
                      name="Prompt tokens"
                      fill={CHART_COLORS.blue}
                      fillOpacity={0.5}
                      maxBarSize={18}
                      radius={[2, 2, 0, 0]}
                      isAnimationActive={false}
                    />
                    {reliability.failedCount > 0 ? (
                      <Bar
                        yAxisId="left"
                        dataKey="errorMarkerTok"
                        name="503 / Failed"
                        fill={CHART_COLORS.red}
                        fillOpacity={0.85}
                        maxBarSize={8}
                        radius={[2, 2, 0, 0]}
                        isAnimationActive={false}
                      />
                    ) : null}
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="genTokens"
                      name="Generated tokens"
                      stroke={CHART_COLORS.emerald}
                      strokeWidth={2}
                      dot={series.length <= 75 ? { r: 2.2, fill: CHART_COLORS.emerald, strokeWidth: 0 } : false}
                      connectNulls
                      isAnimationActive={false}
                    />
                  </>
                ) : null}
              </ComposedChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* Compact Recent Turns Table (Last 8 Real Turns in Detroit EST) */}
      {recentTurns.length > 0 ? (
        <div className="border-t border-[var(--rule)]">
          <div className="px-4 py-2 bg-[var(--surface-elevated)] border-b border-[var(--rule)] flex items-center justify-between text-[11px] mono text-[var(--ink-muted)]">
            <span className="font-semibold text-[var(--ink-secondary)]">Recent turns (last {recentTurns.length})</span>
            <span>All times Detroit EST</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--rule)] text-[11px] text-[var(--ink-dim)] mono">
                  <th className="py-1.5 px-4 font-medium whitespace-nowrap">Time (EST)</th>
                  <th className="py-1.5 px-2.5 font-medium whitespace-nowrap">Type</th>
                  <th className="py-1.5 px-2.5 font-medium text-right whitespace-nowrap">Real Wait / TTFT</th>
                  <th className="py-1.5 px-2.5 font-medium text-right whitespace-nowrap">Prefill</th>
                  <th className="py-1.5 px-2.5 font-medium text-right whitespace-nowrap">Decode</th>
                  <th className="py-1.5 px-2.5 font-medium text-right whitespace-nowrap">Tokens</th>
                  <th className="py-1.5 px-4 font-medium">Notes / Error</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rule)] mono text-[11.5px]">
                {recentTurns.map((turn) => (
                  <tr
                    key={turn.key}
                    className={turn.isFailed ? "bg-[var(--danger-soft)]/35" : "hover:bg-[var(--surface-elevated)]/70"}
                  >
                    <td className="py-1.5 px-4 text-[var(--ink-secondary)] whitespace-nowrap">
                      {formatDetroitTimeSec(turn.tsMs)}
                    </td>
                    <td className="py-1.5 px-2.5 whitespace-nowrap">
                      {turn.isFailed ? (
                        <span className="text-[var(--danger)] font-semibold">{turn.status}</span>
                      ) : (
                        <span
                          className={
                            turn.loadLabel === "Cold"
                              ? "text-[var(--warn)] font-medium"
                              : "text-[var(--ok)] font-medium"
                          }
                        >
                          {turn.loadLabel}
                          {turn.retryCount > 0 ? (
                            <span className="text-[var(--danger)]"> · {turn.retryCount}r</span>
                          ) : null}
                        </span>
                      )}
                    </td>
                    <td className="py-1.5 px-2.5 text-right whitespace-nowrap">
                      {turn.isFailed ? (
                        <span className="text-[var(--danger)]">{formatNum(turn.wallS, 2, "s")}</span>
                      ) : turn.retryCount > 0 && turn.userPerceivedTtftS !== null ? (
                        <span>
                          <strong className="text-[var(--danger)]">{turn.userPerceivedTtftS.toFixed(1)}s</strong>
                          <span className="text-[var(--ink-dim)]"> ({formatNum(turn.ttftS, 1, "s")})</span>
                        </span>
                      ) : (
                        <span className="text-[var(--ink)]">{formatNum(turn.ttftS ?? turn.wallS, 2, "s")}</span>
                      )}
                    </td>
                    <td className="py-1.5 px-2.5 text-right whitespace-nowrap text-[var(--ink-secondary)]">
                      {turn.prefillS !== null ? `${turn.prefillS.toFixed(2)}s` : "—"}
                    </td>
                    <td className="py-1.5 px-2.5 text-right whitespace-nowrap font-semibold text-[var(--accent-bright)]">
                      {turn.decodeTps !== null ? `${turn.decodeTps.toFixed(1)} tok/s` : "—"}
                    </td>
                    <td className="py-1.5 px-2.5 text-right whitespace-nowrap text-[var(--ink-secondary)]">
                      {turn.promptTokens !== null || turn.genTokens !== null
                        ? `${formatCompactTokens(turn.promptTokens)} → ${formatInt(turn.genTokens)}`
                        : "—"}
                    </td>
                    <td
                      className={`py-1.5 px-4 max-w-[320px] truncate ${
                        turn.isFailed ? "text-[var(--danger)]" : "text-[var(--ink-muted)]"
                      }`}
                      title={turn.error ?? `${turn.modelId} · wall ${formatNum(turn.wallS, 2, "s")}`}
                    >
                      {turn.error
                        ? turn.error
                        : turn.retryCount > 0
                          ? `+${turn.retryWaitS.toFixed(1)}s retry wait · wall ${formatNum(turn.userPerceivedWallS, 1, "s")}`
                          : `wall ${formatNum(turn.wallS, 2, "s")}${turn.mtpAcceptPct !== null ? ` · MTP ${turn.mtpAcceptPct.toFixed(0)}%` : ""}`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </section>
  );
}
