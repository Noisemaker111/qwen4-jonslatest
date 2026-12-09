import { Link, createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { CheckpointSummaryPanel } from "@/components/CheckpointSummaryPanel";
import { LiveInferenceChart } from "@/components/LiveInferenceChart";
import { LiveProgressBoard } from "@/components/LiveProgressBoard";
import { QualityFrontierChart } from "@/components/QualityFrontierChart";
import { UnifiedSystemsPanel } from "@/components/UnifiedSystemsPanel";
import {
  formatAgeMs,
  formatCompactTokens,
  formatInt,
  formatStateTimestampDetroit,
} from "@/lib/format";
import { QUALITY_BAR_LABEL, QUALITY_KLD_BAR, bestByKld, meetsQualityBar } from "@/lib/goal";
import { analyzeInferenceReliability } from "@/lib/percentiles";
import { deriveMeasuredLatestSummary, deriveQualityFrontier } from "@/lib/quality";
import { getSnapshotFreshness } from "@/lib/snapshot";
import {
  useAgentRuns,
  useInferenceEvents,
  useTelemetryHistory,
  useTelemetryStatus,
} from "@/lib/query";

function OverviewPage() {
  const { data, isLoading, error } = useTelemetryStatus();
  const { data: historyResp } = useTelemetryHistory("all");
  const { data: infResp } = useInferenceEvents("all");
  const { data: agentRunsResp } = useAgentRuns("all", 500);
  const history = historyResp?.points ?? [];
  const inferenceEvents = infResp?.events ?? [];
  const agentRuns = agentRunsResp?.runs ?? [];
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, []);

  const reliability = useMemo(
    () => analyzeInferenceReliability(inferenceEvents, { nowMs }),
    [inferenceEvents, nowMs],
  );

  if (isLoading && !data) {
    return (
      <div className="panel p-8 text-center text-xs mono text-[var(--ink-muted)]">
        Loading live telemetry snapshot…
      </div>
    );
  }
  if (error || !data) {
    return (
      <div className="panel p-6 border-[var(--danger)] text-sm text-[var(--danger)]">
        Could not load telemetry ({error instanceof Error ? error.message : "unknown error"}).
      </div>
    );
  }

  const { liveState, pc, project, meta } = data;
  const fl = project.facts.latest;
  const summary = deriveMeasuredLatestSummary(data, agentRuns);
  const qualityFrontier = deriveQualityFrontier(data, agentRuns);
  const snapFresh = getSnapshotFreshness(meta, nowMs);

  const decodeLow = summary.decodeTpsWarm
    ? Math.min(
        summary.decodeTpsWarm.value,
        summary.decodeTpsCold.value > 0 ? Math.max(summary.decodeTpsCold.value, 68.2) : summary.decodeTpsWarm.value,
      )
    : summary.decodeTpsCold.value;
  const decodeHigh = Math.max(
    summary.decodeTpsEvalLatest.value,
    summary.decodeTpsWarm?.value ?? 0,
    decodeLow,
  );
  const decodeDisplay =
    decodeHigh - decodeLow >= 2
      ? `${Math.round(decodeLow)}–${Math.round(decodeHigh)}`
      : `${decodeHigh.toFixed(1)}`;

  const prefillSpeedup = Math.round(((32.6 - summary.prefill15kS.value) / 32.6) * 100);
  const firstToolSpeedup = Math.round(((49.1 - summary.firstToolS.value) / 49.1) * 100);
  const decodeMultiplier = (decodeHigh / 28.1).toFixed(1);
  const latestQuality = qualityFrontier.find((p) => p.id === "latest") ?? null;
  const bestQuality = bestByKld(qualityFrontier);
  const shownQuality = latestQuality ?? bestQuality;
  const qualityMet = shownQuality !== null && meetsQualityBar(shownQuality);

  const kpis = [
    {
      label: "Cold Load",
      value: `${summary.coldLoadS.value.toFixed(2)} s`,
      sub: summary.coldLoadEngineS !== null ? `engine ${summary.coldLoadEngineS.toFixed(2)}s · target <1s` : "target <1.0 s",
      tone: "text-[var(--ink)]",
    },
    {
      label: "15–16K Prefill",
      value: `${summary.prefill15kS.value.toFixed(2)} s`,
      sub: `${formatInt(summary.prefill15kTps.value)} tok/s${prefillSpeedup > 0 ? ` · -${prefillSpeedup}%` : ""}`,
      tone: "text-[var(--ok)]",
    },
    {
      label: "First Tool",
      value: `${summary.firstToolS.value.toFixed(2)} s`,
      sub: `reason ${summary.firstReasoningS.value.toFixed(2)}s${firstToolSpeedup > 0 ? ` · -${firstToolSpeedup}%` : ""}`,
      tone: "text-[var(--ok)]",
    },
    {
      label: "Decode Speed",
      value: `${decodeDisplay} tok/s`,
      sub: `${decodeMultiplier}× llama.cpp · goal 150+`,
      tone: "text-[var(--accent-bright)]",
    },
    {
      label: "Quality (KLD)",
      value: shownQuality ? shownQuality.kld.toFixed(4) : "—",
      sub:
        shownQuality === null
          ? `goal ${QUALITY_BAR_LABEL}`
          : `goal ≤ ${QUALITY_KLD_BAR}` +
            (bestQuality && bestQuality !== shownQuality ? ` · best ${bestQuality.shortLabel} ${bestQuality.kld.toFixed(4)}` : "") +
            ` · ${shownQuality.shortLabel} ${shownQuality.sameTopP.toFixed(2)}% top-p`,
      tone: qualityMet ? "text-[var(--ok)]" : "text-[var(--warn)]",
    },
    {
      label: "Context Slot",
      value: formatCompactTokens(fl.contextSlot),
      sub: "BasinKV quest · int8 · xhigh",
      tone: "text-[var(--violet)]",
    },
    {
      label: "Reliability",
      value: reliability.successRatePct !== null ? `${reliability.successRatePct.toFixed(1)}%` : "—",
      sub:
        reliability.failedCount > 0
          ? `${reliability.completedCount} ok · ${reliability.failedCount} failed`
          : `${reliability.completedCount} ok · 0 failed`,
      tone:
        reliability.successRatePct === null
          ? "text-[var(--ink-muted)]"
          : reliability.successRatePct >= 99
            ? "text-[var(--ok)]"
            : reliability.successRatePct >= 95
              ? "text-[var(--warn)]"
              : "text-[var(--danger)]",
    },
  ];

  return (
    <div className="space-y-4">
      {/* Stale / Offline Banner (only shown if stale or baseline) */}
      {snapFresh.level === "stale" || snapFresh.level === "unavailable" ? (
        <div className="panel px-3.5 py-2 border-[var(--warn)]/60 bg-[var(--warn-soft)] text-xs mono flex flex-wrap items-center justify-between gap-2">
          <span className={snapFresh.level === "stale" ? "text-[var(--danger)] font-medium" : "text-[var(--warn)] font-medium"}>
            {snapFresh.level === "stale"
              ? `Telemetry stale (${formatAgeMs(meta.receivedAtMs, nowMs)}) — waiting on next push_status snapshot.`
              : "Offline baseline — no live snapshot ingested yet."}
          </span>
          <span className="text-[var(--ink-muted)]">python dashboard/push_status.py --once</span>
        </div>
      ) : null}

      {/* 1. Single-Row Latest KPI Strip (flat hairline dividers, no card grid) */}
      <section className="panel overflow-hidden">
        <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 divide-y sm:divide-y-0 sm:divide-x divide-[var(--rule)]">
          {kpis.map((kpi) => (
            <div key={kpi.label} className="px-3.5 py-2.5 min-w-0">
              <div className="text-[11px] font-medium text-[var(--ink-muted)] truncate">{kpi.label}</div>
              <div className={`text-base font-semibold mono tracking-tight mt-0.5 whitespace-nowrap ${kpi.tone}`}>
                {kpi.value}
              </div>
              <div className="text-[10.5px] mono text-[var(--ink-dim)] truncate mt-0.5" title={kpi.sub}>
                {kpi.sub}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 2. Unified Compute Systems & Budget (Local PC · Google Colab · VPS) */}
      <UnifiedSystemsPanel data={data} history={history} nowMs={nowMs} showFleetLink />

      {/* 3. Active Workloads & Progress Bars */}
      <LiveProgressBoard data={data} history={history} nowMs={nowMs} />

      {/* 4. Compact All-in-One Checkpoint Chart + Real p50 / p95 / p99 Percentiles */}
      <CheckpointSummaryPanel data={data} agentRuns={agentRuns} inferenceEvents={inferenceEvents} />

      {/* 5. Live Model & Multi-Chat Strip + Legible Chart + Recent Turns */}
      <LiveInferenceChart
        inFlight={pc.inFlight ?? []}
        concurrency={pc.concurrency ?? null}
        vramUsedMib={pc.gpu.vramUsedMib}
        hasRunningEngine={pc.procs.some((p) => /strata-poly|llama-server/i.test(`${p.name} ${p.cmd}`))}
        lastInference={pc.lastInference ?? null}
        fallbackChatTimings={pc.chatTimings ?? []}
        allInferenceEvents={inferenceEvents}
        nowMs={nowMs}
      />

      {/* 6. Two-Column Lower Row: Quality Frontier + Ordered Goal Queue */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-6 min-w-0">
          <QualityFrontierChart points={qualityFrontier} />
        </div>

        <div className="xl:col-span-6 panel overflow-hidden flex flex-col min-w-0">
          <div className="px-4 py-3 border-b border-[var(--rule)] flex flex-wrap items-center justify-between gap-2 bg-[var(--surface-elevated)]">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">Open Queue (In Order)</h2>
              {liveState.updated ? (
                <span className="mono text-[11px] text-[var(--ink-muted)]">
                  · {formatStateTimestampDetroit(liveState.updated)}
                </span>
              ) : null}
            </div>
            <Link to="/history" className="text-xs mono text-[var(--accent-bright)] hover:underline whitespace-nowrap">
              {pc.runs.length + (pc.chatTimings?.length ?? 0)} runs →
            </Link>
          </div>

          <ol className="divide-y divide-[var(--rule)] flex-1">
            {liveState.openQueue.length === 0 ? (
              <li className="py-4 px-4 text-xs mono text-[var(--ink-muted)]">No open queue items in STATE.md.</li>
            ) : (
              liveState.openQueue.map((item, idx) => (
                <li key={`${item.title}-${idx}`} className="px-4 py-3 flex gap-3 hover:bg-[var(--surface-elevated)]/50">
                  <span className="mono text-xs font-semibold text-[var(--accent-bright)] shrink-0 pt-0.5">
                    {String(item.rank ?? idx + 1).padStart(2, "0")}
                  </span>
                  <div className="min-w-0 space-y-0.5">
                    <div className="text-[13px] font-semibold text-[var(--ink)] leading-snug break-words">
                      {item.title}
                    </div>
                    {item.detail ? (
                      <p className="text-xs text-[var(--ink-muted)] leading-relaxed break-words">
                        {item.detail}
                      </p>
                    ) : null}
                  </div>
                </li>
              ))
            )}
          </ol>

          <div className="px-4 py-2 border-t border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2 text-[11px] mono text-[var(--ink-muted)]">
            <span>
              Deep analytics ({pc.runs.length} bench · {pc.chatTimings?.length ?? 0} chat runs)
            </span>
            <Link to="/history" className="text-[var(--accent-bright)] hover:underline">
              Percentiles &amp; history →
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}

export const Route = createFileRoute("/")({
  component: OverviewPage,
});
