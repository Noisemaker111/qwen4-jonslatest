import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { ColabCuChart } from "@/components/ColabCuChart";
import { ConcurrencyPanel } from "@/components/ConcurrencyPanel";
import { LiveHardwareChart } from "@/components/LiveHardwareChart";
import { LiveProgressBoard } from "@/components/LiveProgressBoard";
import { UnifiedSystemsPanel } from "@/components/UnifiedSystemsPanel";
import { formatAgeMs } from "@/lib/format";
import { deriveColabCreditsSummary, resolveColabOverview } from "@/lib/colab";
import { getFreshnessStatus, type FreshnessLevel } from "@/lib/snapshot";
import { useTelemetryHistory, useTelemetryStatus } from "@/lib/query";

const FRESH_TONE: Record<FreshnessLevel, string> = {
  fresh: "text-[var(--ok)]",
  aging: "text-[var(--warn)]",
  stale: "text-[var(--danger)]",
  unavailable: "text-[var(--ink-muted)]",
};

function FleetPage() {
  const { data, isLoading } = useTelemetryStatus();
  const { data: historyResp } = useTelemetryHistory("all");
  const history = historyResp?.points ?? [];
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, []);

  if (isLoading && !data) {
    return <div className="panel p-8 text-center text-xs mono text-[var(--ink-muted)]">Loading fleet telemetry…</div>;
  }
  if (!data) {
    return <div className="panel p-6 text-sm text-[var(--danger)]">No telemetry available.</div>;
  }

  const { pc, colab, liveState, meta } = data;
  const colabResolved = resolveColabOverview(colab, history, liveState);
  const credits = deriveColabCreditsSummary(colabResolved, colab.cuHistory, history);
  const colabFresh = getFreshnessStatus(meta.updatedTs?.["colab"] ?? null, nowMs, {
    agingAfterMs: 180_000,
    staleAfterMs: 600_000,
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--ink)]">Compute Fleet Telemetry</h1>
          <p className="text-xs mono text-[var(--ink-muted)]">
            RTX 3070 8 GB + 64 GB RAM · Google Colab Ultra · VPS ssh gpu-host · Detroit EST
          </p>
        </div>
      </div>

      {/* 1. Unified Compute Systems, Budget & Per-System Logs (same visual grammar as Overview) */}
      <UnifiedSystemsPanel data={data} history={history} nowMs={nowMs} showLogs />

      {/* 2. Active Workloads & Progress Bars */}
      <LiveProgressBoard data={data} history={history} nowMs={nowMs} />

      {/* 3. Timelines: Local Hardware + Colab Credits / CU Burn */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="min-w-0">
          <LiveHardwareChart pc={pc} history={history} />
        </div>

        <div className="panel p-4 flex flex-col justify-between gap-3 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
                Google Colab Credits &amp; Burn
              </h2>
              <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
                <span className={FRESH_TONE[colabFresh.level]}>
                  {colabFresh.label}
                  {colabFresh.ageMs !== null && meta.updatedTs?.["colab"]
                    ? ` (${formatAgeMs(meta.updatedTs["colab"], nowMs)})`
                    : colabResolved.fromHistoryFallback
                      ? " (latest D1)"
                      : ""}
                </span>{" "}
                · {credits.outOfPocketLabel}
              </p>
            </div>
            <span
              className={`mono text-[11px] font-medium whitespace-nowrap ${
                credits.activeGpuCount > 0 ? "text-[var(--ok)]" : "text-[var(--ink-muted)]"
              }`}
            >
              {credits.activeGpuCount > 0 ? credits.gpuChipSummary : "Standby"}
            </span>
          </div>
          <ColabCuChart cuHistory={colab.cuHistory} d1History={history} credits={credits} />
        </div>
      </div>

      {/* 4. Multi-Chat Concurrency & Slot Scaling */}
      <ConcurrencyPanel
        inFlight={pc.inFlight ?? []}
        concurrency={pc.concurrency ?? null}
        vramUsedMib={pc.gpu.vramUsedMib}
        hasRunningEngine={pc.procs.some((p) => /strata-poly|llama-server/i.test(`${p.name} ${p.cmd}`))}
        variant="detailed"
      />
    </div>
  );
}

export const Route = createFileRoute("/fleet")({
  component: FleetPage,
});
