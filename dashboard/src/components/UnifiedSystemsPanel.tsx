import { Link } from "@tanstack/react-router";
import { useMemo, useState } from "react";
import {
  formatAgeMs,
  formatDetroitTime,
  formatDurationS,
  formatInt,
  formatNum,
} from "@/lib/format";
import { deriveColabCreditsSummary, resolveColabOverview } from "@/lib/colab";
import { deriveLiveProgressItems } from "@/lib/progress";
import { getFreshnessStatus, type FreshnessLevel } from "@/lib/snapshot";
import type { HistoryPoint, TelemetrySnapshot } from "@/lib/schema";

interface Props {
  data: TelemetrySnapshot;
  history?: readonly HistoryPoint[];
  nowMs: number;
  showFleetLink?: boolean;
  showLogs?: boolean;
}

const FRESH_TONE: Record<FreshnessLevel, string> = {
  fresh: "var(--ok)",
  aging: "var(--warn)",
  stale: "var(--danger)",
  unavailable: "var(--ink-dim)",
};

function barTone(pct: number | null, opts?: { warnAt?: number; dangerAt?: number; forceTone?: string }): string {
  if (opts?.forceTone) return opts.forceTone;
  if (pct === null) return "var(--ink-dim)";
  const dangerAt = opts?.dangerAt ?? 92;
  const warnAt = opts?.warnAt ?? 80;
  if (pct >= dangerAt) return "var(--danger)";
  if (pct >= warnAt) return "var(--warn)";
  return "var(--accent)";
}

function UsageBar({
  label,
  valueText,
  subText,
  pct,
  warnAt = 80,
  dangerAt = 92,
  forceTone,
  valueToneClass = "text-[var(--ink)]",
}: {
  label: string;
  valueText: string;
  subText?: string;
  pct: number | null;
  warnAt?: number;
  dangerAt?: number;
  forceTone?: string;
  valueToneClass?: string;
}) {
  const clamped = pct !== null && Number.isFinite(pct) ? Math.min(100, Math.max(0, Math.round(pct))) : 0;
  const fill = barTone(pct, { warnAt, dangerAt, forceTone });
  return (
    <div className="space-y-1 min-w-0">
      <div className="flex items-baseline justify-between gap-2 text-[11px] mono">
        <span className="text-[var(--ink-muted)] truncate">{label}</span>
        <span className={`font-medium whitespace-nowrap ${valueToneClass}`}>{valueText}</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-[var(--surface-subtle)] overflow-hidden">
        {pct !== null ? (
          <div
            className="h-full rounded-full transition-all duration-300"
            style={{ width: `${clamped}%`, backgroundColor: fill }}
          />
        ) : null}
      </div>
      {subText ? <div className="text-[10.5px] mono text-[var(--ink-dim)] truncate">{subText}</div> : null}
    </div>
  );
}

function summarizeLogTail(lines: readonly string[]): string {
  const clean = lines.map((l) => l.trim()).filter(Boolean);
  if (clean.length === 0) return "";
  const errLine = [...clean].reverse().find((l) => /error|exception|failed|refused|killed/i.test(l));
  return errLine ?? clean[clean.length - 1] ?? "";
}

export function UnifiedSystemsPanel({
  data,
  history = [],
  nowMs,
  showFleetLink = false,
  showLogs = false,
}: Props) {
  const [openDrawer, setOpenDrawer] = useState<Record<"pc" | "colab" | "vps", boolean>>({
    pc: true,
    colab: true,
    vps: true,
  });

  const report = useMemo(() => deriveLiveProgressItems(data, { history, nowMs }), [data, history, nowMs]);
  const colabResolved = useMemo(
    () => resolveColabOverview(data.colab, history, data.liveState),
    [data.colab, history, data.liveState],
  );
  const credits = useMemo(
    () => deriveColabCreditsSummary(colabResolved, data.colab.cuHistory, history),
    [colabResolved, data.colab.cuHistory, history],
  );

  const { pc, vps, colab, meta } = data;
  const pcSummary = report.pc;
  const vpsSummary = report.vps;

  const pcTsMs = meta.updatedTs?.["pc"] ?? (meta.source === "baseline" ? null : meta.receivedAtMs);
  const colabTsMs = meta.updatedTs?.["colab"] ?? (colabResolved.sessions.length > 0 ? meta.receivedAtMs : null);
  const vpsTsMs = meta.updatedTs?.["vps"] ?? (meta.source === "baseline" ? null : meta.receivedAtMs);

  const pcFresh = getFreshnessStatus(pcTsMs, nowMs);
  const colabFresh = getFreshnessStatus(colabTsMs, nowMs, { agingAfterMs: 180_000, staleAfterMs: 600_000 });
  const vpsFresh = getFreshnessStatus(vpsTsMs, nowMs, { agingAfterMs: 180_000, staleAfterMs: 600_000 });

  const pcActiveCount = report.items.filter(
    (it) => it.host === "pc" && (it.status === "running" || it.status === "building"),
  ).length;
  const colabActiveCount = credits.activeGpuCount;
  const vpsActiveCount = report.items.filter((it) => it.host === "vps" && it.status === "running").length;

  const pcTempClass =
    pcSummary.tempC !== null && pcSummary.tempC >= 78
      ? "text-[var(--danger)] font-semibold"
      : pcSummary.tempC !== null && pcSummary.tempC >= 70
        ? "text-[var(--warn)] font-semibold"
        : "text-[var(--ink-secondary)]";

  const vpsCpuPct = vpsSummary.load1m !== null ? Math.min(100, Math.round((vpsSummary.load1m / 12) * 100)) : null;
  const vpsDiskUsedGb =
    vpsSummary.diskFreeGb !== null && vpsSummary.diskTotalGb !== null
      ? Math.max(0, vpsSummary.diskTotalGb - vpsSummary.diskFreeGb)
      : null;
  const vpsDiskWarn = vpsSummary.diskFreeGb !== null && vpsSummary.diskFreeGb < 20;
  const vpsDiskCritical = vpsSummary.diskFreeGb !== null && vpsSummary.diskFreeGb < 10;

  const cuBarTone =
    credits.remainingPct === null
      ? "var(--ink-dim)"
      : credits.remainingPct <= 10
        ? "var(--danger)"
        : credits.remainingPct <= 25
          ? "var(--warn)"
          : "var(--ok)";

  const pcLogSummary = pc.latestLog ? summarizeLogTail(pc.latestLog.lines) : "";
  const vpsLogSummary = summarizeLogTail(vps.logTail);

  const toggleDrawer = (id: "pc" | "colab" | "vps") => {
    setOpenDrawer((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <section className="panel overflow-hidden">
      <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 min-w-0">
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">Compute Systems &amp; Budget</h2>
          <span className="text-[11px] mono text-[var(--ink-muted)]">
            Local PC · Google Colab · VPS
          </span>
        </div>

        <div className="flex items-center gap-3 text-[11px] mono text-[var(--ink-muted)] shrink-0">
          {meta.source !== "baseline" ? (
            <span>
              {formatDetroitTime(meta.receivedAtMs)} EST · {formatAgeMs(meta.receivedAtMs, nowMs)}
            </span>
          ) : (
            <span>Offline baseline</span>
          )}
          {showFleetLink ? (
            <Link to="/fleet" className="text-[var(--accent-bright)] hover:underline whitespace-nowrap">
              Fleet &amp; logs →
            </Link>
          ) : null}
        </div>
      </div>

      <div className="divide-y divide-[var(--rule)]">
        {/* 1. Local PC */}
        <div className="px-4 py-3 space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 lg:gap-4 items-start">
            {/* Left: Identity + status + age + workload count */}
            <div className="lg:col-span-3 space-y-1 min-w-0">
              <div className="flex items-center justify-between lg:justify-start gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{
                      backgroundColor:
                        pcFresh.level === "stale"
                          ? "var(--danger)"
                          : pcActiveCount > 0
                            ? "var(--accent)"
                            : "var(--ok)",
                    }}
                  />
                  <span className="text-[13px] font-semibold text-[var(--ink)] truncate">Local PC</span>
                </div>
                <span className="mono text-[11px] text-[var(--ink-secondary)] lg:hidden">
                  {pcSummary.statusLabel}
                </span>
              </div>
              <div className="text-[11px] text-[var(--ink-muted)]">RTX 3070 8 GB · 64 GB RAM</div>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] mono text-[var(--ink-dim)]">
                <span style={{ color: FRESH_TONE[pcFresh.level] }}>
                  {pcTsMs !== null ? formatAgeMs(pcTsMs, nowMs) : pcFresh.label}
                </span>
                <span>·</span>
                <span className={pcActiveCount > 0 ? "text-[var(--ink)] font-medium" : ""}>
                  {pcActiveCount > 0
                    ? `${pcActiveCount} active job${pcActiveCount === 1 ? "" : "s"}`
                    : pcSummary.statusLabel}
                </span>
              </div>
            </div>

            {/* Middle/Right: Identical thin proportional usage bars + crisp footer line */}
            <div className="lg:col-span-9 space-y-2 min-w-0">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <UsageBar
                  label="GPU Util"
                  valueText={formatInt(pcSummary.gpuUtilPct, "%")}
                  pct={pcSummary.gpuUtilPct}
                  warnAt={90}
                  dangerAt={99}
                />
                <UsageBar
                  label="VRAM"
                  valueText={
                    pcSummary.vramUsedGib !== null
                      ? `${pcSummary.vramUsedGib.toFixed(1)} / ${pcSummary.vramTotalGib.toFixed(1)} GB`
                      : "—"
                  }
                  pct={pcSummary.vramPct}
                  warnAt={85}
                  dangerAt={95}
                />
                <UsageBar
                  label="Host RAM"
                  valueText={
                    pcSummary.ramUsedGib !== null
                      ? `${Math.round(pcSummary.ramUsedGib)} / ${Math.round(pcSummary.ramTotalGib)} GB`
                      : "—"
                  }
                  pct={pcSummary.ramPct}
                  warnAt={82}
                  dangerAt={90}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] mono text-[var(--ink-muted)]">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                  <span className={pcTempClass}>
                    {formatInt(pcSummary.tempC, "°C")}
                    {pcSummary.fanPct !== null ? ` · ${formatInt(pcSummary.fanPct, "%")} fan` : ""}
                  </span>
                  <span>·</span>
                  <span>{formatNum(pcSummary.powerW, 0, " W")}</span>
                  {pc.gpu.clockMhz !== null ? (
                    <>
                      <span>·</span>
                      <span>{formatInt(pc.gpu.clockMhz, " MHz")}</span>
                    </>
                  ) : null}
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-[var(--ink-dim)]">Guard &le;80°C · &ge;8 GB RAM free</span>
                  {showLogs ? (
                    <button
                      type="button"
                      onClick={() => toggleDrawer("pc")}
                      className="text-[var(--accent-bright)] hover:underline cursor-pointer"
                    >
                      {openDrawer.pc ? "Hide logs" : "Show logs"}
                    </button>
                  ) : null}
                </div>
              </div>
            </div>
          </div>

          {showLogs && openDrawer.pc ? (
            <div className="pt-2.5 border-t border-[var(--rule)] grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="space-y-1.5 min-w-0">
                <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                  Active processes ({pc.procs.length})
                </div>
                {pc.procs.length === 0 ? (
                  <p className="text-xs mono text-[var(--ink-muted)]">No active inference or build processes.</p>
                ) : (
                  <div className="overflow-x-auto border border-[var(--rule)] rounded-md">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-[var(--rule)] bg-[var(--surface-elevated)] text-[var(--ink-muted)] mono">
                          <th className="py-1.5 px-2.5 font-medium">Process</th>
                          <th className="py-1.5 px-2 font-medium text-right">RAM</th>
                          <th className="py-1.5 px-2 font-medium text-right">Age</th>
                          <th className="py-1.5 px-2.5 font-medium">Command</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--rule)] mono">
                        {pc.procs.map((p, i) => (
                          <tr key={`${p.name}-${i}`}>
                            <td className="py-1.5 px-2.5 whitespace-nowrap text-[var(--ink)]">{p.name}</td>
                            <td className="py-1.5 px-2 text-right whitespace-nowrap">{p.ramMb} MB</td>
                            <td className="py-1.5 px-2 text-right whitespace-nowrap text-[var(--ink-muted)]">
                              {formatDurationS(p.ageS)}
                            </td>
                            <td className="py-1.5 px-2.5 text-[var(--ink-muted)] break-all">{p.cmd}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                    Latest log {pc.latestLog ? `(${pc.latestLog.name})` : ""}
                  </span>
                  {pc.latestLog ? (
                    <span className="text-[11px] mono text-[var(--ink-dim)]">
                      {formatDurationS(pc.latestLog.ageS)} old
                    </span>
                  ) : null}
                </div>
                {pc.latestLog && pc.latestLog.lines.length > 0 ? (
                  <div className="space-y-1 min-w-0">
                    {pcLogSummary ? (
                      <p className="text-[11px] mono text-[var(--ink-secondary)] break-words">
                        Latest: {pcLogSummary}
                      </p>
                    ) : null}
                    <pre className="p-2.5 rounded-md bg-[var(--surface-subtle)] border border-[var(--rule)] text-[11px] mono text-[var(--ink-secondary)] overflow-x-auto whitespace-pre-wrap break-words leading-relaxed max-h-44">
                      {pc.latestLog.lines.join("\n")}
                    </pre>
                  </div>
                ) : (
                  <p className="text-xs mono text-[var(--ink-muted)]">No recent benchmark log lines.</p>
                )}
              </div>
            </div>
          ) : null}
        </div>

        {/* 2. Google Colab (Cloud GPUs + Credits / CU Budget) */}
        <div className="px-4 py-3 space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 lg:gap-4 items-start">
            {/* Left: Identity + status + age + active GPUs */}
            <div className="lg:col-span-3 space-y-1 min-w-0">
              <div className="flex items-center justify-between lg:justify-start gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{
                      backgroundColor:
                        colabActiveCount > 0 ? "var(--ok)" : colabFresh.level === "stale" ? "var(--warn)" : "var(--ink-dim)",
                    }}
                  />
                  <span className="text-[13px] font-semibold text-[var(--ink)] truncate">Google Colab</span>
                </div>
                <span className="mono text-[11px] text-[var(--ink-secondary)] lg:hidden">
                  {credits.gpuChipSummary}
                </span>
              </div>
              <div className="text-[11px] text-[var(--ink-muted)]">Cloud GPUs · {credits.gpuChipSummary}</div>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] mono text-[var(--ink-dim)]">
                <span style={{ color: FRESH_TONE[colabFresh.level] }}>
                  {colabTsMs !== null
                    ? formatAgeMs(colabTsMs, nowMs)
                    : colabResolved.fromHistoryFallback
                      ? "latest D1"
                      : colabFresh.label}
                </span>
                <span>·</span>
                <span className={colabActiveCount > 0 ? "text-[var(--ok)] font-medium" : ""}>
                  {colabActiveCount > 0
                    ? `${colabActiveCount} active GPU${colabActiveCount === 1 ? "" : "s"}`
                    : "Standby"}
                </span>
              </div>
            </div>

            {/* Middle/Right: Clean Credits/CU Budget bar + Burn & Runway + GCP free credit standby */}
            <div className="lg:col-span-9 space-y-2 min-w-0">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="sm:col-span-2">
                  <UsageBar
                    label={`CU Budget (${credits.planBudgetLabel})`}
                    valueText={credits.remainingLabel}
                    pct={credits.remainingPct}
                    forceTone={cuBarTone}
                    valueToneClass={
                      credits.remainingPct !== null && credits.remainingPct <= 15
                        ? "text-[var(--warn)]"
                        : "text-[var(--ink)]"
                    }
                  />
                </div>
                <UsageBar
                  label="Current Burn"
                  valueText={
                    credits.isBurning
                      ? `${credits.burnLabel} · ${credits.runwayShortLabel}`
                      : "0 CU/h · Standby"
                  }
                  pct={credits.isBurning ? Math.min(100, Math.round((credits.burnRateCuPerHr / 25) * 100)) : 0}
                  warnAt={70}
                  dangerAt={95}
                  forceTone={credits.isBurning ? "var(--cyan)" : "var(--ink-dim)"}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] mono text-[var(--ink-muted)]">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                  <span className="text-[var(--ok)] font-medium">{credits.outOfPocketLabel}</span>
                  <span>·</span>
                  <span>GCP standby: {credits.gcpCreditShortLabel}</span>
                </div>
                {showLogs ? (
                  <button
                    type="button"
                    onClick={() => toggleDrawer("colab")}
                    className="text-[var(--accent-bright)] hover:underline cursor-pointer"
                  >
                    {openDrawer.colab ? "Hide sessions" : "Show sessions"}
                  </button>
                ) : null}
              </div>
            </div>
          </div>

          {showLogs && openDrawer.colab ? (
            <div className="pt-2.5 border-t border-[var(--rule)] space-y-3">
              {colabResolved.sessions.length === 0 ? (
                <p className="text-xs mono text-[var(--ink-muted)]">
                  {colabResolved.isBurning
                    ? `Active Colab runtime burning ${credits.burnLabel} (${colabResolved.activeStage ?? "syncing logs"}).`
                    : "0 active Colab GPU sessions right now."}
                </p>
              ) : (
                <div className="overflow-x-auto border border-[var(--rule)] rounded-md">
                  <table className="w-full text-left text-xs mono">
                    <thead>
                      <tr className="border-b border-[var(--rule)] bg-[var(--surface-elevated)] text-[10.5px] text-[var(--ink-dim)]">
                        <th className="py-1.5 px-2.5 font-medium">Session</th>
                        <th className="py-1.5 px-2 font-medium">Status</th>
                        <th className="py-1.5 px-2 font-medium">GPU</th>
                        <th className="py-1.5 px-2.5 font-medium">Stage</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--rule)]">
                      {colabResolved.sessions.map((s) => (
                        <tr key={s.name}>
                          <td className="py-1.5 px-2.5 text-[var(--ink)] whitespace-nowrap">{s.name}</td>
                          <td className="py-1.5 px-2 whitespace-nowrap">
                            <span className={s.running ? "text-[var(--ok)] font-semibold" : "text-[var(--ink-muted)]"}>
                              {s.running ? "Running" : "Idle"}
                            </span>
                          </td>
                          <td className="py-1.5 px-2 text-[var(--ink-secondary)] whitespace-nowrap">{s.hardware}</td>
                          <td className="py-1.5 px-2.5 text-[var(--ink-muted)] break-words">
                            {s.stage ?? (s.running ? "Active" : "—")}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {colabResolved.sessions.some((s) => s.logTail.length > 0) ? (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                  {colabResolved.sessions
                    .filter((s) => s.logTail.length > 0)
                    .map((s) => (
                      <div key={`log-${s.name}`} className="space-y-1 min-w-0">
                        <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                          {s.hardware} log ({s.name}
                          {s.stage ? ` · ${s.stage}` : ""})
                        </div>
                        <pre className="p-2.5 rounded-md bg-[var(--surface-subtle)] border border-[var(--rule)] text-[11px] mono text-[var(--ink-secondary)] overflow-x-auto whitespace-pre-wrap break-words leading-relaxed max-h-36">
                          {s.logTail.join("\n")}
                        </pre>
                      </div>
                    ))}
                </div>
              ) : colab.logTail.length > 0 ? (
                <div className="space-y-1 min-w-0">
                  <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                    Colab log {colab.logName ? `(${colab.logName})` : ""}
                  </div>
                  <pre className="p-2.5 rounded-md bg-[var(--surface-subtle)] border border-[var(--rule)] text-[11px] mono text-[var(--ink-secondary)] overflow-x-auto whitespace-pre-wrap break-words leading-relaxed max-h-36">
                    {colab.logTail.join("\n")}
                  </pre>
                </div>
              ) : null}
            </div>
          ) : null}
        </div>

        {/* 3. VPS (ssh gpu-host) */}
        <div className="px-4 py-3 space-y-3">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 lg:gap-4 items-start">
            {/* Left: Identity + status + age + workload count */}
            <div className="lg:col-span-3 space-y-1 min-w-0">
              <div className="flex items-center justify-between lg:justify-start gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{
                      backgroundColor: !vpsSummary.reachable
                        ? "var(--danger)"
                        : vpsDiskCritical
                          ? "var(--danger)"
                          : vpsDiskWarn
                            ? "var(--warn)"
                            : vpsActiveCount > 0
                              ? "var(--accent)"
                              : "var(--ok)",
                    }}
                  />
                  <span className="text-[13px] font-semibold text-[var(--ink)] truncate">VPS (ssh gpu-host)</span>
                </div>
                <span className="mono text-[11px] text-[var(--ink-secondary)] lg:hidden">
                  {vpsSummary.reachable ? vpsSummary.statusLabel : "Offline"}
                </span>
              </div>
              <div className="text-[11px] text-[var(--ink-muted)]">CPU quant &amp; KLD · /srv/qwen4</div>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] mono text-[var(--ink-dim)]">
                <span style={{ color: vpsSummary.reachable ? FRESH_TONE[vpsFresh.level] : "var(--danger)" }}>
                  {vpsTsMs !== null ? formatAgeMs(vpsTsMs, nowMs) : vpsSummary.reachable ? vpsFresh.label : "Offline"}
                </span>
                <span>·</span>
                <span className={vpsActiveCount > 0 ? "text-[var(--ink)] font-medium" : ""}>
                  {!vpsSummary.reachable
                    ? "Unreachable"
                    : vpsActiveCount > 0
                      ? `${vpsActiveCount} active job`
                      : "Idle"}
                </span>
              </div>
            </div>

            {/* Middle/Right: CPU Load + RAM + Disk bars with <20 GB warning highlight */}
            <div className="lg:col-span-9 space-y-2 min-w-0">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <UsageBar
                  label="CPU Load"
                  valueText={vpsSummary.load1m !== null ? `${vpsSummary.load1m.toFixed(2)} / 12c` : "—"}
                  pct={vpsCpuPct}
                  warnAt={80}
                  dangerAt={95}
                />
                <UsageBar
                  label="RAM"
                  valueText={
                    vpsSummary.ramUsedGib !== null && vpsSummary.ramTotalGib !== null
                      ? `${Math.round(vpsSummary.ramUsedGib)} / ${Math.round(vpsSummary.ramTotalGib)} GB`
                      : "—"
                  }
                  pct={vpsSummary.ramPct}
                  warnAt={82}
                  dangerAt={92}
                />
                <UsageBar
                  label="Disk"
                  valueText={
                    vpsDiskUsedGb !== null && vpsSummary.diskTotalGb !== null
                      ? `${Math.round(vpsDiskUsedGb)} / ${Math.round(vpsSummary.diskTotalGb)} GB`
                      : vpsSummary.diskFreeGb !== null
                        ? `${vpsSummary.diskFreeGb.toFixed(1)} GB free`
                        : "—"
                  }
                  pct={vpsSummary.diskUsedPct}
                  forceTone={vpsDiskCritical ? "var(--danger)" : vpsDiskWarn ? "var(--warn)" : undefined}
                  valueToneClass={
                    vpsDiskCritical
                      ? "text-[var(--danger)] font-semibold"
                      : vpsDiskWarn
                        ? "text-[var(--warn)] font-semibold"
                        : "text-[var(--ink)]"
                  }
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] mono text-[var(--ink-muted)]">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 min-w-0">
                  {vpsSummary.diskFreeGb !== null ? (
                    <span
                      className={
                        vpsDiskCritical
                          ? "text-[var(--danger)] font-semibold"
                          : vpsDiskWarn
                            ? "text-[var(--warn)] font-semibold"
                            : "text-[var(--ink-secondary)]"
                      }
                    >
                      {vpsDiskWarn
                        ? `Low disk: ${vpsSummary.diskFreeGb.toFixed(1)} GB free`
                        : `${vpsSummary.diskFreeGb.toFixed(1)} GB free`}
                    </span>
                  ) : null}
                  {vps.modelsGb !== null ? (
                    <>
                      <span>·</span>
                      <span>Models {formatNum(vps.modelsGb, 1, " GB")}</span>
                    </>
                  ) : null}
                  {vpsSummary.activeJobSummary ? (
                    <>
                      <span>·</span>
                      <span className="truncate">{vpsSummary.activeJobSummary}</span>
                    </>
                  ) : null}
                </div>
                {showLogs ? (
                  <button
                    type="button"
                    onClick={() => toggleDrawer("vps")}
                    className="text-[var(--accent-bright)] hover:underline cursor-pointer shrink-0"
                  >
                    {openDrawer.vps ? "Hide logs" : "Show logs"}
                  </button>
                ) : null}
              </div>
            </div>
          </div>

          {showLogs && openDrawer.vps ? (
            <div className="pt-2.5 border-t border-[var(--rule)] grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 space-y-2.5 min-w-0">
                {vps.processes.length > 0 ? (
                  <div className="overflow-x-auto border border-[var(--rule)] rounded-md">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-[var(--rule)] bg-[var(--surface-elevated)] text-[var(--ink-muted)] mono">
                          <th className="py-1.5 px-2.5 font-medium">PID</th>
                          <th className="py-1.5 px-2 font-medium text-right">CPU</th>
                          <th className="py-1.5 px-2 font-medium text-right">MEM</th>
                          <th className="py-1.5 px-2.5 font-medium">Command</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--rule)] mono">
                        {vps.processes.map((p) => (
                          <tr key={p.pid}>
                            <td className="py-1.5 px-2.5 text-[var(--ink)]">{p.pid}</td>
                            <td className="py-1.5 px-2 text-right text-[var(--accent-bright)]">{p.cpu}%</td>
                            <td className="py-1.5 px-2 text-right">{p.mem}%</td>
                            <td className="py-1.5 px-2.5 text-[var(--ink-muted)] break-all">{p.cmd}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : null}

                <div className="space-y-1 min-w-0">
                  <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                    Latest log {vps.step ? `(${vps.step})` : ""}
                  </div>
                  {vps.logTail.length > 0 ? (
                    <div className="space-y-1 min-w-0">
                      {vpsLogSummary ? (
                        <p className="text-[11px] mono text-[var(--ink-secondary)] break-words">
                          Latest: {vpsLogSummary}
                        </p>
                      ) : null}
                      <pre className="p-2.5 rounded-md bg-[var(--surface-subtle)] border border-[var(--rule)] text-[11px] mono text-[var(--ink-secondary)] overflow-x-auto whitespace-pre-wrap break-words leading-relaxed max-h-44">
                        {vps.logTail.join("\n")}
                      </pre>
                    </div>
                  ) : (
                    <p className="text-xs mono text-[var(--ink-muted)]">No VPS log lines reported.</p>
                  )}
                </div>
              </div>

              <div className="lg:col-span-5 space-y-1.5 min-w-0">
                <div className="text-[11px] font-semibold text-[var(--ink-secondary)]">
                  VPS KLD Probes ({vps.results.length})
                </div>
                {vps.results.length === 0 ? (
                  <p className="text-xs mono text-[var(--ink-muted)]">
                    Live probe list empty (verified KLD results synced via D1 agent_runs &amp; STATE.md).
                  </p>
                ) : (
                  <div className="max-h-48 overflow-y-auto border border-[var(--rule)] rounded-md">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-[var(--surface-elevated)]">
                        <tr className="border-b border-[var(--rule)] text-[var(--ink-muted)] mono">
                          <th className="py-1.5 px-2.5 font-medium">Probe</th>
                          <th className="py-1.5 px-2 font-medium text-right">KLD</th>
                          <th className="py-1.5 px-2.5 font-medium text-right">Top-p</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--rule)] mono">
                        {[...vps.results]
                          .sort((a, b) => a.kld - b.kld)
                          .map((r) => (
                            <tr key={r.label}>
                              <td className="py-1.5 px-2.5 text-[var(--ink)]">{r.label}</td>
                              <td className="py-1.5 px-2 text-right">{r.kld.toFixed(5)}</td>
                              <td className="py-1.5 px-2.5 text-right">
                                {r.top !== null ? `${r.top.toFixed(2)}%` : "—"}
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
