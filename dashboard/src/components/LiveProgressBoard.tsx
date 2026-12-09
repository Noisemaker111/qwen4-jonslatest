import { Link } from "@tanstack/react-router";
import { useMemo } from "react";
import { formatAgeMs, formatDetroitTime } from "@/lib/format";
import { deriveLiveProgressItems, type LiveProgressItem, type ProgressHostKind, type ProgressStatus } from "@/lib/progress";
import type { HistoryPoint, TelemetrySnapshot } from "@/lib/schema";

interface Props {
  data: TelemetrySnapshot;
  history?: readonly HistoryPoint[];
  nowMs: number;
  showFleetLink?: boolean;
}

const HOST_LABEL_TONE: Record<ProgressHostKind, string> = {
  colab: "text-[var(--violet)]",
  pc: "text-[var(--accent-bright)]",
  vps: "text-[var(--ink-secondary)]",
};

function statusStyles(status: ProgressStatus): { text: string; dot: string; bar: string } {
  switch (status) {
    case "running":
      return { text: "text-[var(--ok)]", dot: "var(--ok)", bar: "var(--accent)" };
    case "building":
      return { text: "text-[var(--accent-bright)]", dot: "var(--accent)", bar: "var(--accent)" };
    case "done":
      return { text: "text-[var(--ok)]", dot: "var(--ok)", bar: "var(--ok)" };
    case "error":
    case "offline":
      return { text: "text-[var(--danger)]", dot: "var(--danger)", bar: "var(--danger)" };
    case "ready":
      return { text: "text-[var(--ok)]", dot: "var(--ok)", bar: "var(--ok)" };
    default:
      return { text: "text-[var(--ink-muted)]", dot: "var(--ink-dim)", bar: "var(--ink-dim)" };
  }
}

function ProgressRow({ item }: { item: LiveProgressItem }) {
  const tone = statusStyles(item.status);
  const isActive = item.status === "running" || item.status === "building" || item.status === "error";
  const showBar = isActive || item.status === "done";
  const pctClamped = item.progressPct !== null ? Math.min(100, Math.max(0, Math.round(item.progressPct))) : null;

  return (
    <div className="px-4 py-2.5 hover:bg-[var(--surface-elevated)]/60 transition-colors space-y-1.5">
      {/* Row 1: Host label + Plain-English Title + Status & Freshness */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 min-w-0 flex-1">
          <span className={`text-[11px] mono font-semibold shrink-0 ${HOST_LABEL_TONE[item.host]}`}>
            {item.hostBadge}
          </span>
          <h3 className="text-[13px] font-semibold text-[var(--ink)] leading-snug break-words">
            {item.title}
          </h3>
        </div>

        <div className="flex items-center gap-2 shrink-0 text-[11px] mono">
          <span className={`inline-flex items-center gap-1.5 font-medium ${tone.text}`}>
            <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ backgroundColor: tone.dot }} />
            {item.statusLabel}
          </span>
          {item.updatedLabel ? (
            <span className="text-[var(--ink-dim)] whitespace-nowrap">· {item.updatedLabel}</span>
          ) : null}
        </div>
      </div>

      {/* Row 2: Determinate % Bar or Active Indeterminate Pulse */}
      {showBar ? (
        <div className="flex items-center gap-3">
          <div className="h-1.5 flex-1 rounded-full bg-[var(--surface-subtle)] overflow-hidden relative">
            {pctClamped !== null ? (
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{
                  width: `${Math.max(pctClamped, 2)}%`,
                  backgroundColor: pctClamped >= 100 ? "var(--ok)" : tone.bar,
                }}
              />
            ) : item.status === "error" ? (
              <div className="h-full w-full rounded-full bg-[var(--danger)]/45" />
            ) : (
              <div
                className="h-full rounded-full progress-indeterminate-bar"
                style={{ backgroundColor: tone.bar }}
              />
            )}
          </div>
          <span className="mono text-[11.5px] font-semibold text-[var(--ink)] w-11 text-right shrink-0">
            {pctClamped !== null ? `${pctClamped}%` : item.status === "error" ? "Err" : "Live"}
          </span>
        </div>
      ) : null}

      {/* Row 3: Stage Label + Live Metric / Step / ETA */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-0.5 text-xs">
        <span className="text-[var(--ink-secondary)] leading-relaxed break-words">{item.stageLabel}</span>
        {item.liveMetric ? (
          <span className="mono text-[11px] font-medium text-[var(--ink)] break-words">
            {item.liveMetric}
          </span>
        ) : null}
      </div>
    </div>
  );
}

export function LiveProgressBoard({ data, history = [], nowMs, showFleetLink = false }: Props) {
  const report = useMemo(
    () => deriveLiveProgressItems(data, { history, nowMs }),
    [data, history, nowMs],
  );

  // UnifiedSystemsPanel already displays standby/idle hosts, so focus LiveProgressBoard on active/recent jobs
  const jobRows = report.items.filter(
    (it) => it.status === "running" || it.status === "building" || it.status === "error" || it.status === "done",
  );

  return (
    <section className="panel overflow-hidden">
      <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 min-w-0">
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">Active Workloads</h2>
          <span
            className={`mono text-[11px] font-medium ${
              report.activeCount > 0 ? "text-[var(--ok)]" : "text-[var(--ink-muted)]"
            }`}
          >
            {report.activeCount > 0 ? `${report.activeCount} running` : "No active jobs"}
          </span>
        </div>

        <div className="flex items-center gap-3 text-[11px] mono text-[var(--ink-muted)] shrink-0">
          {data.meta.source !== "baseline" ? (
            <span>
              {formatDetroitTime(data.meta.receivedAtMs)} EST · {formatAgeMs(data.meta.receivedAtMs, nowMs)}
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

      {jobRows.length === 0 ? (
        <div className="px-4 py-3 text-xs mono text-[var(--ink-muted)]">
          All hosts standing by — ready for local inference, Colab GPU jobs, or VPS KLD runs.
        </div>
      ) : (
        <div className="divide-y divide-[var(--rule)]">
          {jobRows.map((item) => (
            <ProgressRow key={item.id} item={item} />
          ))}
        </div>
      )}
    </section>
  );
}
