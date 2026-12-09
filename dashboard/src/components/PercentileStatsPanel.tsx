import { useMemo, useState } from "react";
import { formatInt, formatMilestoneBase, formatNum } from "@/lib/format";
import { computeTelemetryPercentiles, type PercentileScope, type PercentileSummary } from "@/lib/percentiles";
import type { BenchmarkRun, ChatTimingRun, InferenceEvent, TimeRange } from "@/lib/schema";

interface Props {
  inferenceEvents?: readonly InferenceEvent[];
  chatTimings?: readonly ChatTimingRun[];
  runs?: readonly BenchmarkRun[];
  defaultScope?: PercentileScope;
  defaultRange?: TimeRange;
  showBenchScope?: boolean;
  compact?: boolean;
}

const WINDOW_OPTIONS: ReadonlyArray<{ id: TimeRange; label: string }> = [
  { id: "24h", label: "24h" },
  { id: "7d", label: "7d" },
  { id: "all", label: "All" },
];

interface MetricRowSpec {
  id: string;
  label: string;
  summary: PercentileSummary;
  format: (v: number | null) => string;
  note: string;
  lowerIsBetter: boolean;
}

function formatSec(v: number | null): string {
  return formatNum(v, 2, "s");
}

function formatTps(v: number | null): string {
  return formatNum(v, 1);
}

function formatPrefillTps(v: number | null): string {
  return formatInt(v);
}

export function PercentileStatsPanel({
  inferenceEvents = [],
  chatTimings = [],
  runs = [],
  defaultScope = "all",
  defaultRange = "all",
  showBenchScope = true,
  compact = false,
}: Props) {
  const [range, setRange] = useState<TimeRange>(defaultRange);
  const [scope, setScope] = useState<PercentileScope>(defaultScope);
  const [modelFilter, setModelFilter] = useState<string>("all");

  const report = useMemo(
    () =>
      computeTelemetryPercentiles({
        inferenceEvents,
        chatTimings,
        runs,
        range,
        modelFilter,
        scope,
      }),
    [inferenceEvents, chatTimings, runs, range, modelFilter, scope],
  );

  const scopeOptions: ReadonlyArray<{ id: PercentileScope; label: string }> = showBenchScope
    ? [
        { id: "all", label: "All turns" },
        { id: "cold", label: "Cold" },
        { id: "warm", label: "Warm" },
        { id: "bench", label: "Bench" },
      ]
    : [
        { id: "all", label: "All turns" },
        { id: "cold", label: "Cold" },
        { id: "warm", label: "Warm" },
      ];

  const rows: MetricRowSpec[] = [
    {
      id: "load",
      label: scope === "all" ? "Load time (cold)" : "Load time",
      summary: report.loadS,
      format: formatSec,
      note: scope === "warm" ? "warm cached ready" : "target <1.0s",
      lowerIsBetter: true,
    },
    {
      id: "prefill-s",
      label: "Prefill latency",
      summary: report.prefillS,
      format: formatSec,
      note: "prompt eval duration",
      lowerIsBetter: true,
    },
    {
      id: "prefill-tps",
      label: "Prefill throughput",
      summary: report.prefillTps,
      format: formatPrefillTps,
      note: "tok/s · proven 2,012",
      lowerIsBetter: false,
    },
    {
      id: "first-reasoning",
      label: "First reasoning (engine)",
      summary: report.firstReasoningS,
      format: formatSec,
      note: "xhigh engine TTFT",
      lowerIsBetter: true,
    },
    ...(scope !== "bench" && report.reliability.retriedTurns > 0
      ? [
          {
            id: "user-perceived-ttft",
            label: "User-perceived TTFT (incl. retries)",
            summary: report.userPerceivedTtftS,
            format: formatSec,
            note: `${report.reliability.retriedTurns} retried (+${report.reliability.totalRetryWaitS.toFixed(1)}s wait)`,
            lowerIsBetter: true,
          },
        ]
      : []),
    {
      id: "first-tool",
      label: "First tool / answer",
      summary: report.firstToolS,
      format: formatSec,
      note: "proven 12.8s cold",
      lowerIsBetter: true,
    },
    {
      id: "wall",
      label: "Total turn (engine wall)",
      summary: report.wallS,
      format: formatSec,
      note: "end-to-end engine time",
      lowerIsBetter: true,
    },
    ...(scope !== "bench" && report.reliability.retriedTurns > 0
      ? [
          {
            id: "user-perceived-wall",
            label: "User-perceived wall (incl. retries)",
            summary: report.userPerceivedWallS,
            format: formatSec,
            note: "real client wait + turn",
            lowerIsBetter: true,
          },
        ]
      : []),
    {
      id: "decode-tps",
      label: "Decode throughput",
      summary: report.decodeTps,
      format: formatTps,
      note: "tok/s · target 150+",
      lowerIsBetter: false,
    },
  ];

  const visibleRows = compact && scope === "bench" ? rows.filter((r) => r.summary.n > 0) : rows;
  const scopeLabel =
    scope === "bench"
      ? `${report.benchCount} bench run${report.benchCount === 1 ? "" : "s"}`
      : `${report.turnCount} ok turn${report.turnCount === 1 ? "" : "s"}`;
  const failedBreakdown = Object.entries(report.reliability.statusCounts)
    .filter(([status]) => status.toLowerCase() !== "completed")
    .map(([status, count]) => `${count}× ${status}`)
    .join(", ");

  return (
    <section className="panel overflow-hidden">
      <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-subtle)] flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
              Latency &amp; Throughput Percentiles
            </h2>
            <span className="mono text-[11px] text-[var(--ink-muted)]">
              {scopeLabel} · {range === "all" ? "all history" : range} · Detroit EST
              {modelFilter !== "all" ? ` · ${formatMilestoneBase({ model: modelFilter })}` : ""}
            </span>
            {scope !== "bench" && report.reliability.failedCount > 0 ? (
              <span
                className="mono text-[11px] text-[var(--danger)] font-medium"
                title={failedBreakdown}
              >
                · {report.reliability.successRatePct !== null ? `${report.reliability.successRatePct.toFixed(1)}% ok · ` : ""}
                {report.reliability.failedCount} failed ({failedBreakdown})
              </span>
            ) : null}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px] mono">
          <div
            className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] p-0.5"
            role="group"
            aria-label="Percentile scope"
          >
            {scopeOptions.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setScope(opt.id)}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  scope === opt.id
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div
            className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] p-0.5"
            role="group"
            aria-label="Percentile time window"
          >
            {WINDOW_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setRange(opt.id)}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  range === opt.id
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {report.availableModels.length > 1 ? (
            <select
              aria-label="Filter percentiles by model or checkpoint"
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
              className="px-2 py-1 rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] text-[var(--ink)] text-[11px] mono max-w-[170px] cursor-pointer focus:outline-none focus:border-[var(--accent)]"
            >
              <option value="all">All models</option>
              {report.availableModels.map((m) => (
                <option key={m} value={m}>
                  {formatMilestoneBase({ model: m })} ({m})
                </option>
              ))}
            </select>
          ) : null}
        </div>
      </div>

      {report.sampleCount === 0 ? (
        <div className="px-4 py-5 text-xs mono text-[var(--ink-muted)] flex flex-wrap items-center justify-between gap-2">
          <span>
            No samples in the {range === "all" ? "all-history" : range} window for this filter.
          </span>
          {range !== "all" || modelFilter !== "all" ? (
            <button
              type="button"
              onClick={() => {
                setRange("all");
                setModelFilter("all");
              }}
              className="px-2 py-0.5 rounded border border-[var(--rule-strong)] bg-[var(--surface-elevated)] text-[var(--ink)] hover:border-[var(--accent)] cursor-pointer"
            >
              Reset filters
            </button>
          ) : null}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--rule)] text-[11px] text-[var(--ink-dim)] mono">
                <th className="py-1.5 px-3 sm:px-4 font-medium">Metric</th>
                <th className="py-1.5 px-2 font-medium text-right">n</th>
                <th className="py-1.5 px-2.5 font-medium text-right">p50</th>
                <th className="py-1.5 px-2.5 font-medium text-right">p95</th>
                <th className="py-1.5 px-2.5 font-medium text-right">p99</th>
                <th className="py-1.5 px-2.5 font-medium text-right hidden sm:table-cell">Min – Max</th>
                <th className="py-1.5 px-3 sm:px-4 font-medium text-right hidden md:table-cell">Reference</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rule)] mono">
              {visibleRows.map((row) => {
                const { summary } = row;
                const tailElevated =
                  row.lowerIsBetter &&
                  summary.p50 !== null &&
                  summary.p99 !== null &&
                  summary.p50 > 0 &&
                  summary.p99 >= summary.p50 * 2.2;
                return (
                  <tr key={row.id} className="hover:bg-[var(--surface-elevated)]/60">
                    <td className="py-1.5 px-3 sm:px-4 font-sans font-medium text-[var(--ink)] whitespace-nowrap">
                      {row.label}
                    </td>
                    <td className="py-1.5 px-2 text-right text-[var(--ink-dim)]">{summary.n}</td>
                    <td className="py-1.5 px-2.5 text-right font-semibold text-[var(--ink)]">
                      {row.format(summary.p50)}
                    </td>
                    <td className="py-1.5 px-2.5 text-right text-[var(--ink-secondary)]">
                      {row.format(summary.p95)}
                    </td>
                    <td
                      className={`py-1.5 px-2.5 text-right ${
                        tailElevated ? "text-[var(--warn)] font-semibold" : "text-[var(--ink-secondary)]"
                      }`}
                    >
                      {row.format(summary.p99)}
                    </td>
                    <td className="py-1.5 px-2.5 text-right text-[var(--ink-muted)] hidden sm:table-cell whitespace-nowrap">
                      {summary.n > 0 ? `${row.format(summary.min)} – ${row.format(summary.max)}` : "—"}
                    </td>
                    <td className="py-1.5 px-3 sm:px-4 text-right text-[11px] text-[var(--ink-dim)] hidden md:table-cell whitespace-nowrap">
                      {row.note}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
