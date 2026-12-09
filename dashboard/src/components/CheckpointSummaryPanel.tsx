import { Link } from "@tanstack/react-router";
import { useMemo, useState } from "react";
import {
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatNum } from "@/lib/format";
import { deriveCheckpointSeries, type CheckpointDecodePoint, type CheckpointLatencyPoint, type CheckpointNormalizedPoint } from "@/lib/checkpoints";
import { computeTelemetryPercentiles, type PercentileScope, type PercentileSummary } from "@/lib/percentiles";
import type { QualityFrontierPoint } from "@/lib/quality";
import type { AgentRun, InferenceEvent, TelemetrySnapshot } from "@/lib/schema";
import { QUALITY_BAR_LABEL, QUALITY_KLD_BAR } from "@/lib/goal";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";
import { qualityBarFill, qualityBarStatus } from "./QualityFrontierChart";

interface Props {
  data: TelemetrySnapshot;
  agentRuns?: readonly AgentRun[];
  inferenceEvents?: readonly InferenceEvent[];
}

type MetricTab = "decode" | "latency" | "quality" | "all";

const METRIC_TABS: ReadonlyArray<{ id: MetricTab; label: string }> = [
  { id: "decode", label: "Decode tok/s" },
  { id: "latency", label: "Latencies (s)" },
  { id: "quality", label: "Quality (KLD)" },
  { id: "all", label: "All-in-One" },
];

const SCOPE_OPTIONS: ReadonlyArray<{ id: Exclude<PercentileScope, "bench">; label: string }> = [
  { id: "all", label: "All" },
  { id: "cold", label: "Cold" },
  { id: "warm", label: "Warm" },
];

function DecodeChartTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: CheckpointDecodePoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono max-w-[280px]">
      <div className="flex items-center justify-between gap-3 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{pt.shortLabel}</span>
        <span className={pt.isLatest ? "text-[var(--ok)] font-semibold" : "text-[var(--ink-muted)]"}>
          {pt.isLatest ? "Latest" : pt.isObliteratus4Bit ? "4-bit OBL" : "2-bit IQ2"}
        </span>
      </div>
      <div className="text-[11px] font-sans text-[var(--ink-secondary)] mb-1 leading-snug">{pt.title}</div>
      <div className="flex items-center justify-between gap-4 text-[11px]">
        <span className="text-[var(--ink-muted)]">Decode</span>
        <span className="font-semibold text-[var(--accent-bright)]">{pt.decodeTps.toFixed(1)} tok/s</span>
      </div>
      <div className="text-[10px] text-[var(--ink-dim)] mt-1 pt-1 border-t border-[var(--rule)]">
        {pt.note} · {pt.sourceRef}
      </div>
    </div>
  );
}

function LatencyChartTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: CheckpointLatencyPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono max-w-[290px]">
      <div className="font-semibold text-[var(--ink)] border-b border-[var(--rule)] pb-1 mb-1">{pt.shortLabel}</div>
      <div className="text-[11px] font-sans text-[var(--ink-secondary)] mb-1.5 leading-snug">{pt.title}</div>
      <div className="space-y-0.5 text-[11px]">
        {pt.loadS !== null ? (
          <div className="flex justify-between gap-4">
            <span className="text-[var(--ink-muted)]">Cold load</span>
            <span style={{ color: CHART_COLORS.blue }} className="font-semibold">
              {pt.loadS.toFixed(2)} s
            </span>
          </div>
        ) : null}
        {pt.prefillS !== null ? (
          <div className="flex justify-between gap-4">
            <span className="text-[var(--ink-muted)]">Prompt prefill</span>
            <span style={{ color: CHART_COLORS.amber }} className="font-semibold">
              {pt.prefillS.toFixed(2)} s
            </span>
          </div>
        ) : null}
        {pt.firstToolS !== null ? (
          <div className="flex justify-between gap-4">
            <span className="text-[var(--ink-muted)]">First tool</span>
            <span style={{ color: CHART_COLORS.violet }} className="font-semibold">
              {pt.firstToolS.toFixed(2)} s
            </span>
          </div>
        ) : null}
        {pt.newChatS !== null ? (
          <div className="flex justify-between gap-4">
            <span className="text-[var(--ink-muted)]">New-chat 1st tok</span>
            <span style={{ color: CHART_COLORS.emerald }} className="font-semibold">
              {pt.newChatS.toFixed(2)} s
            </span>
          </div>
        ) : null}
      </div>
      <div className="text-[10px] text-[var(--ink-dim)] mt-1 pt-1 border-t border-[var(--rule)]">{pt.sourceRef}</div>
    </div>
  );
}

function QualityMiniTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: QualityFrontierPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono max-w-[270px]">
      <div className="font-semibold text-[var(--ink)] border-b border-[var(--rule)] pb-1 mb-1">{pt.label}</div>
      <div className="space-y-0.5 text-[11px]">
        <div className="flex justify-between gap-4">
          <span className="text-[var(--ink-muted)]">Mean KLD</span>
          <span className="font-semibold text-[var(--ink)]">{pt.kld > 0 ? pt.kld.toFixed(4) : "—"}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-[var(--ink-muted)]">Same top-p</span>
          <span className="text-[var(--ink)]">{pt.sameTopP.toFixed(2)}%</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-[var(--ink-muted)]">Goal {QUALITY_BAR_LABEL}</span>
          <span className="text-[var(--ink)]">{qualityBarStatus(pt)}</span>
        </div>
      </div>
      <div className="text-[10px] text-[var(--ink-dim)] mt-1 pt-1 border-t border-[var(--rule)]">{pt.source}</div>
    </div>
  );
}

function NormalizedTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: CheckpointNormalizedPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono max-w-[290px]">
      <div className="font-semibold text-[var(--ink)] border-b border-[var(--rule)] pb-1 mb-1">{pt.shortLabel}</div>
      <div className="text-[11px] font-sans text-[var(--ink-secondary)] mb-1.5 leading-snug">{pt.title}</div>
      <div className="space-y-0.5 text-[11px]">
        <div className="flex justify-between gap-4">
          <span style={{ color: CHART_COLORS.blue }}>Decode (goal 150)</span>
          <span className="text-[var(--ink)]">
            {pt.decodeTps !== null ? `${pt.decodeTps.toFixed(1)} tok/s (${pt.decodePct}%)` : "—"}
          </span>
        </div>
        <div className="flex justify-between gap-4">
          <span style={{ color: CHART_COLORS.amber }}>Load (goal 1.0s)</span>
          <span className="text-[var(--ink)]">
            {pt.loadS !== null ? `${pt.loadS.toFixed(2)}s (${pt.loadPct}%)` : "—"}
          </span>
        </div>
        <div className="flex justify-between gap-4">
          <span style={{ color: CHART_COLORS.violet }}>Prefill (goal 4.0s)</span>
          <span className="text-[var(--ink)]">
            {pt.prefillS !== null ? `${pt.prefillS.toFixed(2)}s (${pt.prefillPct}%)` : "—"}
          </span>
        </div>
        <div className="flex justify-between gap-4">
          <span style={{ color: CHART_COLORS.emerald }}>Quality (goal {QUALITY_BAR_LABEL})</span>
          <span className="text-[var(--ink)]">
            {pt.kld !== null && pt.kld > 0 ? `KLD ${pt.kld.toFixed(4)} (${pt.qualityPct}%)` : "—"}
          </span>
        </div>
      </div>
    </div>
  );
}

interface PercentileRowSpec {
  id: string;
  label: string;
  summary: PercentileSummary;
  format: (v: number | null) => string;
  lowerIsBetter: boolean;
}

export function CheckpointSummaryPanel({
  data,
  agentRuns = [],
  inferenceEvents = [],
}: Props) {
  const [tab, setTab] = useState<MetricTab>("decode");
  const [scope, setScope] = useState<Exclude<PercentileScope, "bench">>("all");

  const series = useMemo(() => deriveCheckpointSeries(data, agentRuns), [data, agentRuns]);
  const pctReport = useMemo(
    () =>
      computeTelemetryPercentiles({
        inferenceEvents,
        chatTimings: data.pc.chatTimings ?? [],
        runs: data.pc.runs,
        range: "all",
        scope,
      }),
    [inferenceEvents, data.pc.chatTimings, data.pc.runs, scope],
  );

  const percentileRows: PercentileRowSpec[] = [
    {
      id: "decode",
      label: "Decode Speed",
      summary: pctReport.decodeTps,
      format: (v) => formatNum(v, 1, " tok/s"),
      lowerIsBetter: false,
    },
    {
      id: "load",
      label: "Cold Load",
      summary: pctReport.loadS,
      format: (v) => formatNum(v, 2, "s"),
      lowerIsBetter: true,
    },
    {
      id: "prefill",
      label: "Prompt Prefill",
      summary: pctReport.prefillS,
      format: (v) => formatNum(v, 2, "s"),
      lowerIsBetter: true,
    },
    {
      id: "first-reasoning",
      label: "First Reasoning",
      summary: pctReport.firstReasoningS,
      format: (v) => formatNum(v, 2, "s"),
      lowerIsBetter: true,
    },
    {
      id: "first-tool",
      label: "First Tool",
      summary: pctReport.firstToolS,
      format: (v) => formatNum(v, 2, "s"),
      lowerIsBetter: true,
    },
    {
      id: "total-turn",
      label: "Total Turn",
      summary: pctReport.wallS,
      format: (v) => formatNum(v, 2, "s"),
      lowerIsBetter: true,
    },
  ];

  const highlightParts = [
    series.highlights.decodeGainLabel ? `A/B ${series.highlights.decodeGainLabel}` : null,
    series.highlights.coldLoadBestLabel,
    series.highlights.newChatBestLabel,
    series.highlights.bestQualityLabel,
  ].filter((x): x is string => Boolean(x));

  const maxDecodeVal = Math.max(165, ...series.decodePoints.map((p) => Math.ceil(p.decodeTps / 20) * 20));

  return (
    <section className="panel overflow-hidden">
      {/* Header */}
      <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
            <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
              Checkpoints &amp; Turn Percentiles
            </h2>
            <span className="text-[11px] mono text-[var(--ink-muted)]">
              {series.decodePoints.length} checkpoints · {pctReport.turnCount} measured turns · Detroit EST
            </span>
          </div>
          {highlightParts.length > 0 ? (
            <div className="text-[11px] mono text-[var(--ink-secondary)] mt-0.5 truncate">
              {highlightParts.join(" · ")}
            </div>
          ) : null}
        </div>

        <Link to="/history" className="text-xs mono text-[var(--accent-bright)] hover:underline whitespace-nowrap">
          Full analytics →
        </Link>
      </div>

      {/* Two tightly integrated columns on xl+, stacked cleanly on phone */}
      <div className="grid grid-cols-1 xl:grid-cols-12 divide-y xl:divide-y-0 xl:divide-x divide-[var(--rule)]">
        {/* Part A: Small Checkpoint Progress Chart */}
        <div className="xl:col-span-7 p-4 space-y-3 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              className="inline-flex flex-wrap rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono"
              role="group"
              aria-label="Checkpoint metric view"
            >
              {METRIC_TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(t.id)}
                  className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                    tab === t.id
                      ? "bg-[var(--accent)] text-white font-medium"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <span className="text-[10.5px] mono text-[var(--ink-dim)]">
              {tab === "decode"
                ? "Blue = 4-bit OBL · Slate = 2-bit IQ2"
                : tab === "latency"
                  ? "Lower is better (seconds)"
                  : tab === "quality"
                    ? `Mean KLD · dashed = goal ${QUALITY_BAR_LABEL}`
                    : "% of goal (100% = met)"}
            </span>
          </div>

          <div className="h-[220px] w-full">
            {tab === "decode" ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={series.decodePoints} margin={{ top: 10, right: 12, left: -10, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="shortLabel"
                    tick={{ ...AXIS_TICK_STYLE, fontSize: 10 }}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                    interval={0}
                    angle={series.decodePoints.length > 7 ? -24 : 0}
                    textAnchor={series.decodePoints.length > 7 ? "end" : "middle"}
                    height={series.decodePoints.length > 7 ? 38 : 24}
                  />
                  <YAxis
                    domain={[0, maxDecodeVal]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={42}
                  />
                  <Tooltip content={<DecodeChartTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
                  <ReferenceLine
                    y={150}
                    stroke={CHART_COLORS.emerald}
                    strokeDasharray="4 4"
                    strokeWidth={1.25}
                    label={{
                      value: "150 goal",
                      position: "insideTopRight",
                      fill: CHART_COLORS.emerald,
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                    }}
                  />
                  <Bar dataKey="decodeTps" name="Decode tok/s" radius={[3, 3, 0, 0]} maxBarSize={28} isAnimationActive={false}>
                    {series.decodePoints.map((pt) => (
                      <Cell
                        key={pt.id}
                        fill={
                          pt.isLatest
                            ? CHART_COLORS.emerald
                            : pt.isObliteratus4Bit
                              ? CHART_COLORS.blue
                              : CHART_COLORS.slate
                        }
                        fillOpacity={pt.isObliteratus4Bit || pt.isLatest ? 0.9 : 0.45}
                      />
                    ))}
                  </Bar>
                </ComposedChart>
              </ResponsiveContainer>
            ) : null}

            {tab === "latency" ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={series.latencyPoints} margin={{ top: 10, right: 12, left: -10, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="shortLabel"
                    tick={{ ...AXIS_TICK_STYLE, fontSize: 10.5 }}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    unit="s"
                    width={42}
                  />
                  <Tooltip content={<LatencyChartTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 10.5, fontFamily: "var(--mono)" }} iconSize={8} />
                  <ReferenceLine
                    y={1.0}
                    stroke={CHART_COLORS.emerald}
                    strokeDasharray="4 4"
                    strokeWidth={1.2}
                    label={{
                      value: "1s load goal",
                      position: "insideTopRight",
                      fill: CHART_COLORS.emerald,
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                    }}
                  />
                  <Bar dataKey="loadS" name="Load (s)" fill={CHART_COLORS.blue} radius={[3, 3, 0, 0]} maxBarSize={18} isAnimationActive={false} />
                  <Bar dataKey="prefillS" name="Prefill (s)" fill={CHART_COLORS.amber} radius={[3, 3, 0, 0]} maxBarSize={18} isAnimationActive={false} />
                  <Bar dataKey="firstToolS" name="1st Tool (s)" fill={CHART_COLORS.violet} radius={[3, 3, 0, 0]} maxBarSize={18} isAnimationActive={false} />
                  <Line
                    type="monotone"
                    dataKey="newChatS"
                    name="New-chat (s)"
                    stroke={CHART_COLORS.emerald}
                    strokeWidth={2}
                    dot={{ r: 4, fill: CHART_COLORS.emerald }}
                    connectNulls
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            ) : null}

            {tab === "quality" ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={series.qualityPoints} margin={{ top: 10, right: 12, left: 0, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="shortLabel"
                    tick={{ ...AXIS_TICK_STYLE, fontSize: 10 }}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                    interval={0}
                    angle={series.qualityPoints.length > 6 ? -20 : 0}
                    textAnchor={series.qualityPoints.length > 6 ? "end" : "middle"}
                    height={series.qualityPoints.length > 6 ? 38 : 24}
                  />
                  <YAxis
                    domain={[0, Math.ceil(Math.max(0.075, ...series.qualityPoints.map((p) => p.kld)) / 0.025) * 0.025]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={50}
                  />
                  <Tooltip content={<QualityMiniTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
                  <ReferenceLine
                    y={QUALITY_KLD_BAR}
                    stroke={CHART_COLORS.emerald}
                    strokeDasharray="4 4"
                    strokeWidth={1.3}
                  />
                  <Bar dataKey="kld" name="Mean KLD" radius={[3, 3, 0, 0]} maxBarSize={30} isAnimationActive={false}>
                    {series.qualityPoints.map((pt) => (
                      <Cell key={pt.id} fill={qualityBarFill(pt)} fillOpacity={pt.isReference ? 0.6 : 0.92} />
                    ))}
                  </Bar>
                </ComposedChart>
              </ResponsiveContainer>
            ) : null}

            {tab === "all" ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series.normalizedPoints} margin={{ top: 10, right: 16, left: -10, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                  <XAxis
                    dataKey="shortLabel"
                    tick={{ ...AXIS_TICK_STYLE, fontSize: 10.5 }}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 105]}
                    ticks={[0, 25, 50, 75, 100]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    unit="%"
                    width={42}
                  />
                  <Tooltip content={<NormalizedTooltip />} />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 10.5, fontFamily: "var(--mono)" }} iconSize={8} />
                  <ReferenceLine y={100} stroke={CHART_COLORS.emerald} strokeDasharray="4 4" strokeWidth={1.1} />
                  <Line type="monotone" dataKey="decodePct" name="Decode" stroke={CHART_COLORS.blue} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
                  <Line type="monotone" dataKey="loadPct" name="Load" stroke={CHART_COLORS.amber} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
                  <Line type="monotone" dataKey="prefillPct" name="Prefill" stroke={CHART_COLORS.violet} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
                  <Line type="monotone" dataKey="qualityPct" name="Quality" stroke={CHART_COLORS.emerald} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            ) : null}
          </div>
        </div>

        {/* Part B: Real p50 / p95 / p99 Percentile Table */}
        <div className="xl:col-span-5 flex flex-col justify-between min-w-0">
          <div className="px-4 py-2.5 border-b border-[var(--rule)] flex items-center justify-between gap-2 bg-[var(--surface)]">
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[var(--ink)]">Latency &amp; Speed Percentiles</div>
              <div className="text-[10.5px] mono text-[var(--ink-dim)]">
                Real measured turns ({pctReport.turnCount} ok
                {pctReport.reliability.failedCount > 0 ? ` · ${pctReport.reliability.failedCount} failed` : ""})
              </div>
            </div>

            <div
              className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[10.5px] mono shrink-0"
              role="group"
              aria-label="Overview percentile scope"
            >
              {SCOPE_OPTIONS.map((opt) => (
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
          </div>

          <div className="overflow-x-auto flex-1">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--rule)] text-[10.5px] text-[var(--ink-dim)] mono bg-[var(--surface-elevated)]/60">
                  <th className="py-1.5 pl-4 pr-2 font-medium">Metric</th>
                  <th className="py-1.5 px-1.5 font-medium text-right">n</th>
                  <th className="py-1.5 px-2 font-medium text-right">p50</th>
                  <th className="py-1.5 px-2 font-medium text-right">p95</th>
                  <th className="py-1.5 px-2 font-medium text-right">p99</th>
                  <th className="py-1.5 pl-2 pr-4 font-medium text-right">Best</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rule)] mono">
                {percentileRows.map((row) => {
                  const { summary } = row;
                  const bestVal = row.lowerIsBetter ? summary.min : summary.max;
                  const singleSample = summary.n === 1;
                  const tailElevated =
                    row.lowerIsBetter &&
                    summary.n >= 2 &&
                    summary.p50 !== null &&
                    summary.p99 !== null &&
                    summary.p50 > 0 &&
                    summary.p99 >= summary.p50 * 2.2;

                  return (
                    <tr
                      key={row.id}
                      className="hover:bg-[var(--surface-elevated)]/60"
                      title={singleSample ? "Single measured sample (n=1)" : undefined}
                    >
                      <td className="py-2 pl-4 pr-2 font-sans font-medium text-[var(--ink)] whitespace-nowrap">
                        {row.label}
                      </td>
                      <td className="py-2 px-1.5 text-right text-[var(--ink-dim)] whitespace-nowrap">
                        {singleSample ? "n=1" : summary.n}
                      </td>
                      <td className="py-2 px-2 text-right font-semibold text-[var(--ink)] whitespace-nowrap">
                        {row.format(summary.p50)}
                      </td>
                      <td
                        className={`py-2 px-2 text-right whitespace-nowrap ${
                          singleSample ? "text-[var(--ink-dim)]" : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {row.format(summary.p95)}
                      </td>
                      <td
                        className={`py-2 px-2 text-right whitespace-nowrap ${
                          tailElevated
                            ? "text-[var(--warn)] font-semibold"
                            : singleSample
                              ? "text-[var(--ink-dim)]"
                              : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {row.format(summary.p99)}
                      </td>
                      <td className="py-2 pl-2 pr-4 text-right font-medium text-[var(--ok)] whitespace-nowrap">
                        {row.format(bestVal)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-2 border-t border-[var(--rule)] bg-[var(--surface-elevated)]/50 flex items-center justify-between gap-2 text-[10.5px] mono text-[var(--ink-dim)]">
            <span>Single source of truth · {scope === "all" ? "all turns (cold load only)" : `${scope} turns`}</span>
            <Link to="/history" className="text-[var(--accent-bright)] hover:underline whitespace-nowrap">
              Filter by model →
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}
