import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { assignMilestoneLabels } from "@/lib/format";
import { isDegradedColdChatRun } from "@/lib/quality";
import type { BenchmarkRun, ChatTimingRun, TimeRange } from "@/lib/schema";
import {
  AXIS_TICK_STYLE,
  CHART_COLORS,
  TimeRangeSelector,
  filterByTimeRange,
  parseIsoToMs,
} from "./chartTheme";

interface Props {
  runs: readonly BenchmarkRun[];
  chatTimings: readonly ChatTimingRun[];
}

type ThroughputMetric = "decode" | "prefill";

interface ThroughputPoint {
  key: string;
  xLabel: string;
  milestone: string;
  n: number;
  tsMs: number | null;
  label: string;
  model: string;
  bin: string | null;
  spec: string | null;
  sourceRef: string;
  kind: string;
  decodeTps: number | null;
  prefillTps: number | null;
  promptTokens: number | null;
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: ThroughputPoint }>;
  metric: ThroughputMetric;
}

function ThroughputTooltip({ active, payload, metric }: CustomTooltipProps) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2.5 text-xs shadow-xl">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1.5 mb-1.5">
        <span className="font-semibold mono text-[var(--ink)]">{pt.xLabel}</span>
        <span className="mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--accent-bright)]">
          {pt.kind}
        </span>
      </div>
      <div className="text-[11px] mono text-[var(--ink-muted)] mb-1 max-w-[260px] truncate">{pt.label}</div>
      <div className="text-[10px] mono text-[var(--ink-dim)] mb-1.5">
        {pt.sourceRef}
        {pt.bin ? ` · ${pt.bin}` : ""}
        {pt.spec ? ` · ${pt.spec}` : ""}
      </div>
      <div className="space-y-1 mono text-[11px]">
        <div className="flex items-center justify-between gap-6">
          <span className="text-[var(--ink-secondary)]">Decode</span>
          <span
            className={`font-semibold ${metric === "decode" ? "text-[var(--accent-bright)]" : "text-[var(--ink)]"}`}
          >
            {pt.decodeTps !== null ? `${pt.decodeTps.toFixed(1)} tok/s` : "—"}
          </span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="text-[var(--ink-secondary)]">Prefill</span>
          <span
            className={`font-semibold ${metric === "prefill" ? "text-[var(--ok)]" : "text-[var(--ink)]"}`}
          >
            {pt.prefillTps !== null ? `${Math.round(pt.prefillTps).toLocaleString("en-US")} tok/s` : "—"}
          </span>
        </div>
        {pt.promptTokens !== null ? (
          <div className="flex items-center justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Prompt tokens</span>
            <span className="text-[var(--ink)]">{pt.promptTokens.toLocaleString("en-US")}</span>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export function ThroughputChart({ runs, chatTimings }: Props) {
  const [metric, setMetric] = useState<ThroughputMetric>("decode");
  const [range, setRange] = useState<TimeRange>("all");

  // Build full PolyStrata / Latest progression for Decode tok/s (never capped in All mode)
  const rawDecodeEval = runs
    .filter((r) => {
      if (r.tps === null || r.tps <= 0) return false;
      const hay = `${r.label} ${r.model ?? ""}`.toLowerCase();
      return (
        hay.includes("qwen4-09") ||
        hay.includes("qwen4-10") ||
        hay.includes("jonslatest") ||
        hay.includes("obliterated") ||
        hay.includes("poly")
      );
    })
    .map((r) => ({
      key: `eval-${r.n}`,
      n: r.n,
      tsMs: parseIsoToMs(r.ts),
      label: r.label,
      model: r.model ?? "latest",
      bin: r.bin,
      spec: r.spec,
      sourceRef: r.sourceRef ?? `bench/results.jsonl#L${r.n + 1}`,
      kind: "40-task eval",
      decodeTps: r.tps,
      prefillTps: r.prefill,
      promptTokens: r.ctx,
    }));

  const rawDecodeChat = chatTimings
    .filter((c) => c.decodeTps !== null && c.decodeTps > 0 && !isDegradedColdChatRun(c))
    .map((c) => ({
      key: `chat-${c.n}`,
      n: c.n,
      tsMs: c.atMs,
      label: `${c.model} (${c.load} chat)`,
      model: c.model,
      bin: null,
      spec: null,
      sourceRef: c.sourceRef,
      kind: c.load === "cold" ? "cold chat" : "warm chat",
      decodeTps: c.decodeTps,
      prefillTps: c.prefillTps,
      promptTokens: c.newPromptTokens ?? c.promptTokens,
    }));

  const rangedDecodeRaw = filterByTimeRange(
    [...rawDecodeEval, ...rawDecodeChat].sort((a, b) => a.n - b.n),
    (p) => p.tsMs,
    range,
  );
  const decodeSeries: ThroughputPoint[] = assignMilestoneLabels(rangedDecodeRaw, (p) => ({
    model: p.model,
    label: p.label,
    bin: p.bin,
    spec: p.spec,
    tsMs: p.tsMs,
    sourceRef: p.sourceRef,
  })).map(({ item, axisLabel, milestone }) => ({
    ...item,
    xLabel: axisLabel,
    milestone,
  }));

  // Build full 10K+ prompt prefill progression for Prefill tok/s
  const rangedPrefillRaw = filterByTimeRange(
    chatTimings
      .filter(
        (c) =>
          c.prefillTps !== null &&
          c.prefillTps > 0 &&
          c.load === "cold" &&
          (c.newPromptTokens === null || c.newPromptTokens >= 10_000) &&
          !isDegradedColdChatRun(c),
      )
      .map((c) => ({
        key: `pp-${c.n}`,
        n: c.n,
        tsMs: c.atMs,
        label: `${c.model} (${c.newPromptTokens?.toLocaleString("en-US") ?? "15K"} tok)`,
        model: c.model,
        bin: null,
        spec: null,
        sourceRef: c.sourceRef,
        kind: "cold 15K",
        decodeTps: c.decodeTps,
        prefillTps: c.prefillTps,
        promptTokens: c.newPromptTokens,
      })),
    (p) => p.tsMs,
    range,
  );
  const prefillSeries: ThroughputPoint[] = assignMilestoneLabels(rangedPrefillRaw, (p) => ({
    model: p.model,
    label: p.label,
    tsMs: p.tsMs,
    sourceRef: p.sourceRef,
  })).map(({ item, axisLabel, milestone }) => ({
    ...item,
    xLabel: axisLabel,
    milestone,
  }));

  const series = metric === "decode" ? decodeSeries : prefillSeries;
  const maxVal =
    metric === "decode"
      ? Math.max(165, ...series.map((p) => p.decodeTps ?? 0))
      : Math.max(2400, ...series.map((p) => (p.prefillTps ?? 0) * 1.15));

  const peakDecode = decodeSeries.reduce((m, p) => Math.max(m, p.decodeTps ?? 0), 0);
  const peakPrefill = prefillSeries.reduce((m, p) => Math.max(m, p.prefillTps ?? 0), 0);

  return (
    <div className="panel p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
            Throughput Progression
          </h2>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            {metric === "decode"
              ? `${decodeSeries.length} pts (${range === "all" ? "all history" : range}) · peak ${peakDecode > 0 ? peakDecode.toFixed(1) : "83.3"} tok/s · target 150+`
              : `${prefillSeries.length} pts (${range === "all" ? "all history" : range}) · peak ${peakPrefill > 0 ? Math.round(peakPrefill).toLocaleString("en-US") : "2,012"} tok/s`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono">
            <button
              type="button"
              onClick={() => setMetric("decode")}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                metric === "decode"
                  ? "bg-[var(--accent)] text-white font-medium"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Decode tok/s
            </button>
            <button
              type="button"
              onClick={() => setMetric("prefill")}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                metric === "prefill"
                  ? "bg-[var(--ok)] text-white font-medium"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              Prefill tok/s
            </button>
          </div>
          <TimeRangeSelector value={range} onChange={setRange} />
        </div>
      </div>

      {series.length === 0 ? (
        <div className="h-[268px] flex items-center justify-center text-xs mono text-[var(--ink-muted)]">
          No measured throughput samples in the {range} window. Select All to view full history.
        </div>
      ) : (
        <div className="h-[268px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={series} margin={{ top: 10, right: 44, left: -4, bottom: 2 }}>
              <defs>
                <linearGradient id="throughputBlue" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={CHART_COLORS.blue} stopOpacity={0.32} />
                  <stop offset="95%" stopColor={CHART_COLORS.blue} stopOpacity={0.02} />
                </linearGradient>
                <linearGradient id="throughputEmerald" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={CHART_COLORS.emerald} stopOpacity={0.32} />
                  <stop offset="95%" stopColor={CHART_COLORS.emerald} stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
              <XAxis
                dataKey="xLabel"
                tick={AXIS_TICK_STYLE}
                axisLine={{ stroke: "var(--rule)" }}
                tickLine={false}
                minTickGap={64}
                interval="preserveStartEnd"
                padding={{ left: 10, right: 20 }}
              />
              <YAxis
                tick={AXIS_TICK_STYLE}
                axisLine={false}
                tickLine={false}
                domain={[0, Math.ceil(maxVal)]}
                width={48}
              />
              <Tooltip content={<ThroughputTooltip metric={metric} />} />
              {metric === "decode" ? (
                <>
                  <ReferenceLine
                    y={150}
                    stroke={CHART_COLORS.emerald}
                    strokeDasharray="4 4"
                    strokeWidth={1.25}
                    label={{
                      value: "150+ DFlash2 target",
                      position: "insideTopRight",
                      fill: CHART_COLORS.emeraldBright,
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                    }}
                  />
                  <ReferenceLine
                    y={28.1}
                    stroke={CHART_COLORS.slate}
                    strokeDasharray="2 3"
                    strokeWidth={1}
                    label={{
                      value: "llama.cpp 28.1",
                      position: "insideBottomRight",
                      fill: "var(--chart-axis)",
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="decodeTps"
                    name="Decode tok/s"
                    stroke={CHART_COLORS.blueBright}
                    strokeWidth={2}
                    fill="url(#throughputBlue)"
                    dot={series.length <= 40 ? { r: 3, fill: CHART_COLORS.blueBright, strokeWidth: 0 } : false}
                    activeDot={{ r: 5, fill: CHART_COLORS.blueBright, stroke: "var(--bg)", strokeWidth: 2 }}
                    isAnimationActive={false}
                  />
                </>
              ) : (
                <>
                  <ReferenceLine
                    y={2012}
                    stroke={CHART_COLORS.emerald}
                    strokeDasharray="4 4"
                    strokeWidth={1.25}
                    label={{
                      value: "2,012 proven",
                      position: "insideTopRight",
                      fill: CHART_COLORS.emeraldBright,
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="prefillTps"
                    name="Prefill tok/s"
                    stroke={CHART_COLORS.emeraldBright}
                    strokeWidth={2}
                    fill="url(#throughputEmerald)"
                    dot={series.length <= 40 ? { r: 3.5, fill: CHART_COLORS.emeraldBright, strokeWidth: 0 } : false}
                    activeDot={{ r: 5.5, fill: CHART_COLORS.emeraldBright, stroke: "var(--bg)", strokeWidth: 2 }}
                    isAnimationActive={false}
                  />
                </>
              )}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
