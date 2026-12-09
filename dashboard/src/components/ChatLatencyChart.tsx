import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { assignMilestoneLabels, formatDetroitFull } from "@/lib/format";
import { isDegradedColdChatRun } from "@/lib/quality";
import type { ChatTimingRun, TimeRange } from "@/lib/schema";
import {
  AXIS_TICK_STYLE,
  CHART_COLORS,
  TimeRangeSelector,
  filterByTimeRange,
} from "./chartTheme";

interface Props {
  chatTimings: readonly ChatTimingRun[];
}

type FilterMode = "cold-clean" | "cold-all" | "warm";

interface LatencyDatum {
  key: string;
  runLabel: string;
  milestone: string;
  sourceRef: string;
  model: string;
  load: string;
  reasoningEffort: string | null;
  atMs: number | null;
  newPromptTokens: number | null;
  promptTokens: number | null;
  prefillTps: number | null;
  decodeTps: number | null;
  firstReasoningS: number | null;
  firstToolS: number | null;
  wallS: number;
  loadS: number;
  prefillS: number;
  reasoningS: number;
  decodeS: number;
  isOutlier: boolean;
}

function buildDatum(c: ChatTimingRun, runLabel: string, milestone: string): LatencyDatum {
  const loadS = Math.max(0, c.readyS ?? 0);
  const prefillS = Math.max(0, c.prefillS ?? 0);
  const afterPrefill = loadS + prefillS;
  const firstTool = c.firstAnswerOrToolS ?? c.wallS ?? afterPrefill;
  const reasoningStart = c.firstReasoningS !== null ? Math.max(afterPrefill, c.firstReasoningS) : afterPrefill;
  const reasoningS = Math.max(0, firstTool - reasoningStart);
  const wallS = Math.max(c.wallS ?? firstTool, loadS + prefillS + reasoningS);
  const decodeS = Math.max(0, wallS - (loadS + prefillS + reasoningS));
  const round2 = (v: number) => Math.round(v * 100) / 100;

  return {
    key: `${c.sourceRef}-${c.n}`,
    runLabel,
    milestone,
    sourceRef: c.sourceRef,
    model: c.model,
    load: c.load,
    reasoningEffort: c.reasoningEffort,
    atMs: c.atMs,
    newPromptTokens: c.newPromptTokens,
    promptTokens: c.promptTokens,
    prefillTps: c.prefillTps,
    decodeTps: c.decodeTps,
    firstReasoningS: c.firstReasoningS,
    firstToolS: c.firstAnswerOrToolS,
    wallS: round2(wallS),
    loadS: round2(loadS),
    prefillS: round2(prefillS),
    reasoningS: round2(reasoningS),
    decodeS: round2(decodeS),
    isOutlier: isDegradedColdChatRun(c),
  };
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: LatencyDatum }>;
}

function LatencyTooltip({ active, payload }: CustomTooltipProps) {
  const item = payload?.[0]?.payload;
  if (!active || !item) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2.5 text-xs shadow-xl">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1.5 mb-1.5">
        <span className="font-semibold mono text-[var(--ink)]">{item.runLabel}</span>
        <span
          className={`mono text-[10px] px-1.5 py-0.5 rounded ${
            item.isOutlier
              ? "bg-[var(--danger-soft)] text-[var(--danger)]"
              : item.load === "cold"
                ? "bg-[var(--warn-soft)] text-[var(--warn)]"
                : "bg-[var(--ok-soft)] text-[var(--ok)]"
          }`}
        >
          {item.isOutlier ? "cold · outlier" : item.load}
        </span>
      </div>
      <div className="text-[11px] mono text-[var(--ink-muted)] mb-1">
        {item.model}
        {item.reasoningEffort ? ` · ${item.reasoningEffort}` : ""}
        {item.newPromptTokens !== null ? ` · ${item.newPromptTokens.toLocaleString("en-US")} new tok` : ""}
      </div>
      <div className="text-[10px] mono text-[var(--ink-dim)] mb-1.5">
        {item.sourceRef}
        {item.atMs ? ` · ${formatDetroitFull(item.atMs)}` : ""}
      </div>
      <div className="space-y-1 mono text-[11px]">
        <div className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <span className="w-2 h-2 rounded-xs" style={{ backgroundColor: CHART_COLORS.blue }} />
            Load / Ready
          </span>
          <span className="text-[var(--ink)] font-medium">{item.loadS.toFixed(2)} s</span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <span className="w-2 h-2 rounded-xs" style={{ backgroundColor: CHART_COLORS.amber }} />
            Prefill
          </span>
          <span className="text-[var(--ink)] font-medium">
            {item.prefillS.toFixed(2)} s
            {item.prefillTps !== null ? ` (${Math.round(item.prefillTps).toLocaleString("en-US")} tok/s)` : ""}
          </span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <span className="w-2 h-2 rounded-xs" style={{ backgroundColor: CHART_COLORS.violet }} />
            Reasoning
          </span>
          <span className="text-[var(--ink)] font-medium">{item.reasoningS.toFixed(2)} s</span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
            <span className="w-2 h-2 rounded-xs" style={{ backgroundColor: CHART_COLORS.emerald }} />
            Answer / Tool
          </span>
          <span className="text-[var(--ink)] font-medium">{item.decodeS.toFixed(2)} s</span>
        </div>
      </div>
      <div className="mt-2 pt-1.5 border-t border-[var(--rule)] flex items-center justify-between gap-4 mono text-[11px]">
        <span className="text-[var(--ink-muted)]">
          1st tool:{" "}
          <strong className="text-[var(--ink)]">{item.firstToolS !== null ? `${item.firstToolS.toFixed(2)} s` : "—"}</strong>
        </span>
        <span className="text-[var(--ink-muted)]">
          Wall: <strong className="text-[var(--ink)]">{item.wallS.toFixed(2)} s</strong>
          {item.decodeTps !== null ? ` · ${item.decodeTps.toFixed(1)} tok/s` : ""}
        </span>
      </div>
    </div>
  );
}

export function ChatLatencyChart({ chatTimings }: Props) {
  const [filterMode, setFilterMode] = useState<FilterMode>("cold-all");
  const [range, setRange] = useState<TimeRange>("all");

  const rangedTimings = filterByTimeRange(chatTimings, (c) => c.atMs, range);

  const coldRuns = rangedTimings.filter(
    (c) => c.load === "cold" && (c.newPromptTokens === null || c.newPromptTokens >= 10_000),
  );
  const cleanColdRuns = coldRuns.filter((c) => !isDegradedColdChatRun(c));
  const outlierCount = coldRuns.length - cleanColdRuns.length;

  const selected =
    filterMode === "cold-clean"
      ? cleanColdRuns.length > 0
        ? cleanColdRuns
        : coldRuns
      : filterMode === "cold-all"
        ? coldRuns
        : rangedTimings.filter((c) => c.load === "warm");

  const data = assignMilestoneLabels(selected, (c) => ({
    model: c.model,
    load: c.load,
    tsMs: c.atMs,
    sourceRef: c.sourceRef,
  })).map(({ item, axisLabel, milestone }) => buildDatum(item, axisLabel, milestone));

  return (
    <div className="panel p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
            Chat Latency Breakdown Over Runs
          </h2>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            {data.length} run{data.length === 1 ? "" : "s"} ({range === "all" ? "all history" : range})
            {outlierCount > 0 && filterMode === "cold-all"
              ? ` · incl. ${outlierCount} contended/slow run${outlierCount === 1 ? "" : "s"}`
              : outlierCount > 0 && filterMode === "cold-clean"
                ? ` · ${outlierCount} contended run${outlierCount === 1 ? "" : "s"} excluded`
                : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono">
            {(
              [
                ["cold-all", "All Cold"],
                ["cold-clean", "Clean Only"],
                ["warm", "Warm"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilterMode(id)}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  filterMode === id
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

      {data.length === 0 ? (
        <div className="h-[260px] flex items-center justify-center text-xs mono text-[var(--ink-muted)]">
          No measured chat timing runs in the {range} window. Select All to view full history.
        </div>
      ) : (
        <div className="h-[268px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 10, right: 38, left: -8, bottom: 2 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
              <XAxis
                dataKey="runLabel"
                tick={AXIS_TICK_STYLE}
                axisLine={{ stroke: "var(--rule)" }}
                tickLine={false}
                minTickGap={60}
                interval="preserveStartEnd"
                padding={{ left: 8, right: 20 }}
              />
              <YAxis tick={AXIS_TICK_STYLE} axisLine={false} tickLine={false} unit="s" width={44} />
              <Tooltip content={<LatencyTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
              <Legend
                iconType="square"
                iconSize={9}
                wrapperStyle={{ paddingTop: 6, fontSize: 11, fontFamily: "var(--mono)" }}
              />
              {filterMode !== "warm" ? (
                <ReferenceLine
                  y={12.8}
                  stroke={CHART_COLORS.emerald}
                  strokeDasharray="4 4"
                  strokeWidth={1.25}
                  label={{
                    value: "12.8s proven",
                    position: "insideTopRight",
                    fill: CHART_COLORS.emeraldBright,
                    fontSize: 10,
                    fontFamily: "var(--mono)",
                  }}
                />
              ) : null}
              <Bar dataKey="loadS" name="Load" stackId="latency" fill={CHART_COLORS.blue} radius={[0, 0, 0, 0]} maxBarSize={32} isAnimationActive={false} />
              <Bar dataKey="prefillS" name="Prefill" stackId="latency" fill={CHART_COLORS.amber} maxBarSize={32} isAnimationActive={false} />
              <Bar dataKey="reasoningS" name="Reasoning" stackId="latency" fill={CHART_COLORS.violet} maxBarSize={32} isAnimationActive={false} />
              <Bar
                dataKey="decodeS"
                name="Decode"
                stackId="latency"
                fill={CHART_COLORS.emerald}
                radius={[3, 3, 0, 0]}
                maxBarSize={32}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
