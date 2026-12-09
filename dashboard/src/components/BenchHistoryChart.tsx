import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { assignMilestoneLabels, formatDetroitFull } from "@/lib/format";
import type { BenchmarkRun, ChatTimingRun } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS, parseIsoToMs } from "./chartTheme";

interface Props {
  runs: readonly BenchmarkRun[];
  chatTimings: readonly ChatTimingRun[];
}

type ChartMode = "decode" | "chat-latency" | "prefill-load";

interface DecodeDatum {
  key: string;
  xLabel: string;
  milestone: string;
  n: number;
  label: string;
  model: string | null;
  bin: string | null;
  spec: string | null;
  kv: string | null;
  tsMs: number | null;
  tps: number;
  prefill: number | null;
  loadS: number | null;
  ctx: number | null;
  sourceRef: string;
  kind: string;
}

interface ChatDatum {
  key: string;
  xLabel: string;
  milestone: string;
  sourceRef: string;
  model: string;
  load: string;
  atMs: number | null;
  loadS: number;
  prefillS: number;
  reasoningS: number;
  decodeS: number;
  firstToolS: number | null;
  wallS: number | null;
  decodeTps: number | null;
}

interface PrefillLoadDatum {
  key: string;
  xLabel: string;
  milestone: string;
  n: number;
  label: string;
  model: string | null;
  bin: string | null;
  tsMs: number | null;
  prefillTps: number | null;
  loadS: number | null;
  sourceRef: string;
}

function DecodeTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: DecodeDatum }> }) {
  const r = payload?.[0]?.payload;
  if (!active || !r) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{r.xLabel}</span>
        <span className="text-[10px] text-[var(--accent-bright)]">{r.kind}</span>
      </div>
      <div className="text-[11px] text-[var(--ink-muted)] mb-0.5 max-w-[260px] truncate">{r.label}</div>
      <div className="text-[10px] text-[var(--ink-dim)] mb-1">
        {r.sourceRef}
        {r.bin ? ` · ${r.bin}` : ""}
        {r.spec ? ` · ${r.spec}` : ""}
        {r.kv ? ` · kv:${r.kv}` : ""}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div>Decode: <strong className="text-[var(--ink)]">{r.tps.toFixed(1)} tok/s</strong></div>
        {r.prefill !== null ? <div>Prefill: {Math.round(r.prefill).toLocaleString("en-US")} tok/s</div> : null}
        {r.loadS !== null ? <div>Load: {r.loadS.toFixed(2)} s</div> : null}
        {r.ctx !== null ? <div>Context: {r.ctx.toLocaleString("en-US")}</div> : null}
      </div>
    </div>
  );
}

function ChatBarTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: ChatDatum }> }) {
  const c = payload?.[0]?.payload;
  if (!active || !c) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{c.xLabel}</span>
        <span className={c.load === "cold" ? "text-[var(--warn)]" : "text-[var(--ok)]"}>{c.load}</span>
      </div>
      <div className="text-[11px] text-[var(--ink-muted)] mb-0.5">{c.model}</div>
      <div className="text-[10px] text-[var(--ink-dim)] mb-1">
        {c.sourceRef}
        {c.atMs ? ` · ${formatDetroitFull(c.atMs)}` : ""}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div>Load: {c.loadS.toFixed(2)} s · Prefill: {c.prefillS.toFixed(2)} s</div>
        <div>Reasoning: {c.reasoningS.toFixed(2)} s · Decode: {c.decodeS.toFixed(2)} s</div>
        <div>
          1st tool: <strong className="text-[var(--ink)]">{c.firstToolS !== null ? `${c.firstToolS.toFixed(2)} s` : "—"}</strong> · Wall:{" "}
          <strong className="text-[var(--ink)]">{c.wallS !== null ? `${c.wallS.toFixed(2)} s` : "—"}</strong>
        </div>
        {c.decodeTps !== null ? <div>Decode speed: {c.decodeTps.toFixed(1)} tok/s</div> : null}
      </div>
    </div>
  );
}

function PrefillLoadTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: PrefillLoadDatum }> }) {
  const p = payload?.[0]?.payload;
  if (!active || !p) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="font-semibold text-[var(--ink)] border-b border-[var(--rule)] pb-1 mb-1">{p.xLabel}</div>
      <div className="text-[11px] text-[var(--ink-muted)] mb-0.5 max-w-[260px] truncate">{p.label}</div>
      <div className="text-[10px] text-[var(--ink-dim)] mb-1">
        {p.sourceRef}
        {p.bin ? ` · ${p.bin}` : ""}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div>Prefill: <strong style={{ color: CHART_COLORS.blueBright }}>{p.prefillTps !== null ? `${Math.round(p.prefillTps).toLocaleString("en-US")} tok/s` : "—"}</strong></div>
        <div>Cold load: <strong style={{ color: CHART_COLORS.amberBright }}>{p.loadS !== null ? `${p.loadS.toFixed(2)} s` : "—"}</strong></div>
      </div>
    </div>
  );
}

export function BenchHistoryChart({ runs, chatTimings }: Props) {
  const [mode, setMode] = useState<ChartMode>("decode");
  const [chatFilter, setChatFilter] = useState<"cold" | "all">("cold");

  const rawDecodePoints = [
    ...runs
      .filter((r) => r.tps !== null && r.tps > 0)
      .map((r) => ({
        key: `bench-${r.n}-${r.label}`,
        n: r.n,
        label: r.label,
        model: r.model,
        bin: r.bin,
        spec: r.spec,
        kv: r.kv,
        tsMs: parseIsoToMs(r.ts),
        tps: r.tps ?? 0,
        prefill: r.prefill,
        loadS: r.loadS,
        ctx: r.ctx,
        sourceRef: r.sourceRef ?? `bench/results.jsonl#L${r.n + 1}`,
        kind: (r.ctx ?? 0) >= 131072 ? "256K bench" : "bench",
      })),
    ...chatTimings
      .filter((c) => c.decodeTps !== null && c.decodeTps > 0)
      .map((c) => ({
        key: `chat-${c.n}-${c.load}`,
        n: c.n,
        label: `${c.model} (${c.load} chat)`,
        model: c.model,
        bin: null,
        spec: null,
        kv: null,
        tsMs: c.atMs,
        tps: c.decodeTps ?? 0,
        prefill: c.prefillTps,
        loadS: c.readyS,
        ctx: c.promptTokens,
        sourceRef: c.sourceRef,
        kind: c.load === "cold" ? "cold chat" : "warm chat",
      })),
  ].sort((a, b) => a.n - b.n);

  const decodePoints: DecodeDatum[] = assignMilestoneLabels(rawDecodePoints, (p) => ({
    model: p.model,
    label: p.label,
    bin: p.bin,
    spec: p.spec,
    kv: p.kv,
    tsMs: p.tsMs,
    sourceRef: p.sourceRef,
  })).map(({ item, axisLabel, milestone }) => ({
    ...item,
    xLabel: axisLabel,
    milestone,
  }));

  const filteredChats = chatTimings.filter((c) => {
    if (chatFilter === "cold" && c.load !== "cold") return false;
    return c.readyS !== null || c.prefillS !== null || c.firstAnswerOrToolS !== null || c.wallS !== null;
  });

  const chatSeries: ChatDatum[] = assignMilestoneLabels(filteredChats, (c) => ({
    model: c.model,
    load: c.load,
    tsMs: c.atMs,
    sourceRef: c.sourceRef,
  })).map(({ item: c, axisLabel, milestone }) => {
    const loadS = Math.max(0, c.readyS ?? 0);
    const prefillS = Math.max(0, c.prefillS ?? 0);
    const firstTool = c.firstAnswerOrToolS ?? c.wallS ?? loadS + prefillS;
    const reasonStart = c.firstReasoningS !== null ? Math.max(loadS + prefillS, c.firstReasoningS) : loadS + prefillS;
    const reasoningS = Math.max(0, firstTool - reasonStart);
    const wall = Math.max(c.wallS ?? firstTool, loadS + prefillS + reasoningS);
    const decodeS = Math.max(0, wall - (loadS + prefillS + reasoningS));
    return {
      key: `${c.sourceRef}-${c.n}`,
      xLabel: axisLabel,
      milestone,
      sourceRef: c.sourceRef,
      model: c.model,
      load: c.load,
      atMs: c.atMs,
      loadS: Math.round(loadS * 100) / 100,
      prefillS: Math.round(prefillS * 100) / 100,
      reasoningS: Math.round(reasoningS * 100) / 100,
      decodeS: Math.round(decodeS * 100) / 100,
      firstToolS: c.firstAnswerOrToolS,
      wallS: c.wallS,
      decodeTps: c.decodeTps,
    };
  });

  const rawPrefillLoad = [
    ...runs
      .filter((r) => (r.prefill !== null && r.prefill > 0) || (r.loadS !== null && r.loadS > 0))
      .map((r) => ({
        key: `pl-bench-${r.n}`,
        n: r.n,
        label: r.label,
        model: r.model,
        bin: r.bin,
        spec: r.spec,
        tsMs: parseIsoToMs(r.ts),
        prefillTps: r.prefill,
        loadS: r.loadS,
        sourceRef: r.sourceRef ?? `bench/results.jsonl#L${r.n + 1}`,
      })),
    ...chatTimings
      .filter((c) => (c.prefillTps !== null && c.prefillTps > 0) || (c.load === "cold" && c.readyS !== null && c.readyS > 0))
      .map((c) => ({
        key: `pl-chat-${c.n}`,
        n: c.n,
        label: `${c.model} (${c.load})`,
        model: c.model,
        bin: null,
        spec: null,
        tsMs: c.atMs,
        prefillTps: c.prefillTps,
        loadS: c.load === "cold" ? c.readyS : null,
        sourceRef: c.sourceRef,
      })),
  ].sort((a, b) => a.n - b.n);

  const prefillLoadPoints: PrefillLoadDatum[] = assignMilestoneLabels(rawPrefillLoad, (p) => ({
    model: p.model,
    label: p.label,
    bin: p.bin,
    spec: p.spec,
    tsMs: p.tsMs,
    sourceRef: p.sourceRef,
  })).map(({ item, axisLabel, milestone }) => ({
    key: item.key,
    xLabel: axisLabel,
    milestone,
    n: item.n,
    label: item.label,
    model: item.model,
    bin: item.bin,
    tsMs: item.tsMs,
    prefillTps: item.prefillTps,
    loadS: item.loadS,
    sourceRef: item.sourceRef,
  }));

  return (
    <div className="panel p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs mono">
        <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5">
          {(
            [
              ["decode", `Decode tok/s (${decodePoints.length})`],
              ["chat-latency", `Chat latency (${chatTimings.length})`],
              ["prefill-load", `Prefill & load (${prefillLoadPoints.length})`],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setMode(id)}
              className={`px-2.5 py-1 rounded cursor-pointer transition-colors ${
                mode === id
                  ? "bg-[var(--accent)] text-white font-medium"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {mode === "chat-latency" ? (
          <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5">
            {(["cold", "all"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                onClick={() => setChatFilter(kind)}
                className={`px-2 py-0.5 rounded cursor-pointer ${
                  chatFilter === kind
                    ? "bg-[var(--surface-elevated)] text-[var(--ink)] font-semibold"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {kind === "cold" ? "Cold only" : "Cold + warm"}
              </button>
            ))}
          </div>
        ) : null}
      </div>

      {mode === "decode" ? (
        decodePoints.length === 0 ? (
          <p className="text-xs mono text-[var(--ink-muted)] py-12 text-center">No measured decode runs recorded yet.</p>
        ) : (
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={decodePoints} margin={{ top: 10, right: 44, left: -4, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="xLabel"
                  tick={AXIS_TICK_STYLE}
                  axisLine={{ stroke: "var(--rule)" }}
                  tickLine={false}
                  minTickGap={60}
                  interval="preserveStartEnd"
                  padding={{ left: 10, right: 20 }}
                />
                <YAxis tick={AXIS_TICK_STYLE} axisLine={false} tickLine={false} width={44} />
                <Tooltip content={<DecodeTooltip />} />
                <Line
                  type="monotone"
                  dataKey="tps"
                  name="Decode tok/s"
                  stroke={CHART_COLORS.blueBright}
                  strokeWidth={1.75}
                  dot={decodePoints.length <= 60 ? { r: 2.5, fill: CHART_COLORS.blueBright, strokeWidth: 0 } : false}
                  activeDot={{ r: 5, fill: CHART_COLORS.blueBright }}
                 isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )
      ) : null}

      {mode === "chat-latency" ? (
        chatSeries.length === 0 ? (
          <p className="text-xs mono text-[var(--ink-muted)] py-12 text-center">No measured chat_timing runs recorded yet.</p>
        ) : (
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chatSeries} margin={{ top: 10, right: 16, left: -4, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="xLabel"
                  tick={AXIS_TICK_STYLE}
                  axisLine={{ stroke: "var(--rule)" }}
                  tickLine={false}
                  minTickGap={56}
                  interval="preserveStartEnd"
                />
                <YAxis tick={AXIS_TICK_STYLE} axisLine={false} tickLine={false} unit="s" width={44} />
                <Tooltip content={<ChatBarTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
                <Legend wrapperStyle={{ paddingTop: 6, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                <Bar dataKey="loadS" name="Load" stackId="s" fill={CHART_COLORS.blue} maxBarSize={28}  isAnimationActive={false} />
                <Bar dataKey="prefillS" name="Prefill" stackId="s" fill={CHART_COLORS.amber} maxBarSize={28}  isAnimationActive={false} />
                <Bar dataKey="reasoningS" name="Reasoning" stackId="s" fill={CHART_COLORS.violet} maxBarSize={28}  isAnimationActive={false} />
                <Bar dataKey="decodeS" name="Decode" stackId="s" fill={CHART_COLORS.emerald} radius={[3, 3, 0, 0]} maxBarSize={28}  isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )
      ) : null}

      {mode === "prefill-load" ? (
        prefillLoadPoints.length === 0 ? (
          <p className="text-xs mono text-[var(--ink-muted)] py-12 text-center">No measured prefill or load records yet.</p>
        ) : (
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={prefillLoadPoints} margin={{ top: 10, right: 12, left: -4, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
                <XAxis
                  dataKey="xLabel"
                  tick={AXIS_TICK_STYLE}
                  axisLine={{ stroke: "var(--rule)" }}
                  tickLine={false}
                  minTickGap={56}
                  interval="preserveStartEnd"
                />
                <YAxis
                  yAxisId="left"
                  tick={AXIS_TICK_STYLE}
                  axisLine={false}
                  tickLine={false}
                  width={48}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  tick={{ ...AXIS_TICK_STYLE, fill: CHART_COLORS.amberBright }}
                  axisLine={false}
                  tickLine={false}
                  unit="s"
                  width={42}
                />
                <Tooltip content={<PrefillLoadTooltip />} />
                <Legend wrapperStyle={{ paddingTop: 6, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="prefillTps"
                  name="Prefill tok/s"
                  stroke={CHART_COLORS.blueBright}
                  strokeWidth={1.75}
                  dot={false}
                  connectNulls
                 isAnimationActive={false} />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="loadS"
                  name="Cold load (s)"
                  stroke={CHART_COLORS.amberBright}
                  strokeWidth={1.75}
                  dot={false}
                  connectNulls
                 isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )
      ) : null}
    </div>
  );
}
