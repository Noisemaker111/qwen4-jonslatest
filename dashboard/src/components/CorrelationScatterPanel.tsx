import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { formatCompactTokens, formatDetroitFull, formatInt, formatNum } from "@/lib/format";
import { extractAcceptDecodeScatter, extractHardwareDecodeScatter, extractPromptPrefillScatter, type AcceptDecodeScatterPoint, type HardwareDecodeScatterPoint, type PromptPrefillScatterPoint } from "@/lib/scatter";
import type { BenchmarkRun, ChatTimingRun, HistoryPoint, InferenceEvent } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";

interface Props {
  runs: readonly BenchmarkRun[];
  chatTimings: readonly ChatTimingRun[];
  inferenceEvents: readonly InferenceEvent[];
  history: readonly HistoryPoint[];
}

type ScatterShape = "circle" | "diamond" | "triangle" | "square" | "wye";

const SERIES_STYLES: ReadonlyArray<{ color: string; shape: ScatterShape }> = [
  { color: CHART_COLORS.blueBright, shape: "circle" },
  { color: CHART_COLORS.emeraldBright, shape: "diamond" },
  { color: CHART_COLORS.amberBright, shape: "triangle" },
  { color: CHART_COLORS.violetBright, shape: "square" },
  { color: CHART_COLORS.cyan, shape: "circle" },
  { color: CHART_COLORS.rose, shape: "diamond" },
  { color: CHART_COLORS.slate, shape: "square" },
];

function groupBy<T>(items: readonly T[], getGroup: (item: T) => string): Array<[string, T[]]> {
  const map = new Map<string, T[]>();
  for (const item of items) {
    const key = getGroup(item);
    const list = map.get(key);
    if (list) {
      list.push(item);
    } else {
      map.set(key, [item]);
    }
  }
  return [...map.entries()];
}

function PromptPrefillTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: PromptPrefillScatterPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{pt.milestone}</span>
        <span className={pt.isOutlier ? "text-[var(--danger)]" : pt.load === "cold" ? "text-[var(--warn)]" : "text-[var(--ok)]"}>
          {pt.isOutlier ? "cold · outlier" : pt.load}
        </span>
      </div>
      <div className="text-[10.5px] text-[var(--ink-dim)] mb-1">
        {pt.model} · {pt.sourceRef}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Prompt prefilled</span>
          <span className="text-[var(--ink)] font-medium">{formatInt(pt.promptTokens)} tok</span>
        </div>
        {pt.totalPromptTokens !== null && pt.totalPromptTokens !== pt.promptTokens ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">Total context</span>
            <span className="text-[var(--ink-muted)]">{formatInt(pt.totalPromptTokens)} tok</span>
          </div>
        ) : null}
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Prefill time</span>
          <span style={{ color: CHART_COLORS.amberBright }} className="font-semibold">
            {pt.prefillS.toFixed(2)} s
          </span>
        </div>
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Prefill speed</span>
          <span style={{ color: CHART_COLORS.emeraldBright }} className="font-semibold">
            {formatInt(pt.prefillTps)} tok/s
          </span>
        </div>
      </div>
    </div>
  );
}

function AcceptDecodeTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: AcceptDecodeScatterPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{pt.milestone}</span>
        <span className="text-[10px] text-[var(--accent-bright)]">{pt.group}</span>
      </div>
      <div className="text-[10.5px] text-[var(--ink-muted)] mb-0.5 max-w-[260px] truncate">{pt.label}</div>
      <div className="text-[10px] text-[var(--ink-dim)] mb-1">
        {pt.sourceRef} · {pt.bin} · {pt.spec}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Draft accept</span>
          <span style={{ color: CHART_COLORS.violetBright }} className="font-semibold">
            {pt.acceptPct.toFixed(1)}%
          </span>
        </div>
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Decode speed</span>
          <span style={{ color: CHART_COLORS.blueBright }} className="font-semibold">
            {pt.decodeTps.toFixed(1)} tok/s
          </span>
        </div>
        {pt.vramMib !== null ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">VRAM</span>
            <span className="text-[var(--ink)]">{formatInt(pt.vramMib, " MiB")}</span>
          </div>
        ) : null}
        {pt.ctx !== null ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">Context</span>
            <span className="text-[var(--ink)]">{formatInt(pt.ctx)}</span>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function HardwareScatterTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: HardwareDecodeScatterPoint }>;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl mono">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1 mb-1">
        <span className="font-semibold text-[var(--ink)]">{pt.milestone}</span>
        <span className="text-[10px] text-[var(--accent-bright)]">{pt.group}</span>
      </div>
      <div className="text-[10.5px] text-[var(--ink-muted)] mb-0.5 max-w-[260px] truncate">{pt.label}</div>
      <div className="text-[10px] text-[var(--ink-dim)] mb-1">
        {pt.tsMs ? formatDetroitFull(pt.tsMs) : pt.sourceRef}
      </div>
      <div className="space-y-0.5 text-[11px]">
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Decode speed</span>
          <span style={{ color: CHART_COLORS.blueBright }} className="font-semibold">
            {pt.decodeTps.toFixed(1)} tok/s
          </span>
        </div>
        {pt.gpuTempC !== null ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">GPU Temp</span>
            <span style={{ color: pt.gpuTempC >= 75 ? CHART_COLORS.rose : CHART_COLORS.amberBright }}>
              {pt.gpuTempC.toFixed(1)}°C
            </span>
          </div>
        ) : null}
        {pt.vramMib !== null ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">VRAM Used</span>
            <span style={{ color: CHART_COLORS.violetBright }}>{formatInt(pt.vramMib, " MiB")}</span>
          </div>
        ) : null}
        {pt.gpuUtilPct !== null ? (
          <div className="flex justify-between gap-5">
            <span className="text-[var(--ink-secondary)]">GPU Util / Power</span>
            <span className="text-[var(--ink)]">
              {formatInt(pt.gpuUtilPct, "%")}
              {pt.gpuPowerW !== null ? ` · ${formatNum(pt.gpuPowerW, 0, "W")}` : ""}
            </span>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function EmptyScatter({ message }: { message: string }) {
  return (
    <div className="h-[228px] flex items-center justify-center text-xs mono text-[var(--ink-muted)] border border-dashed border-[var(--rule)] rounded-lg px-4 text-center">
      {message}
    </div>
  );
}

export function CorrelationScatterPanel({ runs, chatTimings, inferenceEvents, history }: Props) {
  const [prefillMetric, setPrefillMetric] = useState<"prefillS" | "prefillTps">("prefillS");

  const promptPoints = useMemo(
    () => extractPromptPrefillScatter(inferenceEvents, chatTimings),
    [inferenceEvents, chatTimings],
  );
  const acceptPoints = useMemo(
    () => extractAcceptDecodeScatter(runs, inferenceEvents),
    [runs, inferenceEvents],
  );
  const { tempPoints, vramPoints } = useMemo(
    () => extractHardwareDecodeScatter({ runs, history, inferenceEvents, chatTimings }),
    [runs, history, inferenceEvents, chatTimings],
  );

  const promptGroups = useMemo(() => groupBy(promptPoints, (p) => p.group), [promptPoints]);
  const acceptGroups = useMemo(() => groupBy(acceptPoints, (p) => p.group), [acceptPoints]);
  const tempGroups = useMemo(() => groupBy(tempPoints, (p) => p.group), [tempPoints]);
  const vramGroups = useMemo(() => groupBy(vramPoints, (p) => p.group), [vramPoints]);

  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
            Telemetry Correlations
          </h2>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            Prompt scaling, speculative acceptance efficiency, thermal behavior, and VRAM pressure vs throughput
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* 1. Prompt Length vs Prefill Time / Prefill tok/s */}
        <div className="panel p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-[var(--ink)]">
                Prompt Length vs {prefillMetric === "prefillS" ? "Prefill Latency" : "Prefill Speed"}
              </h3>
              <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
                {promptPoints.length} turns · X: prefilled tokens · Y:{" "}
                {prefillMetric === "prefillS" ? "prefill (s)" : "prefill (tok/s)"}
              </p>
            </div>
            <div
              className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono"
              role="group"
              aria-label="Prefill scatter metric"
            >
              <button
                type="button"
                onClick={() => setPrefillMetric("prefillS")}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  prefillMetric === "prefillS"
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                Time (s)
              </button>
              <button
                type="button"
                onClick={() => setPrefillMetric("prefillTps")}
                className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                  prefillMetric === "prefillTps"
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                Speed (tok/s)
              </button>
            </div>
          </div>

          {promptPoints.length === 0 ? (
            <EmptyScatter message="No turns with both prompt token count and prefill duration in current filter." />
          ) : (
            <div className="h-[228px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 8, right: 24, left: -2, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis
                    type="number"
                    dataKey="promptTokens"
                    name="Prompt tokens"
                    tick={AXIS_TICK_STYLE}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                    tickFormatter={(v: number) => formatCompactTokens(v)}
                  />
                  <YAxis
                    type="number"
                    dataKey={prefillMetric}
                    name={prefillMetric === "prefillS" ? "Prefill (s)" : "Prefill (tok/s)"}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    unit={prefillMetric === "prefillS" ? "s" : ""}
                    width={prefillMetric === "prefillS" ? 44 : 52}
                  />
                  <ZAxis range={[36, 36]} />
                  <Tooltip
                    content={<PromptPrefillTooltip />}
                    cursor={{ strokeDasharray: "3 3", stroke: "var(--rule-strong)" }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={8} />
                  {promptGroups.map(([name, pts], idx) => {
                    const style = SERIES_STYLES[idx % SERIES_STYLES.length] ?? { color: CHART_COLORS.blueBright, shape: "circle" as const };
                    return (
                      <Scatter
                        key={name}
                        name={name}
                        data={pts}
                        fill={style.color}
                        fillOpacity={0.82}
                        shape={style.shape}
                        isAnimationActive={false}
                      />
                    );
                  })}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 2. Speculative Draft Accept % vs Decode tok/s */}
        <div className="panel p-4 flex flex-col gap-3">
          <div>
            <h3 className="text-xs font-semibold text-[var(--ink)]">
              Speculative Draft Accept % vs Decode Speed
            </h3>
            <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
              {acceptPoints.length} runs · X: draft accept (%) · Y: decode (tok/s)
            </p>
          </div>

          {acceptPoints.length === 0 ? (
            <EmptyScatter message="No runs with both speculative draft accept % and decode tok/s in current filter." />
          ) : (
            <div className="h-[228px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 8, right: 14, left: -6, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis
                    type="number"
                    dataKey="acceptPct"
                    name="Draft accept"
                    domain={["auto", 100]}
                    unit="%"
                    tick={AXIS_TICK_STYLE}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                  />
                  <YAxis
                    type="number"
                    dataKey="decodeTps"
                    name="Decode tok/s"
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={46}
                  />
                  <ZAxis range={[32, 32]} />
                  <Tooltip
                    content={<AcceptDecodeTooltip />}
                    cursor={{ strokeDasharray: "3 3", stroke: "var(--rule-strong)" }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={8} />
                  {acceptGroups.map(([name, pts], idx) => {
                    const style = SERIES_STYLES[idx % SERIES_STYLES.length] ?? { color: CHART_COLORS.emeraldBright, shape: "circle" as const };
                    return (
                      <Scatter
                        key={name}
                        name={name}
                        data={pts}
                        fill={style.color}
                        fillOpacity={0.78}
                        shape={style.shape}
                        isAnimationActive={false}
                      />
                    );
                  })}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 3. GPU Temperature (°C) vs Decode tok/s */}
        <div className="panel p-4 flex flex-col gap-3">
          <div>
            <h3 className="text-xs font-semibold text-[var(--ink)]">
              GPU Temperature (°C) vs Decode Speed
            </h3>
            <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
              {tempPoints.length} samples · X: RTX 3070 temp (°C, 80°C guard) · Y: decode (tok/s)
            </p>
          </div>

          {tempPoints.length === 0 ? (
            <EmptyScatter message="No hardware temperature samples paired with decode throughput yet." />
          ) : (
            <div className="h-[228px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 8, right: 14, left: -6, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis
                    type="number"
                    dataKey="gpuTempC"
                    name="GPU Temp"
                    domain={[30, 85]}
                    unit="°C"
                    tick={AXIS_TICK_STYLE}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                  />
                  <YAxis
                    type="number"
                    dataKey="decodeTps"
                    name="Decode tok/s"
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={46}
                  />
                  <ZAxis range={[34, 34]} />
                  <ReferenceLine
                    x={80}
                    stroke={CHART_COLORS.rose}
                    strokeDasharray="4 4"
                    strokeWidth={1.25}
                    label={{
                      value: "80°C guard",
                      position: "insideTopRight",
                      fill: CHART_COLORS.rose,
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                      dx: -6,
                    }}
                  />
                  <Tooltip
                    content={<HardwareScatterTooltip />}
                    cursor={{ strokeDasharray: "3 3", stroke: "var(--rule-strong)" }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={8} />
                  {tempGroups.map(([name, pts], idx) => {
                    const style = SERIES_STYLES[idx % SERIES_STYLES.length] ?? { color: CHART_COLORS.amberBright, shape: "circle" as const };
                    return (
                      <Scatter
                        key={name}
                        name={name}
                        data={pts}
                        fill={style.color}
                        fillOpacity={0.78}
                        shape={style.shape}
                        isAnimationActive={false}
                      />
                    );
                  })}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 4. VRAM Used (MiB) vs Decode tok/s */}
        <div className="panel p-4 flex flex-col gap-3">
          <div>
            <h3 className="text-xs font-semibold text-[var(--ink)]">
              VRAM Used (MiB) vs Decode Speed
            </h3>
            <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
              {vramPoints.length} samples · X: VRAM (MiB, 8,192 MiB ceiling) · Y: decode (tok/s)
            </p>
          </div>

          {vramPoints.length === 0 ? (
            <EmptyScatter message="No runs or snapshots with both VRAM (MiB) and decode tok/s in current filter." />
          ) : (
            <div className="h-[228px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 18, right: 18, left: -6, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" />
                  <XAxis
                    type="number"
                    dataKey="vramMib"
                    name="VRAM Used"
                    domain={[0, 8400]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={{ stroke: "var(--rule)" }}
                    tickLine={false}
                    tickFormatter={(v: number) => `${Math.round(v)}`}
                  />
                  <YAxis
                    type="number"
                    dataKey="decodeTps"
                    name="Decode tok/s"
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={46}
                  />
                  <ZAxis range={[32, 32]} />
                  <ReferenceLine
                    x={8192}
                    stroke={CHART_COLORS.slate}
                    strokeDasharray="4 4"
                    strokeWidth={1.25}
                    label={{
                      value: "8 GiB",
                      position: "top",
                      fill: "var(--chart-axis)",
                      fontSize: 10,
                      fontFamily: "var(--mono)",
                      dx: -10,
                    }}
                  />
                  <Tooltip
                    content={<HardwareScatterTooltip />}
                    cursor={{ strokeDasharray: "3 3", stroke: "var(--rule-strong)" }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={8} />
                  {vramGroups.map(([name, pts], idx) => {
                    const style = SERIES_STYLES[idx % SERIES_STYLES.length] ?? { color: CHART_COLORS.violetBright, shape: "circle" as const };
                    return (
                      <Scatter
                        key={name}
                        name={name}
                        data={pts}
                        fill={style.color}
                        fillOpacity={0.78}
                        shape={style.shape}
                        isAnimationActive={false}
                      />
                    );
                  })}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
