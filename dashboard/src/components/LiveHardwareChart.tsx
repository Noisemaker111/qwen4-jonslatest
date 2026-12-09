import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  convertRamSampleToGib,
  formatDetroitFull,
  formatInt,
  formatNum,
} from "@/lib/format";
import { useTelemetryHistory } from "@/lib/query";
import type { HistoryPoint, PcTelemetry, TimeRange } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS, TimeRangeSelector, formatRangeTime } from "./chartTheme";

interface Props {
  pc: PcTelemetry;
  history?: readonly HistoryPoint[];
}

type TelemetryView = "gpu" | "memory";

interface TelemetryPoint {
  tLabel: string;
  ts: number;
  gpuUtil: number | null;
  gpuTempC: number | null;
  gpuVramMib: number | null;
  ramUsedGib: number | null;
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: TelemetryPoint }>;
}

function HardwareTooltip({ active, payload }: CustomTooltipProps) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono">
      <div className="text-[var(--ink-muted)] border-b border-[var(--rule)] pb-1 mb-1.5">
        {formatDetroitFull(pt.ts)}
      </div>
      <div className="space-y-1 text-[11px]">
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">GPU Util</span>
          <span style={{ color: CHART_COLORS.blue }}>{formatInt(pt.gpuUtil, "%")}</span>
        </div>
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">VRAM</span>
          <span style={{ color: CHART_COLORS.violet }}>{formatInt(pt.gpuVramMib, " MiB")}</span>
        </div>
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Temp</span>
          <span style={{ color: CHART_COLORS.amber }}>{formatInt(pt.gpuTempC, "°C")}</span>
        </div>
        <div className="flex justify-between gap-5">
          <span className="text-[var(--ink-secondary)]">Host RAM</span>
          <span style={{ color: CHART_COLORS.emerald }}>{formatNum(pt.ramUsedGib, 1, " GiB")}</span>
        </div>
      </div>
    </div>
  );
}

export function LiveHardwareChart({ pc, history: fallbackHistory }: Props) {
  const [view, setView] = useState<TelemetryView>("gpu");
  const [range, setRange] = useState<TimeRange>("all");
  const { data: historyResp } = useTelemetryHistory(range);

  const sourcePoints = historyResp?.points ?? (range === "all" ? (fallbackHistory ?? []) : []);
  const filtered = sourcePoints.filter((p) => p.gpuUtil !== null || p.gpuVramMib !== null || p.gpuTempC !== null);
  const spanMs =
    filtered.length >= 2 ? Math.max(0, (filtered[filtered.length - 1]?.ts ?? 0) - (filtered[0]?.ts ?? 0)) : 0;

  const ramTotalHint = pc.ram?.totalGb ?? 68.6;
  const rawPoints: TelemetryPoint[] = filtered.map((p) => ({
    tLabel: formatRangeTime(p.ts, spanMs),
    ts: p.ts,
    gpuUtil: p.gpuUtil,
    gpuTempC: p.gpuTempC,
    gpuVramMib: p.gpuVramMib,
    ramUsedGib: convertRamSampleToGib(p.ramUsedGb, ramTotalHint),
  }));

  if (rawPoints.length === 0 && (pc.gpu.utilPct !== null || pc.gpu.vramUsedMib !== null)) {
    const now = Date.now();
    rawPoints.push({
      tLabel: formatRangeTime(now, 0),
      ts: now,
      gpuUtil: pc.gpu.utilPct,
      gpuTempC: pc.gpu.tempC,
      gpuVramMib: pc.gpu.vramUsedMib,
      ramUsedGib: convertRamSampleToGib(pc.ram?.usedGb ?? null, ramTotalHint),
    });
  }

  const totalCount = historyResp?.totalCount ?? rawPoints.length;

  return (
    <div className="panel overflow-hidden flex flex-col">
      <div className="px-4 py-3 border-b border-[var(--rule)] flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
            Local Hardware Timeline
          </h2>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            RTX 3070 &amp; 64 GB RAM · {totalCount} D1 samples{historyResp?.downsampled ? ` → ${rawPoints.length} bucketed` : ""} · Detroit EST
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono">
            <button
              type="button"
              onClick={() => setView("gpu")}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                view === "gpu"
                  ? "bg-[var(--accent)] text-white font-medium"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              GPU &amp; Temp
            </button>
            <button
              type="button"
              onClick={() => setView("memory")}
              className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
                view === "memory"
                  ? "bg-[var(--violet)] text-white font-medium"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              VRAM &amp; RAM
            </button>
          </div>
          <TimeRangeSelector value={range} onChange={setRange} />
        </div>
      </div>

      {/* Live D1 time-series chart */}
      <div className="p-4 h-[256px] w-full">
        {rawPoints.length === 0 ? (
          <div className="h-full flex items-center justify-center text-xs mono text-[var(--ink-muted)]">
            Waiting for D1 telemetry history points…
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={rawPoints} margin={{ top: 6, right: 12, left: 0, bottom: 0 }}>
              <defs>
                <linearGradient id="hwBlue" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={CHART_COLORS.blue} stopOpacity={0.22} />
                  <stop offset="95%" stopColor={CHART_COLORS.blue} stopOpacity={0.01} />
                </linearGradient>
                <linearGradient id="hwAmber" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={CHART_COLORS.amber} stopOpacity={0.16} />
                  <stop offset="95%" stopColor={CHART_COLORS.amber} stopOpacity={0.01} />
                </linearGradient>
                <linearGradient id="hwViolet" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={CHART_COLORS.violet} stopOpacity={0.22} />
                  <stop offset="95%" stopColor={CHART_COLORS.violet} stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
              <XAxis
                dataKey="tLabel"
                tick={AXIS_TICK_STYLE}
                axisLine={{ stroke: "var(--rule)" }}
                tickLine={false}
                interval="preserveStartEnd"
                minTickGap={56}
              />
              {view === "gpu" ? (
                <>
                  <YAxis
                    yAxisId="left"
                    domain={[0, 100]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={40}
                    unit="%"
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    domain={[20, 90]}
                    tick={{ ...AXIS_TICK_STYLE, fill: CHART_COLORS.amber }}
                    axisLine={false}
                    tickLine={false}
                    width={36}
                    unit="°"
                  />
                  <Tooltip content={<HardwareTooltip />} />
                  <Legend wrapperStyle={{ paddingTop: 2, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                  <Area
                    yAxisId="left"
                    type="monotone"
                    dataKey="gpuUtil"
                    name="GPU %"
                    stroke={CHART_COLORS.blue}
                    strokeWidth={1.75}
                    fill="url(#hwBlue)"
                    dot={rawPoints.length <= 12 ? { r: 3, fill: CHART_COLORS.blue } : false}
                    isAnimationActive={false}
                  />
                  <Area
                    yAxisId="right"
                    type="monotone"
                    dataKey="gpuTempC"
                    name="Temp °C"
                    stroke={CHART_COLORS.amber}
                    strokeWidth={1.75}
                    fill="url(#hwAmber)"
                    dot={rawPoints.length <= 12 ? { r: 3, fill: CHART_COLORS.amber } : false}
                    isAnimationActive={false}
                  />
                </>
              ) : (
                <>
                  <YAxis
                    yAxisId="left"
                    domain={[0, 8192]}
                    ticks={[0, 2048, 4096, 6144, 8192]}
                    tick={AXIS_TICK_STYLE}
                    axisLine={false}
                    tickLine={false}
                    width={46}
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    domain={[0, 64]}
                    ticks={[0, 16, 32, 48, 64]}
                    tick={{ ...AXIS_TICK_STYLE, fill: CHART_COLORS.emerald }}
                    axisLine={false}
                    tickLine={false}
                    width={42}
                    unit="G"
                  />
                  <Tooltip content={<HardwareTooltip />} />
                  <Legend wrapperStyle={{ paddingTop: 2, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
                  <Area
                    yAxisId="left"
                    type="monotone"
                    dataKey="gpuVramMib"
                    name="VRAM MiB"
                    stroke={CHART_COLORS.violet}
                    strokeWidth={1.75}
                    fill="url(#hwViolet)"
                    dot={rawPoints.length <= 12 ? { r: 3, fill: CHART_COLORS.violet } : false}
                    isAnimationActive={false}
                  />
                  <Area
                    yAxisId="right"
                    type="monotone"
                    dataKey="ramUsedGib"
                    name="RAM GiB"
                    stroke={CHART_COLORS.emerald}
                    strokeWidth={1.75}
                    fill="none"
                    dot={rawPoints.length <= 12 ? { r: 3, fill: CHART_COLORS.emerald } : false}
                    isAnimationActive={false}
                  />
                </>
              )}
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
