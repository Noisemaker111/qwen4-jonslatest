import {
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { QUALITY_BAR_LABEL, QUALITY_KLD_BAR, bestByKld, meetsQualityBar } from "@/lib/goal";
import type { QualityFrontierPoint } from "@/lib/quality";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";

interface Props {
  points: readonly QualityFrontierPoint[];
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: QualityFrontierPoint }>;
}

export function qualityBarFill(pt: QualityFrontierPoint): string {
  if (pt.isReference) return CHART_COLORS.slate;
  if (meetsQualityBar(pt)) return CHART_COLORS.emerald;
  return CHART_COLORS.amber;
}

export function qualityBarStatus(pt: QualityFrontierPoint): string {
  if (pt.isReference) return pt.kld > 0 ? "the bar" : "yardstick";
  if (!(pt.kld > 0)) return "no KLD yet";
  return meetsQualityBar(pt) ? "meets bar" : `+${(pt.kld - QUALITY_KLD_BAR).toFixed(4)} over`;
}

function QualityTooltip({ active, payload }: CustomTooltipProps) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  const meets = meetsQualityBar(pt);

  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2.5 text-xs shadow-xl">
      <div className="flex items-center justify-between gap-4 border-b border-[var(--rule)] pb-1.5 mb-1.5">
        <span className="font-semibold text-[var(--ink)]">{pt.label}</span>
        <span className={`mono text-[10px] ${meets ? "text-[var(--ok)]" : "text-[var(--ink-muted)]"}`}>
          {qualityBarStatus(pt)}
        </span>
      </div>
      <div className="space-y-1 mono text-[11px]">
        <div className="flex items-center justify-between gap-6">
          <span className="text-[var(--ink-secondary)]">Mean KLD</span>
          <span className="font-semibold text-[var(--ink)]">{pt.kld > 0 ? pt.kld.toFixed(4) : "—"}</span>
        </div>
        <div className="flex items-center justify-between gap-6">
          <span className="text-[var(--ink-secondary)]">Same top-p</span>
          <span className="text-[var(--ink)]">{pt.sameTopP.toFixed(2)}%</span>
        </div>
        {pt.shard1Gb > 0 ? (
          <div className="flex items-center justify-between gap-6">
            <span className="text-[var(--ink-secondary)]">Shard 1 size</span>
            <span className="text-[var(--ink)]">
              {pt.shard1Gb.toFixed(1)} GB {pt.bpw > 0 ? `(${pt.bpw.toFixed(1)} bpw)` : ""}
            </span>
          </div>
        ) : null}
      </div>
      <div className="mt-1.5 pt-1.5 border-t border-[var(--rule)] text-[10px] mono text-[var(--ink-muted)]">
        Source: {pt.source}
      </div>
    </div>
  );
}

export function QualityFrontierChart({ points }: Props) {
  const best = bestByKld(points);
  const meeting = points.filter((p) => meetsQualityBar(p)).length;
  const kldTop = Math.ceil(Math.max(0.075, ...points.map((p) => p.kld)) / 0.025) * 0.025;
  const kldTicks = Array.from({ length: Math.round(kldTop / 0.025) + 1 }, (_, i) => Math.round(i * 25) / 1000);

  return (
    <div className="panel p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink)] tracking-tight">
            Quality — distance from the full model (KLD, lower is better)
          </h2>
          <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
            goal {QUALITY_BAR_LABEL}, dashed line (Q8_0 vs BF16, same backend) · best{" "}
            {best ? `${best.shortLabel} ${best.kld.toFixed(4)}` : "—"} · line = Same top-p
          </p>
        </div>
        <span className={`mono text-[11px] font-medium ${meeting > 0 ? "text-[var(--ok)]" : "text-[var(--warn)]"}`}>
          {meeting} {meeting === 1 ? "build meets" : "builds meet"} the bar
        </span>
      </div>

      <div className="h-[246px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={[...points]} margin={{ top: 12, right: 8, left: 0, bottom: 2 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
            <XAxis
              dataKey="shortLabel"
              tick={{ ...AXIS_TICK_STYLE, fontSize: points.length > 8 ? 9 : 10 }}
              axisLine={{ stroke: "var(--rule)" }}
              tickLine={false}
              interval={0}
              angle={points.length > 5 ? -45 : 0}
              textAnchor={points.length > 5 ? "end" : "middle"}
              height={points.length > 5 ? 64 : 24}
            />
            <YAxis
              yAxisId="kld"
              domain={[0, kldTop]}
              ticks={kldTicks}
              tick={AXIS_TICK_STYLE}
              axisLine={false}
              tickLine={false}
              width={50}
            />
            <YAxis
              yAxisId="topp"
              orientation="right"
              domain={[85, 100]}
              ticks={[85, 90, 95, 100]}
              tick={AXIS_TICK_STYLE}
              axisLine={false}
              tickLine={false}
              unit="%"
              width={40}
            />
            <Tooltip content={<QualityTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
            <Legend wrapperStyle={{ paddingTop: 6, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
            <ReferenceLine
              yAxisId="kld"
              y={QUALITY_KLD_BAR}
              stroke={CHART_COLORS.emerald}
              strokeDasharray="5 4"
              strokeWidth={1.5}
            />
            <Bar yAxisId="kld" dataKey="kld" name="Mean KLD" radius={[4, 4, 0, 0]} maxBarSize={44} isAnimationActive={false}>
              {points.map((pt) => (
                <Cell key={pt.id} fill={qualityBarFill(pt)} fillOpacity={pt.isReference ? 0.6 : 0.92} />
              ))}
            </Bar>
            <Line
              yAxisId="topp"
              type="monotone"
              dataKey="sameTopP"
              name="Same top-p % (vs Q8_0)"
              stroke={CHART_COLORS.slate}
              strokeWidth={1.5}
              dot={{ r: 3, fill: CHART_COLORS.slate, stroke: "var(--surface)", strokeWidth: 1 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
