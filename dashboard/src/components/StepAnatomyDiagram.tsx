import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FactsData } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";

interface Props {
  facts: FactsData;
}

const SEGMENT_COLORS = [
  CHART_COLORS.blue,
  CHART_COLORS.amber,
  CHART_COLORS.violet,
  CHART_COLORS.emerald,
  CHART_COLORS.cyan,
];

interface StepRow {
  shortName: string;
  part: string;
  today: number;
  floor: number;
  headroom: number;
  lever: string;
}

function StepTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: StepRow }> }) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl">
      <div className="font-semibold text-[var(--ink)] border-b border-[var(--rule)] pb-1 mb-1">{row.part}</div>
      <div className="space-y-0.5 mono text-[11px]">
        <div>Measured ref: <strong style={{ color: CHART_COLORS.blueBright }}>{row.today.toFixed(2)} ms</strong></div>
        <div>Byte floor: <strong style={{ color: CHART_COLORS.emeraldBright }}>{row.floor.toFixed(2)} ms</strong></div>
        <div>Headroom: <strong className="text-[var(--ok)]">-{row.headroom.toFixed(2)} ms</strong></div>
      </div>
      <div className="text-[11px] text-[var(--ink-muted)] mt-1.5 max-w-[260px]">{row.lever}</div>
    </div>
  );
}

export function StepAnatomyDiagram({ facts }: Props) {
  const parts = facts.stepAnatomy;
  const totalToday = parts.reduce((acc, p) => acc + p.today, 0);
  const totalFloor = parts.reduce((acc, p) => acc + p.floor, 0);

  const chartData: StepRow[] = parts.map((p) => ({
    shortName: p.part.split("(")[0]?.trim() ?? p.part,
    part: p.part,
    today: p.today,
    floor: p.floor,
    headroom: Math.max(0, p.today - p.floor),
    lever: p.lever,
  }));

  return (
    <div className="space-y-4">
      <div className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs mono">
          <span className="text-[var(--ink-muted)]">
            Per-step latency budget: measured ref <strong className="text-[var(--ink)]">{totalToday.toFixed(2)} ms</strong> (
            {(1000 / Math.max(totalToday, 0.01)).toFixed(0)} tok/s 1-tok) vs byte floor{" "}
            <strong className="text-[var(--ok)]">{totalFloor.toFixed(2)} ms</strong> (
            {(1000 / Math.max(totalFloor, 0.01)).toFixed(0)} tok/s 1-tok)
          </span>
        </div>

        <div className="h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 4, right: 20, left: 10, bottom: 2 }}
              barGap={4}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" horizontal={false} />
              <XAxis type="number" tick={AXIS_TICK_STYLE} axisLine={{ stroke: "var(--rule)" }} tickLine={false} unit=" ms" />
              <YAxis
                type="category"
                dataKey="shortName"
                tick={AXIS_TICK_STYLE}
                axisLine={false}
                tickLine={false}
                width={175}
              />
              <Tooltip content={<StepTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
              <Legend wrapperStyle={{ paddingTop: 4, fontSize: 11, fontFamily: "var(--mono)" }} iconSize={9} />
              <Bar dataKey="today" name="Measured ref (ms)" fill={CHART_COLORS.blue} radius={[0, 3, 3, 0]} maxBarSize={16} isAnimationActive={false} />
              <Bar dataKey="floor" name="Byte floor (ms)" fill={CHART_COLORS.emerald} radius={[0, 3, 3, 0]} maxBarSize={16} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="panel overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--rule)] text-[var(--ink-muted)] bg-[var(--surface-subtle)]">
              <th className="py-2.5 px-4 font-medium">Component</th>
              <th className="py-2.5 px-3 font-medium text-right">Measured ref</th>
              <th className="py-2.5 px-3 font-medium text-right">Byte floor</th>
              <th className="py-2.5 px-3 font-medium text-right">Headroom</th>
              <th className="py-2.5 px-4 font-medium">Engineering lever</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--rule)]">
            {parts.map((p, i) => {
              const save = Math.max(0, p.today - p.floor);
              const color = SEGMENT_COLORS[i % SEGMENT_COLORS.length] ?? CHART_COLORS.blue;
              return (
                <tr key={p.part} className="hover:bg-[var(--surface-elevated)]/60">
                  <td className="py-2 px-4 font-medium text-[var(--ink)]">
                    <span className="inline-block w-2 h-2 rounded-xs mr-2 align-middle" style={{ backgroundColor: color }} />
                    {p.part}
                  </td>
                  <td className="py-2 px-3 text-right mono text-[var(--ink)]">{p.today.toFixed(2)} ms</td>
                  <td className="py-2 px-3 text-right mono text-[var(--ink-muted)]">{p.floor.toFixed(2)} ms</td>
                  <td className="py-2 px-3 text-right mono text-[var(--ok)]">-{save.toFixed(2)} ms</td>
                  <td className="py-2 px-4 text-[var(--ink-muted)]">{p.lever}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
