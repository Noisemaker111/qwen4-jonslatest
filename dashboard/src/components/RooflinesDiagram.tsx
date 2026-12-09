import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { MeasuredLatestSummary } from "@/lib/quality";
import type { FactsData } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";

interface Props {
  facts: FactsData;
  summary: MeasuredLatestSummary;
}

interface RooflineRow {
  label: string;
  tps: number;
  kind: string;
  note: string;
}

function RooflineTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: RooflineRow }> }) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-xl">
      <div className="font-semibold text-[var(--ink)]">{row.label}</div>
      <div className="mono text-[11px] text-[var(--accent-bright)] mt-0.5">{row.tps.toFixed(1)} tok/s</div>
      <div className="text-[11px] text-[var(--ink-muted)] mt-1">{row.note}</div>
    </div>
  );
}

export function RooflinesDiagram({ facts, summary }: Props) {
  const decodeMeasured =
    summary.decodeTpsEvalLatest.kind === "measured"
      ? summary.decodeTpsEvalLatest.value
      : (summary.decodeTpsWarm?.value ?? summary.decodeTpsCold.value);

  const rows: RooflineRow[] = [
    {
      label: "llama.cpp 4-bit",
      tps: 28.1,
      kind: "baseline",
      note: "Legacy 262K llama.cpp baseline (1.2 GiB cache)",
    },
    {
      label: "PolyStrata Latest",
      tps: Math.round(decodeMeasured * 10) / 10,
      kind: "measured",
      note: `Measured ${summary.decodeTpsEvalLatest.sourceRef} · 266K BasinKV + blk.40 MTP`,
    },
    {
      label: "+ DFlash2 Target",
      tps: 200,
      kind: "target",
      note: "Lossless OBLITERATUS-recalibrated DFlash2 target",
    },
    {
      label: "Serial Byte Roofline",
      tps: 393,
      kind: "roofline",
      note: `${facts.hardware.vramBwGbs} GB/s VRAM + ${facts.hardware.pcieGbsMeasured} GB/s PCIe (4-tok verify)`,
    },
    {
      label: "8-Wide Draft Roofline",
      tps: 610,
      kind: "roofline",
      note: "Hidden misses + PCIe/DDR4 overlap + 8-wide draft tree",
    },
  ];

  const colorFor = (kind: string) => {
    if (kind === "measured") return CHART_COLORS.blue;
    if (kind === "target") return CHART_COLORS.emerald;
    if (kind === "roofline") return CHART_COLORS.violet;
    return CHART_COLORS.slate;
  };

  return (
    <div className="panel p-4 space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-sm font-semibold text-[var(--ink)]">Decode Throughput vs Hardware Physics Rooflines</span>
        <span className="text-[11px] mono text-[var(--ink-muted)]">
          {facts.hardware.gpu} ({facts.hardware.vramBwGbs} GB/s VRAM · {facts.hardware.pcieGbsMeasured} GB/s PCIe)
        </span>
      </div>
      <div className="h-[220px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, left: 10, bottom: 2 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" horizontal={false} />
            <XAxis type="number" tick={AXIS_TICK_STYLE} axisLine={{ stroke: "var(--rule)" }} tickLine={false} unit=" tok/s" />
            <YAxis type="category" dataKey="label" tick={AXIS_TICK_STYLE} axisLine={false} tickLine={false} width={155} />
            <Tooltip content={<RooflineTooltip />} cursor={{ fill: "rgba(148, 163, 184, 0.08)" }} />
            <Bar dataKey="tps" name="Decode tok/s" radius={[0, 4, 4, 0]} maxBarSize={24} isAnimationActive={false}>
              {rows.map((r) => (
                <Cell key={r.label} fill={colorFor(r.kind)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
