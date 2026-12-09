import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  formatCuAmount,
  formatCuRate,
  formatDetroitAxisTime,
  formatDetroitFull,
} from "@/lib/format";
import type { ColabCreditsSummary } from "@/lib/colab";
import type { HistoryPoint } from "@/lib/schema";
import { AXIS_TICK_STYLE, CHART_COLORS } from "./chartTheme";

interface CuPoint {
  t: number;
  balance: number;
  rate: number | null;
}

interface Props {
  cuHistory: readonly CuPoint[];
  d1History: readonly HistoryPoint[];
  credits?: ColabCreditsSummary;
}

interface CuDatum {
  label: string;
  ts: number;
  balance: number;
  rate: number | null;
}

function CuTooltip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: CuDatum }> }) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;
  return (
    <div className="rounded-lg border border-[var(--tooltip-border)] bg-[var(--tooltip-bg)] px-3 py-2 text-xs shadow-lg mono">
      <div className="text-[var(--ink-muted)] mb-1">{formatDetroitFull(pt.ts)}</div>
      <div className="font-semibold text-[var(--ink)]">{formatCuAmount(pt.balance)}</div>
      {pt.rate !== null ? (
        <div className="text-[11px] text-[var(--ink-muted)]">Burn: {formatCuRate(pt.rate)}</div>
      ) : null}
    </div>
  );
}

export function ColabCuChart({ cuHistory, d1History, credits }: Props) {
  const rawPoints =
    cuHistory.length >= 2
      ? cuHistory.map((p) => ({
          ts: p.t < 1e12 ? p.t * 1000 : p.t,
          balance: p.balance,
          rate: p.rate,
        }))
      : d1History
          .filter((p) => p.colabCu !== null)
          .map((p) => ({
            ts: p.ts,
            balance: p.colabCu ?? 0,
            rate: p.colabRate,
          }));

  const summaryStrip = credits ? (
    <div className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[var(--rule)] border border-[var(--rule)] rounded-md bg-[var(--surface-elevated)] text-xs mono">
      <div className="px-3 py-2 min-w-0">
        <div className="text-[10.5px] text-[var(--ink-muted)]">Remaining CU</div>
        <div className="font-semibold text-[var(--ink)] mt-0.5 truncate">{credits.remainingValueLabel}</div>
        <div className="text-[10px] text-[var(--ink-dim)] truncate">of {credits.planBudgetLabel}</div>
      </div>
      <div className="px-3 py-2 min-w-0">
        <div className="text-[10.5px] text-[var(--ink-muted)]">Burn Rate</div>
        <div className="font-semibold text-[var(--ink)] mt-0.5 truncate">{credits.burnLabel}</div>
        <div className="text-[10px] text-[var(--ink-dim)] truncate">
          {credits.activeGpuCount > 0
            ? `${credits.activeGpuCount} GPU${credits.activeGpuCount === 1 ? "" : "s"} (${credits.gpuChipSummary})`
            : "No active burn"}
        </div>
      </div>
      <div className="px-3 py-2 min-w-0">
        <div className="text-[10.5px] text-[var(--ink-muted)]">Runway</div>
        <div className="font-semibold text-[var(--ink)] mt-0.5 truncate">{credits.runwayShortLabel}</div>
        <div className="text-[10px] text-[var(--ink-dim)] truncate">at current burn</div>
      </div>
      <div className="px-3 py-2 min-w-0">
        <div className="text-[10.5px] text-[var(--ink-muted)]">Cost</div>
        <div className="font-semibold text-[var(--ok)] mt-0.5 truncate">{credits.costShortLabel}</div>
        <div className="text-[10px] text-[var(--ink-dim)] truncate">{credits.gcpCreditShortLabel}</div>
      </div>
    </div>
  ) : null;

  if (rawPoints.length < 2) {
    return (
      <div className="space-y-3">
        {summaryStrip}
        <div className="h-[188px] flex items-center justify-center text-xs text-[var(--ink-muted)] mono border border-dashed border-[var(--rule)] rounded-md">
          CU history populates automatically from colab/usage.csv and live D1 snapshots.
        </div>
      </div>
    );
  }

  const minTs = rawPoints[0]?.ts ?? 0;
  const maxTs = rawPoints[rawPoints.length - 1]?.ts ?? minTs;
  const spanMs = Math.max(0, maxTs - minTs);

  const series: CuDatum[] = rawPoints.map((p) => ({
    label: formatDetroitAxisTime(p.ts, spanMs),
    ts: p.ts,
    balance: p.balance,
    rate: p.rate,
  }));

  const firstVal = series[0]?.balance ?? 0;
  const lastVal = series[series.length - 1]?.balance ?? firstVal;
  const delta = lastVal - firstVal;
  const minRaw = Math.min(...series.map((s) => s.balance));
  const maxRaw = Math.max(...series.map((s) => s.balance));
  const pad = Math.max(4, Math.ceil((maxRaw - minRaw) * 0.1));
  const minV = Math.max(0, Math.floor(minRaw - pad));
  const maxV = Math.ceil(maxRaw + pad);

  return (
    <div className="space-y-2.5">
      {summaryStrip}
      <div className="flex items-center justify-between text-[11px] mono text-[var(--ink-muted)]">
        <span>{series.length} samples · Detroit EST</span>
        <span className={delta < 0 ? "text-[var(--warn)]" : "text-[var(--ok)]"}>
          Δ {delta >= 0 ? "+" : "-"}
          {formatCuAmount(Math.abs(delta))}
        </span>
      </div>
      <div className="h-[188px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={series} margin={{ top: 8, right: 16, left: 0, bottom: 2 }}>
            <defs>
              <linearGradient id="cuBlue" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={CHART_COLORS.cyan} stopOpacity={0.22} />
                <stop offset="95%" stopColor={CHART_COLORS.cyan} stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--chart-grid)" vertical={false} />
            <XAxis
              dataKey="label"
              tick={AXIS_TICK_STYLE}
              axisLine={{ stroke: "var(--rule)" }}
              tickLine={false}
              interval="preserveStartEnd"
              minTickGap={68}
              padding={{ left: 8, right: 16 }}
            />
            <YAxis
              domain={[minV, maxV]}
              tick={AXIS_TICK_STYLE}
              axisLine={false}
              tickLine={false}
              width={52}
              tickFormatter={(v: number) => Math.round(v).toLocaleString("en-US")}
            />
            <Tooltip content={<CuTooltip />} />
            <Area
              type="monotone"
              dataKey="balance"
              name="CU Balance"
              stroke={CHART_COLORS.cyan}
              strokeWidth={2}
              fill="url(#cuBlue)"
              dot={false}
              activeDot={{ r: 4, fill: CHART_COLORS.cyan }}
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
