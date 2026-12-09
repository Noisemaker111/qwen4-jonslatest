import { formatDetroitAxisTime, formatDetroitTime } from "@/lib/format";
import type { TimeRange } from "@/lib/schema";

export const CHART_COLORS = {
  blue: "#2563eb",
  blueBright: "#2563eb",
  emerald: "#059669",
  emeraldBright: "#059669",
  amber: "#d97706",
  amberBright: "#d97706",
  violet: "#7c3aed",
  violetBright: "#7c3aed",
  cyan: "#0891b2",
  rose: "#e11d48",
  red: "#dc2626",
  redBright: "#dc2626",
  slate: "#64748b",
} as const;

export const AXIS_TICK_STYLE = {
  fill: "var(--chart-axis)",
  fontSize: 11,
  fontFamily: "var(--mono)",
};

export const TIME_RANGES: ReadonlyArray<{ id: TimeRange; label: string }> = [
  { id: "1h", label: "1h" },
  { id: "6h", label: "6h" },
  { id: "24h", label: "24h" },
  { id: "7d", label: "7d" },
  { id: "all", label: "All" },
];

const RANGE_MS: Record<Exclude<TimeRange, "all">, number> = {
  "1h": 3_600_000,
  "6h": 6 * 3_600_000,
  "24h": 24 * 3_600_000,
  "7d": 7 * 86_400_000,
};

export function filterByTimeRange<T>(
  items: readonly T[],
  getTsMs: (item: T) => number | null | undefined,
  range: TimeRange,
  nowMs = Date.now(),
): T[] {
  if (range === "all") return [...items];
  const cutoff = nowMs - RANGE_MS[range];
  return items.filter((item) => {
    const ts = getTsMs(item);
    return ts !== null && ts !== undefined && Number.isFinite(ts) && ts >= cutoff;
  });
}

export function parseIsoToMs(ts: string | null | undefined): number | null {
  if (!ts) return null;
  const parsed = Date.parse(ts);
  return Number.isFinite(parsed) ? parsed : null;
}

/** Short America/Detroit 12-hour axis time (`4:23 PM`). */
export function formatShortTime(tsMs: number): string {
  return formatDetroitTime(tsMs);
}

/** Range-aware America/Detroit 12-hour axis time (`4:23 PM` or `Dec 5, 4:23 PM`). */
export function formatRangeTime(tsMs: number, spanMs: number): string {
  return formatDetroitAxisTime(tsMs, spanMs);
}

export function TimeRangeSelector({
  value,
  onChange,
}: {
  value: TimeRange;
  onChange: (next: TimeRange) => void;
}) {
  return (
    <div
      className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface-subtle)] p-0.5 text-[11px] mono"
      role="group"
      aria-label="Time range"
    >
      {TIME_RANGES.map((opt) => (
        <button
          key={opt.id}
          type="button"
          onClick={() => onChange(opt.id)}
          className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${
            value === opt.id
              ? "bg-[var(--accent)] text-white font-medium"
              : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}
