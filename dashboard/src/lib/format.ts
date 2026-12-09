export const DETROIT_TIME_ZONE = "America/Detroit";

const detroitTimeFmt = new Intl.DateTimeFormat("en-US", {
  timeZone: DETROIT_TIME_ZONE,
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

const detroitTimeSecFmt = new Intl.DateTimeFormat("en-US", {
  timeZone: DETROIT_TIME_ZONE,
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
  hour12: true,
});

const detroitDateTimeFmt = new Intl.DateTimeFormat("en-US", {
  timeZone: DETROIT_TIME_ZONE,
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

const detroitFullFmt = new Intl.DateTimeFormat("en-US", {
  timeZone: DETROIT_TIME_ZONE,
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  second: "2-digit",
  hour12: true,
  timeZoneName: "short",
});

function normalizeEpochInput(tsMs: number): number {
  return tsMs < 1e12 ? Math.round(tsMs * 1000) : Math.round(tsMs);
}

/** Short Detroit 12-hour axis time, e.g. `4:23 PM`. */
export function formatDetroitTime(tsMs: number): string {
  if (!Number.isFinite(tsMs)) return "—";
  return detroitTimeFmt.format(new Date(normalizeEpochInput(tsMs)));
}

/** Detroit 12-hour clock with seconds, e.g. `4:23:42 PM`. */
export function formatDetroitTimeSec(tsMs: number): string {
  if (!Number.isFinite(tsMs)) return "—";
  return detroitTimeSecFmt.format(new Date(normalizeEpochInput(tsMs)));
}

/** Multi-day Detroit timestamp, e.g. `Dec 5, 4:23 PM`. */
export function formatDetroitDateTime(tsMs: number): string {
  if (!Number.isFinite(tsMs)) return "—";
  return detroitDateTimeFmt.format(new Date(normalizeEpochInput(tsMs)));
}

/** Full tooltip / table Detroit timestamp with EST/EDT zone, e.g. `Dec 5, 4:23:42 PM EST`. */
export function formatDetroitFull(tsMs: number): string {
  if (!Number.isFinite(tsMs)) return "—";
  return detroitFullFmt.format(new Date(normalizeEpochInput(tsMs)));
}

/** Axis tick formatter: `4:23 PM` for single-day ranges, `Dec 5, 4:23 PM` for multi-day ranges. */
export function formatDetroitAxisTime(tsMs: number, spanMs: number): string {
  if (!Number.isFinite(tsMs)) return "—";
  if (spanMs > 20 * 3_600_000) {
    return formatDetroitDateTime(tsMs);
  }
  return formatDetroitTime(tsMs);
}

const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatHourMinute12(hour24: number, minute: number): string {
  const h = ((hour24 % 24) + 24) % 24;
  const period = h >= 12 ? "PM" : "AM";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}:${String(minute).padStart(2, "0")} ${period}`;
}

/**
 * Normalize embedded 24-hour / ISO / STATE.md timestamps into Detroit 12-hour EST/EDT format:
 * - `"2026-12-05 16:14 EST"` -> `"Dec 5, 4:14 PM EST"`
 * - `"16:59"` -> `"4:59 PM"`
 * - `"17:04 EST"` -> `"5:04 PM EST"`
 * - `"2026-12-04 03:29:15 -0500"` -> `"Dec 4, 3:29 AM EST"`
 * - `"2026-12-05T21:14:00Z"` -> `"Dec 5, 4:14 PM EST"`
 */
export function formatStateTimestampDetroit(raw: string | null | undefined): string {
  if (!raw) return "—";
  const trimmed = raw.trim();
  if (!trimmed) return "—";

  const bareClock = /^(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*(EST|EDT|ET))?$/i.exec(trimmed);
  if (bareClock?.[1] && bareClock[2]) {
    const h = Number(bareClock[1]);
    const m = Number(bareClock[2]);
    if (h >= 0 && h <= 23 && m >= 0 && m <= 59) {
      const tz = bareClock[4] ? ` ${bareClock[4].toUpperCase()}` : "";
      return `${formatHourMinute12(h, m)}${tz}`;
    }
  }

  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?\s*(?:Z|[+-]\d{2}:?\d{2})$/i.test(trimmed)) {
    const normalizedIso = trimmed
      .replace(/^(\d{4}-\d{2}-\d{2})\s+/, "$1T")
      .replace(/\s+([+-]\d{2}:?\d{2}|Z)$/i, "$1")
      .replace(/([+-]\d{2})(\d{2})$/, "$1:$2");
    const parsed = Date.parse(normalizedIso);
    if (Number.isFinite(parsed)) {
      const parts = detroitFullFmt.formatToParts(new Date(parsed));
      const month = parts.find((p) => p.type === "month")?.value ?? "";
      const day = parts.find((p) => p.type === "day")?.value ?? "";
      const hour = parts.find((p) => p.type === "hour")?.value ?? "";
      const minute = parts.find((p) => p.type === "minute")?.value ?? "";
      const dayPeriod = parts.find((p) => p.type === "dayPeriod")?.value ?? "";
      const tz = parts.find((p) => p.type === "timeZoneName")?.value ?? "EST";
      return `${month} ${day}, ${hour}:${minute} ${dayPeriod} ${tz}`;
    }
  }

  const ymdClock = /^(\d{4})-(\d{2})-(\d{2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*(EST|EDT|ET|UTC|Z))?$/i.exec(
    trimmed,
  );
  if (ymdClock?.[1] && ymdClock[2] && ymdClock[3] && ymdClock[4] && ymdClock[5]) {
    const year = Number(ymdClock[1]);
    const mo = Number(ymdClock[2]);
    const da = Number(ymdClock[3]);
    const h = Number(ymdClock[4]);
    const m = Number(ymdClock[5]);
    const sec = ymdClock[6] ? Number(ymdClock[6]) : 0;
    const tzTag = (ymdClock[7] ?? "").toUpperCase();
    if (tzTag === "UTC" || tzTag === "Z") {
      const utcMs = Date.UTC(year, mo - 1, da, h, m, sec);
      if (Number.isFinite(utcMs)) {
        const parts = detroitFullFmt.formatToParts(new Date(utcMs));
        const month = parts.find((p) => p.type === "month")?.value ?? "";
        const day = parts.find((p) => p.type === "day")?.value ?? "";
        const hour = parts.find((p) => p.type === "hour")?.value ?? "";
        const minute = parts.find((p) => p.type === "minute")?.value ?? "";
        const dayPeriod = parts.find((p) => p.type === "dayPeriod")?.value ?? "";
        const tz = parts.find((p) => p.type === "timeZoneName")?.value ?? "EST";
        return `${month} ${day}, ${hour}:${minute} ${dayPeriod} ${tz}`;
      }
    }
    const monthName = MONTH_NAMES[mo - 1];
    if (monthName && h >= 0 && h <= 23 && m >= 0 && m <= 59) {
      const zoneSuffix = tzTag === "EDT" ? "EDT" : "EST";
      return `${monthName} ${da}, ${formatHourMinute12(h, m)} ${zoneSuffix}`;
    }
  }

  const ymdOnly = /^(\d{4})-(\d{2})-(\d{2})$/.exec(trimmed);
  if (ymdOnly?.[1] && ymdOnly[2] && ymdOnly[3]) {
    const monthName = MONTH_NAMES[Number(ymdOnly[2]) - 1];
    if (monthName) {
      return `${monthName} ${Number(ymdOnly[3])}, ${ymdOnly[1]}`;
    }
  }

  return trimmed;
}

const DECIMAL_GB_TO_GIB = 1_000_000_000 / (1024 * 1024 * 1024);

export interface NormalizedHostRam {
  usedGib: number;
  totalGib: number;
  pct: number;
}

/**
 * Convert host RAM readings cleanly to binary GiB.
 * Windows `psutil` / decimal GB reporters emit ~68.6 GB on a 64 GiB machine (`68.6 * 1e9 / 2^30 = 63.9 GiB`).
 */
export function normalizeHostRamGib(
  ram: { usedGb: number; totalGb: number; pct: number } | null | undefined,
): NormalizedHostRam | null {
  if (!ram || !Number.isFinite(ram.totalGb) || ram.totalGb <= 0) return null;
  const isDecimalGb = ram.totalGb > 64.5 && ram.totalGb < 72;
  const factor = isDecimalGb ? DECIMAL_GB_TO_GIB : 1;
  const totalGib = Math.round(ram.totalGb * factor * 10) / 10;
  const usedGib = Math.round(ram.usedGb * factor * 10) / 10;
  const pct = Number.isFinite(ram.pct) && ram.pct > 0 ? ram.pct : totalGib > 0 ? (usedGib / totalGib) * 100 : 0;
  return { usedGib, totalGib, pct };
}

export function convertRamSampleToGib(usedGb: number | null, totalGbHint?: number | null): number | null {
  if (usedGb === null || !Number.isFinite(usedGb)) return null;
  const isDecimalGb = totalGbHint !== undefined && totalGbHint !== null ? totalGbHint > 64.5 && totalGbHint < 72 : true;
  const factor = isDecimalGb ? DECIMAL_GB_TO_GIB : 1;
  return Math.round(usedGb * factor * 10) / 10;
}

export function formatHostRamGib(
  ram: { usedGb: number; totalGb: number; pct: number } | null | undefined,
  includePct = true,
): string {
  const norm = normalizeHostRamGib(ram);
  if (!norm) return "—";
  const base = `${norm.usedGib.toFixed(1)} / ${norm.totalGib.toFixed(1)} GiB`;
  return includePct ? `${base} (${Math.round(norm.pct)}%)` : base;
}

export function formatAgeMs(tsMs: number, nowMs = Date.now()): string {
  const diffS = Math.max(0, Math.floor((nowMs - tsMs) / 1000));
  if (diffS < 60) return `${diffS}s ago`;
  const m = Math.floor(diffS / 60);
  if (m < 60) return `${m}m ${diffS % 60}s ago`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m ago`;
}

export function formatDurationS(seconds: number): string {
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function formatNum(val: number | null | undefined, digits = 1, suffix = ""): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${val.toFixed(digits)}${suffix}`;
}

export function formatInt(val: number | null | undefined, suffix = ""): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${Math.round(val).toLocaleString("en-US")}${suffix}`;
}

export function formatCompactTokens(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  if (Math.abs(val) >= 100_000) return `${Math.round(val / 1000)}K`;
  if (Math.abs(val) >= 1000) return `${(val / 1000).toFixed(1)}K`;
  return String(Math.round(val));
}

/** Format Colab Compute Units cleanly: whole comma-separated numbers >= 100 (`1,076 CU`), 1 decimal under 100 (`48.5 CU`). */
export function formatCuAmount(val: number | null | undefined, suffix = " CU"): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs >= 100) {
    return `${Math.round(val).toLocaleString("en-US")}${suffix}`;
  }
  const rounded = Math.round(val * 10) / 10;
  return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)}${suffix}`;
}

/** Format Colab burn rate cleanly without noisy second decimals (`17.2 CU/h` or `0 CU/h`). */
export function formatCuRate(val: number | null | undefined, suffix = " CU/h"): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  if (Math.abs(val) < 0.05) return `0${suffix}`;
  return `${val.toFixed(1)}${suffix}`;
}

/** Format remaining CU runway cleanly (`~62h left`, `~4.5h left`, or `Standby`). */
export function formatRunwayHours(hours: number | null | undefined, suffix = " left"): string {
  if (hours === null || hours === undefined || !Number.isFinite(hours) || hours <= 0) return "Standby";
  if (hours >= 10) return `~${Math.round(hours)}h${suffix}`;
  return `~${hours.toFixed(1)}h${suffix}`;
}

export interface MilestoneInput {
  model?: string | null;
  label?: string | null;
  bin?: string | null;
  spec?: string | null;
  kv?: string | null;
  load?: string | null;
  stage?: string | null;
  kind?: string | null;
  tsMs?: number | null;
  ts?: string | null;
  n?: number | null;
  sourceRef?: string | null;
}

export interface MilestoneLabelResult<T> {
  item: T;
  milestone: string;
  axisLabel: string;
  fullTitle: string;
}

function parseTimestampMs(tsMs: number | null | undefined, ts: string | null | undefined): number | null {
  if (typeof tsMs === "number" && Number.isFinite(tsMs) && tsMs > 0) {
    return tsMs < 1e12 ? Math.round(tsMs * 1000) : Math.round(tsMs);
  }
  if (typeof ts === "string" && ts.trim().length > 0) {
    const parsed = Date.parse(ts);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return null;
}

/** Short Detroit 12-hour stamp for milestone disambiguation (`4:23 PM` or `Dec 5, 4:23 PM`). */
export function formatShortStamp(tsMs: number, includeDate = false): string {
  return includeDate ? formatDetroitDateTime(tsMs) : formatDetroitTime(tsMs);
}

function cleanFallbackSlug(raw: string): string {
  const stripped = raw
    .replace(/\.gguf$/i, "")
    .replace(/^.*[\\/]/, "")
    .replace(/\bHumanEval and GSM8K sample\b/gi, "")
    .replace(/^qwen4-\d+-/i, "")
    .replace(/^qwen4-/i, "")
    .replace(/[^a-zA-Z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (!stripped) return "Run";
  return stripped.length > 14 ? stripped.slice(0, 14) : stripped;
}

/**
 * Derive a concise, deterministic, human-readable milestone label from a benchmark,
 * chat timing, inference event, or agent run record — never raw line numbers like `#424`.
 */
export function formatMilestoneBase(input: MilestoneInput): string {
  const model = (input.model ?? "").trim();
  const label = (input.label ?? "").trim();
  const bin = (input.bin ?? "").trim();
  const spec = (input.spec ?? "").trim();
  const stage = (input.stage ?? "").trim();
  const hay = `${model} ${label} ${bin} ${spec} ${stage}`.toLowerCase();

  const hasLoopT2 = /loop[-_ ]?t2\b/.test(hay);
  const hasDFlash2 = /dflash2|dflash/.test(hay);
  const hasSuffix = /suffix|sfx\b/.test(hay);
  const hasUvaKv = /uva[-_]?kv|uvakv/.test(hay);
  const hasMtp = /\bmtp\b|draft-mtp/.test(hay);
  const hasPoly = /poly|jonslatest/.test(hay);
  const hasObl = /obl|obliterated/.test(hay);

  if (hasLoopT2) {
    if (/q6[-_ ]?97plus|97plus/.test(hay)) return "Q6-Loop-T2";
    if (/q8[-_ ]?0|q8[-_ ]?ref/.test(hay)) return "Q8-Loop-T2";
    return "Loop-T2";
  }

  if (/97plus/.test(hay)) return "Q6-97Plus";
  if (/q6[-_ ]?hq/.test(hay)) return "Q6-HQ";
  if (/q8[-_ ]?0|q8[-_ ]?ref/.test(hay) && !/q8ple|q8_0\s*ple/.test(hay) && !/iq[234]|q4|q6/.test(hay)) {
    return "Q8-Ref";
  }

  if (/q4[-_ ]?hq/.test(hay)) {
    return hasPoly ? "Q4HQ-Poly" : "Q4-HQ";
  }

  if (
    // qwen4-best is the pre-2026-12-05 name of latest in older stored runs
    /qwen4-09|jonslatest|qwen4-best|obliterated-poly/.test(hay) ||
    (hasObl && /iq4/.test(hay) && hasPoly)
  ) {
    if (hasDFlash2) return "IQ4-DFlash2";
    return "IQ4-Poly";
  }

  if (hasObl && /iq4/.test(hay)) {
    if (hasDFlash2) return "IQ4-DFlash2";
    if (hasUvaKv) return "IQ4-UvaKV";
    if (hasMtp) return "IQ4-OBL-MTP";
    return "IQ4-OBL";
  }

  if (/\bp104\b/.test(hay)) return hasDFlash2 ? "P104-DFlash2" : "IQ2-P104";
  if (/\bp96\b/.test(hay)) return hasDFlash2 ? "P96-DFlash2" : "IQ2-P96";

  if (/iq2/.test(hay)) {
    if (hasUvaKv) return "IQ2-UvaKV";
    if (hasSuffix) return "IQ2-Suffix";
    if (hasDFlash2) return "DFlash2";
    if (hasMtp) return "IQ2-MTP";
    return "IQ2-XXS";
  }

  if (/iq3/.test(hay)) {
    if (hasDFlash2) return "IQ3-DFlash2";
    if (hasMtp) return "IQ3-MTP";
    return "IQ3-XXS";
  }

  if (/iq4/.test(hay)) {
    if (hasDFlash2) return "IQ4-DFlash2";
    if (hasMtp) return "IQ4-MTP";
    if (/topk4/.test(hay)) return "IQ4-TopK4";
    if (/topk6/.test(hay)) return "IQ4-TopK6";
    if (/baseline|cmoe/.test(hay)) return "IQ4-Base";
    return "IQ4-XS";
  }

  if (hasDFlash2) return "DFlash2";
  if (hasPoly) return "PolyStrata";

  const candidate = model || stage || label;
  return candidate ? cleanFallbackSlug(candidate) : "Run";
}

/**
 * Assign deterministic, human-readable, collision-free axis labels across an ordered series
 * using America/Detroit 12-hour timestamps (`4:23 PM` or `Dec 5, 4:23 PM`) — never UTC or 24-hour.
 */
export function assignMilestoneLabels<T>(
  items: readonly T[],
  getInput: (item: T) => MilestoneInput,
): MilestoneLabelResult<T>[] {
  if (items.length === 0) return [];

  const parsed = items.map((item) => {
    const input = getInput(item);
    const milestone = formatMilestoneBase(input);
    const tsMs = parseTimestampMs(input.tsMs, input.ts);
    const titleParts = [
      milestone,
      input.load && input.load !== "unknown" ? `(${input.load})` : null,
      input.label && input.label !== milestone ? input.label : null,
    ].filter(Boolean);
    return {
      item,
      input,
      milestone,
      tsMs,
      fullTitle: titleParts.join(" · "),
    };
  });

  const validTs = parsed.map((p) => p.tsMs).filter((t): t is number => t !== null);
  const spanMs = validTs.length >= 2 ? Math.max(...validTs) - Math.min(...validTs) : 0;
  const includeDate = spanMs > 24 * 3_600_000;

  const baseCounts = new Map<string, number>();
  for (const p of parsed) {
    baseCounts.set(p.milestone, (baseCounts.get(p.milestone) ?? 0) + 1);
  }

  const proposed = parsed.map((p) => {
    const dupCount = baseCounts.get(p.milestone) ?? 1;
    if (dupCount <= 1) return p.milestone;
    if (p.tsMs !== null) {
      return `${p.milestone} ${formatShortStamp(p.tsMs, includeDate)}`;
    }
    return p.milestone;
  });

  const proposedTotals = new Map<string, number>();
  for (const label of proposed) {
    proposedTotals.set(label, (proposedTotals.get(label) ?? 0) + 1);
  }
  const seenSoFar = new Map<string, number>();

  return parsed.map((p, idx) => {
    const candidate = proposed[idx] ?? p.milestone;
    const total = proposedTotals.get(candidate) ?? 1;
    let axisLabel = candidate;
    if (total > 1) {
      const seq = (seenSoFar.get(candidate) ?? 0) + 1;
      seenSoFar.set(candidate, seq);
      axisLabel = `${candidate} ·${seq}`;
    }
    return {
      item: p.item,
      milestone: p.milestone,
      axisLabel,
      fullTitle: p.fullTitle,
    };
  });
}
