import {
  formatCuAmount,
  formatCuRate,
  formatRunwayHours,
} from "./format.ts";
import type {
  ColabTelemetry,
  HistoryPoint,
  LiveState,
} from "./schema";

export interface ResolvedColabSession {
  name: string;
  hardware: string;
  running: boolean;
  stage: string | null;
  jobStage: string | null;
  progressText: string | null;
  updatedAt: string | null;
  logTail: readonly string[];
}

export interface ResolvedColabOverview {
  balance: number | null;
  rate: number | null;
  hoursLeft: number | null;
  activeSessionCount: number;
  isBurning: boolean;
  activeStage: string | null;
  sessions: ResolvedColabSession[];
  fromHistoryFallback: boolean;
}

/**
 * Single source of truth for Colab session status, CU balance, and burn rate so headers
 * and session tables never contradict each other (e.g. `1 active · 2.17 CU/h` vs `Stopped`).
 */
export function resolveColabOverview(
  colab: ColabTelemetry,
  history: readonly HistoryPoint[] = [],
  liveState?: LiveState,
): ResolvedColabOverview {
  const latestHistoryCu = [...history].reverse().find((p) => p.colabCu !== null) ?? null;
  const latestHistoryRate = [...history].reverse().find((p) => p.colabRate !== null) ?? null;

  const balance = colab.balance ?? latestHistoryCu?.colabCu ?? null;
  const rate = colab.rate ?? latestHistoryRate?.colabRate ?? null;
  const fromHistoryFallback = colab.balance === null && latestHistoryCu !== null;
  const hoursLeft =
    colab.hoursLeft ??
    (balance !== null && rate !== null && rate > 0 ? Math.round((balance / rate) * 10) / 10 : null);
  const isBurning = rate !== null && rate > 0;

  // Optional STATE.md Colab row detail as active stage hint when live probe omits job name
  const stateColabRow = liveState?.activeNow.find((r) => /colab/i.test(r.area) && !r.isIdle);
  const stageFallback = colab.activeJobName ?? (isBurning && stateColabRow ? stateColabRow.doing : null);

  const sessions: ResolvedColabSession[] = colab.sessions.map((s) => {
    const running = s.alive || isBurning || Boolean(s.activeJob);
    return {
      name: s.name,
      hardware: s.hardware,
      running,
      stage: s.activeJob ?? (running ? stageFallback : null),
      jobStage: s.jobStage ?? null,
      progressText: s.progressText ?? null,
      updatedAt: s.updatedAt ?? null,
      logTail: s.logTail,
    };
  });

  const runningInList = sessions.filter((s) => s.running).length;
  const activeSessionCount = runningInList > 0 ? runningInList : isBurning ? 1 : 0;
  const activeStage = sessions.find((s) => s.stage)?.stage ?? stageFallback;

  return {
    balance,
    rate,
    hoursLeft,
    activeSessionCount,
    isBurning,
    activeStage,
    sessions,
    fromHistoryFallback,
  };
}


export function normalizeHardwareLabel(hw: string): string {
  const clean = hw.trim();
  if (!clean) return "GPU";
  if (/a100/i.test(clean)) return "A100";
  if (/h100/i.test(clean)) return "H100";
  if (/l4\b/i.test(clean)) return "L4";
  if (/t4\b/i.test(clean)) return "T4";
  if (/g4\b|rtx pro 6000|blackwell/i.test(clean)) return "G4";
  return clean;
}


export const COLAB_ULTRA_PLAN_BUDGET_CU = 1102;
export const GCP_MONTHLY_FREE_CREDIT_USD = 40;

export interface ColabCreditsSummary {
  remainingCu: number | null;
  planBudgetCu: number;
  usedCu: number | null;
  remainingPct: number | null;
  remainingLabel: string;
  remainingValueLabel: string;
  planBudgetLabel: string;
  burnRateCuPerHr: number;
  burnLabel: string;
  runwayHours: number | null;
  runwayLabel: string;
  runwayShortLabel: string;
  activeGpuCount: number;
  gpuChipSummary: string;
  outOfPocketLabel: string;
  costShortLabel: string;
  gcpCreditLabel: string;
  gcpCreditShortLabel: string;
  isBurning: boolean;
}

/**
 * Format active Colab GPU chips cleanly without redundant `1×` prefixes (`A100 · 2× L4 · T4`).
 */
export function formatColabGpuChips(
  sessions: readonly ResolvedColabSession[],
  opts: { alwaysPrefixCount?: boolean; emptyLabel?: string } = {},
): string {
  const { alwaysPrefixCount = false, emptyLabel = "Standby" } = opts;
  const active = sessions.filter((s) => s.running);
  if (active.length === 0) return emptyLabel;
  const counts = new Map<string, number>();
  for (const s of active) {
    const hw = normalizeHardwareLabel(s.hardware);
    counts.set(hw, (counts.get(hw) ?? 0) + 1);
  }
  const order = ["H100", "A100", "G4", "L4", "T4"];
  const keys = [...counts.keys()].sort((a, b) => {
    const ia = order.indexOf(a);
    const ib = order.indexOf(b);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });
  return keys
    .map((k) => {
      const count = counts.get(k) ?? 1;
      return alwaysPrefixCount || count > 1 ? `${count}× ${k}` : k;
    })
    .join(" · ");
}

/**
 * Single source of truth for Colab CU balance, budget bar, burn rate, runway, and cost labels.
 */
export function deriveColabCreditsSummary(
  colab: ResolvedColabOverview,
  cuHistory: ReadonlyArray<{ balance: number }> = [],
  d1History: readonly HistoryPoint[] = [],
): ColabCreditsSummary {
  let peakCu = COLAB_ULTRA_PLAN_BUDGET_CU;
  for (const pt of cuHistory) {
    if (Number.isFinite(pt.balance) && pt.balance > peakCu) peakCu = pt.balance;
  }
  for (const pt of d1History) {
    if (pt.colabCu !== null && Number.isFinite(pt.colabCu) && pt.colabCu > peakCu) peakCu = pt.colabCu;
  }
  if (colab.balance !== null && Number.isFinite(colab.balance) && colab.balance > peakCu) {
    peakCu = colab.balance;
  }

  const planBudgetCu = Math.ceil(peakCu);
  const remainingCu = colab.balance;
  const usedCu = remainingCu !== null ? Math.max(0, Math.round((planBudgetCu - remainingCu) * 10) / 10) : null;
  const remainingPct =
    remainingCu !== null && planBudgetCu > 0
      ? Math.min(100, Math.max(0, Math.round((remainingCu / planBudgetCu) * 100)))
      : null;

  const burnRateCuPerHr = colab.rate !== null && Number.isFinite(colab.rate) && colab.rate > 0 ? colab.rate : 0;
  const runwayHours =
    colab.hoursLeft ??
    (remainingCu !== null && burnRateCuPerHr > 0 ? Math.round((remainingCu / burnRateCuPerHr) * 10) / 10 : null);

  const gpuChipSummary =
    colab.sessions.length > 0
      ? formatColabGpuChips(colab.sessions)
      : colab.activeSessionCount > 0
        ? `${colab.activeSessionCount} GPU${colab.activeSessionCount === 1 ? "" : "s"}`
        : "Standby";

  return {
    remainingCu,
    planBudgetCu,
    usedCu,
    remainingPct,
    remainingLabel: remainingCu !== null ? `${formatCuAmount(remainingCu)} left` : "—",
    remainingValueLabel: formatCuAmount(remainingCu),
    planBudgetLabel: `${planBudgetCu.toLocaleString("en-US")} CU plan`,
    burnRateCuPerHr,
    burnLabel: formatCuRate(burnRateCuPerHr),
    runwayHours,
    runwayLabel: formatRunwayHours(runwayHours, " runway"),
    runwayShortLabel: formatRunwayHours(runwayHours, " left"),
    activeGpuCount: colab.activeSessionCount,
    gpuChipSummary,
    outOfPocketLabel: "$0 out-of-pocket · Google AI Ultra",
    costShortLabel: "$0 — included in Ultra",
    gcpCreditLabel: `$${GCP_MONTHLY_FREE_CREDIT_USD}/mo GCP credit · $0 spent`,
    gcpCreditShortLabel: `$${GCP_MONTHLY_FREE_CREDIT_USD}/mo credit · $0 spent`,
    isBurning: colab.isBurning,
  };
}
