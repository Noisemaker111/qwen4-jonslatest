import { formatCompactTokens, formatDetroitTimeSec, formatInt, formatNum } from "@/lib/format";
import { formatConcurrencyHeadline, resolveConcurrencyView } from "@/lib/snapshot";
import type { ConcurrencySlot, ConcurrencyState, InFlightInference } from "@/lib/schema";

interface Props {
  inFlight: readonly InFlightInference[];
  concurrency?: ConcurrencyState | null;
  vramUsedMib: number | null;
  hasRunningEngine?: boolean;
  variant?: "embedded" | "detailed";
}

interface UnifiedSlotRow {
  key: string;
  slotLabel: string;
  state: string;
  phase: string;
  modelId: string;
  requestId: string | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  genTokens: number | null;
  decodeTps: number | null;
  elapsedS: number | null;
}

function normalizePhaseLabel(rawPhase: string | null | undefined, state: string): string {
  const low = (rawPhase || state || "idle").trim().toLowerCase();
  if (low === "acquiring" || low === "loading" || low === "starting") return "loading";
  if (low === "prefilling" || low === "prefill") return "prefill";
  if (low === "reasoning" || low === "thinking") return "thinking";
  if (low === "generating" || low === "answering" || low === "decode" || low === "decoding") return "answering";
  if (low === "tool" || low === "tool_call" || low === "tooling") return "tool";
  if (low === "parked" || low === "ram_parked") return "parked";
  if (low === "queued" || low === "waiting") return "queued";
  if (low === "idle" || low === "empty") return "idle";
  return low;
}

function phaseToneClass(phase: string): string {
  switch (phase) {
    case "answering":
    case "tool":
      return "text-[var(--ok)] font-semibold";
    case "thinking":
      return "text-[var(--violet)] font-semibold";
    case "prefill":
    case "loading":
      return "text-[var(--accent-bright)] font-semibold";
    case "queued":
      return "text-[var(--warn)] font-semibold";
    case "parked":
      return "text-[var(--ink-secondary)]";
    default:
      return "text-[var(--ink-dim)]";
  }
}

function buildUnifiedSlotRows(
  inFlight: readonly InFlightInference[],
  resolved: ConcurrencyState,
): UnifiedSlotRow[] {
  const rows: UnifiedSlotRow[] = [];
  const usedSlotIds = new Set<number>();
  const usedReqIds = new Set<string>();

  for (let i = 0; i < inFlight.length; i++) {
    const req = inFlight[i];
    if (!req) continue;
    const matchedSlot: ConcurrencySlot | undefined =
      resolved.slots.find((s) => s.requestId && s.requestId === req.requestId) ??
      (req.slotId !== undefined && req.slotId !== null
        ? resolved.slots.find((s) => s.slotId === req.slotId)
        : undefined);
    const slotNum = matchedSlot?.slotId ?? req.slotId ?? i;
    usedSlotIds.add(slotNum);
    usedReqIds.add(req.requestId);
    rows.push({
      key: `inflight-${req.requestId}`,
      slotLabel: `S${slotNum}`,
      state: matchedSlot?.state ?? "active",
      phase: normalizePhaseLabel(req.phase || matchedSlot?.phase, "active"),
      modelId: req.modelId,
      requestId: req.requestId,
      promptTokens: req.promptTokens ?? matchedSlot?.promptTokens ?? null,
      cachedTokens: req.cachedTokens ?? matchedSlot?.cachedTokens ?? null,
      genTokens: req.genTokens ?? matchedSlot?.genTokens ?? null,
      decodeTps: req.decodeTps ?? matchedSlot?.decodeTps ?? null,
      elapsedS:
        matchedSlot?.elapsedS ??
        (Number.isFinite(req.elapsedMs) ? Math.round((req.elapsedMs / 1000) * 10) / 10 : null),
    });
  }

  for (const slot of resolved.slots) {
    if (slot.requestId && usedReqIds.has(slot.requestId)) continue;
    if (usedSlotIds.has(slot.slotId) && slot.state !== "parked") continue;
    const phase = normalizePhaseLabel(slot.phase, slot.state);
    if (phase === "idle") continue;
    usedSlotIds.add(slot.slotId);
    rows.push({
      key: `slot-${slot.slotId}-${slot.state}-${slot.requestId ?? "none"}`,
      slotLabel: `S${slot.slotId}`,
      state: slot.state,
      phase,
      modelId: slot.modelId ?? "qwen4-jonslatest",
      requestId: slot.requestId ?? null,
      promptTokens: slot.promptTokens,
      cachedTokens: slot.cachedTokens,
      genTokens: slot.genTokens,
      decodeTps: slot.decodeTps,
      elapsedS: slot.elapsedS,
    });
  }

  return rows.sort((a, b) => a.slotLabel.localeCompare(b.slotLabel, undefined, { numeric: true }));
}

export function ConcurrencyPanel({
  inFlight,
  concurrency,
  vramUsedMib,
  hasRunningEngine = false,
  variant = "detailed",
}: Props) {
  const resolved = resolveConcurrencyView({ inFlight, concurrency });
  const headline = formatConcurrencyHeadline(resolved, vramUsedMib, hasRunningEngine);
  const activeRows = buildUnifiedSlotRows(inFlight, resolved);
  const isDetailed = variant === "detailed";
  const capacityTotal = Math.max(resolved.maxBatchSlots, resolved.activeChats + resolved.queuedChats, 2);
  const activePct = Math.min(100, Math.round((resolved.activeChats / capacityTotal) * 100));
  const queuedPct = Math.min(100 - activePct, Math.round((resolved.queuedChats / capacityTotal) * 100));

  const wrapperClass = isDetailed
    ? "panel overflow-hidden"
    : "border-b border-[var(--rule)] bg-[var(--surface-elevated)]";

  return (
    <div className={wrapperClass}>
      <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${resolved.activeChats > 0 ? "animate-pulse" : ""}`}
            style={{
              backgroundColor:
                resolved.queuedChats > 0
                  ? "var(--warn)"
                  : resolved.activeChats > 0
                    ? "var(--ok)"
                    : "var(--accent)",
            }}
          />
          <span className="text-xs font-semibold text-[var(--ink)] tracking-tight">
            {isDetailed ? "Multi-Chat Concurrency & Slot Scaling" : "Multi-Chat Slots"}
          </span>
          <span className="text-[11.5px] mono text-[var(--ink-secondary)]" title={headline}>
            {headline}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-[11px] mono">
          <span className="text-[var(--ink-muted)]">
            Slots{" "}
            <strong className="text-[var(--ink)]">
              {resolved.activeChats}/{resolved.maxBatchSlots}
            </strong>
            {resolved.queuedChats > 0 ? (
              <span className="text-[var(--warn)]"> +{resolved.queuedChats} queued</span>
            ) : null}
          </span>

          <span className="text-[var(--ink-muted)]">
            RAM parked{" "}
            <strong className="text-[var(--ink)]">{resolved.parkedConversations}</strong>
            {resolved.parkedTokens > 0 || resolved.parkedMib > 0
              ? ` (${resolved.parkedTokens > 0 ? `${formatCompactTokens(resolved.parkedTokens)} tok` : ""}${
                  resolved.parkedTokens > 0 && resolved.parkedMib > 0 ? " · " : ""
                }${resolved.parkedMib > 0 ? `${Math.round(resolved.parkedMib)} MiB` : ""})`
              : ""}
          </span>

          {resolved.recent503Count15m > 0 ? (
            <span className="text-[var(--danger)] font-medium">
              {resolved.recent503Count15m}× 503 (15m)
            </span>
          ) : null}
        </div>
      </div>

      {/* Expand progress bar & table ONLY when active, queued, or parked */}
      {activeRows.length > 0 || resolved.queuedChats > 0 ? (
        <>
          <div className="px-4 py-1.5 border-t border-[var(--rule)] flex items-center gap-3 bg-[var(--surface-elevated)]">
            <div
              className="h-1.5 flex-1 rounded-full bg-[var(--rule)] overflow-hidden flex"
              aria-label={`Slot utilization ${resolved.activeChats} of ${resolved.maxBatchSlots}`}
            >
              {activePct > 0 ? (
                <div className="h-full" style={{ width: `${activePct}%`, backgroundColor: "var(--ok)" }} />
              ) : null}
              {queuedPct > 0 ? (
                <div className="h-full" style={{ width: `${queuedPct}%`, backgroundColor: "var(--warn)" }} />
              ) : null}
            </div>
            <span className="text-[10.5px] mono text-[var(--ink-muted)] whitespace-nowrap">
              {resolved.activeChats} live · {Math.max(0, resolved.maxBatchSlots - resolved.activeChats)} free
            </span>
          </div>

          <div className="overflow-x-auto border-t border-[var(--rule)]">
            <table className="w-full min-w-[540px] text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--rule)] text-[10.5px] text-[var(--ink-dim)] mono bg-[var(--surface-elevated)]">
                  <th className="py-1.5 px-4 font-medium whitespace-nowrap">Slot</th>
                  <th className="py-1.5 px-2 font-medium whitespace-nowrap">Phase</th>
                  <th className="py-1.5 px-2 font-medium whitespace-nowrap">Model / Request</th>
                  <th className="py-1.5 px-2 font-medium text-right whitespace-nowrap">Prompt / Cached</th>
                  <th className="py-1.5 px-2 font-medium text-right whitespace-nowrap">Gen</th>
                  <th className="py-1.5 px-2 font-medium text-right whitespace-nowrap">Speed</th>
                  <th className="py-1.5 px-4 font-medium text-right whitespace-nowrap">Elapsed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rule)] mono">
                {activeRows.map((row) => (
                  <tr key={row.key} className="hover:bg-[var(--surface-elevated)]/60">
                    <td className="py-1.5 px-4 font-semibold text-[var(--ink)] whitespace-nowrap">{row.slotLabel}</td>
                    <td className="py-1.5 px-2 whitespace-nowrap">
                      <span className={`text-[11px] ${phaseToneClass(row.phase)}`}>{row.phase}</span>
                    </td>
                    <td className="py-1.5 px-2 text-[var(--ink-secondary)] max-w-[240px] truncate" title={row.requestId ?? row.modelId}>
                      {row.modelId}
                      {row.requestId ? <span className="text-[var(--ink-dim)]"> · {row.requestId.slice(-8)}</span> : null}
                    </td>
                    <td className="py-1.5 px-2 text-right whitespace-nowrap text-[var(--ink-secondary)]">
                      {row.promptTokens !== null ? formatCompactTokens(row.promptTokens) : "—"}
                      {row.cachedTokens !== null && row.cachedTokens > 0 ? (
                        <span className="text-[var(--ok)]"> ({formatCompactTokens(row.cachedTokens)} hit)</span>
                      ) : null}
                    </td>
                    <td className="py-1.5 px-2 text-right whitespace-nowrap text-[var(--ink)]">
                      {formatInt(row.genTokens)}
                    </td>
                    <td className="py-1.5 px-2 text-right whitespace-nowrap text-[var(--accent-bright)]">
                      {formatNum(row.decodeTps, 1, " tok/s")}
                    </td>
                    <td className="py-1.5 px-4 text-right whitespace-nowrap text-[var(--ink-muted)]">
                      {row.elapsedS !== null ? `${row.elapsedS.toFixed(1)}s` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}

      {isDetailed && resolved.lastRetryChain ? (
        <div className="px-4 py-2 border-t border-[var(--rule)] bg-[var(--danger-soft)]/45 text-[11px] mono flex flex-wrap items-center justify-between gap-2">
          <span className="text-[var(--danger)] font-medium">
            Last retry chain ({formatDetroitTimeSec(resolved.lastRetryChain.tsMs)} EST): {resolved.lastRetryChain.retryCount} retries (+
            {(resolved.lastRetryChain.retryWaitMs / 1000).toFixed(1)}s wait)
          </span>
          <span className="text-[var(--ink-muted)] break-words">
            {resolved.lastRetryChain.userPerceivedTtftMs !== null
              ? `Real TTFT ${(resolved.lastRetryChain.userPerceivedTtftMs / 1000).toFixed(1)}s`
              : ""}
            {resolved.lastRetryChain.lastError ? ` · ${resolved.lastRetryChain.lastError}` : ""}
          </span>
        </div>
      ) : null}
    </div>
  );
}
