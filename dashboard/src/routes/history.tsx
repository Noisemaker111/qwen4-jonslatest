import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { BenchHistoryChart } from "@/components/BenchHistoryChart";
import { ChatLatencyChart } from "@/components/ChatLatencyChart";
import { CorrelationScatterPanel } from "@/components/CorrelationScatterPanel";
import { PercentileStatsPanel } from "@/components/PercentileStatsPanel";
import { ThroughputChart } from "@/components/ThroughputChart";
import {
  formatDetroitDateTime,
  formatInt,
  formatMilestoneBase,
  formatNum,
  formatStateTimestampDetroit,
} from "@/lib/format";
import { isDegradedColdChatRun } from "@/lib/quality";
import {
  useAgentRuns,
  useInferenceEvents,
  useTelemetryHistory,
  useTelemetryStatus,
} from "@/lib/query";

function HistoryPage() {
  const { data, isLoading } = useTelemetryStatus();
  const { data: d1RunsResp } = useAgentRuns("all", 500);
  const { data: infResp } = useInferenceEvents("all");
  const { data: historyResp } = useTelemetryHistory("all");
  const [filter, setFilter] = useState("");
  const [onlyLongCtx, setOnlyLongCtx] = useState(false);
  const [chatLoadFilter, setChatLoadFilter] = useState<"all" | "cold" | "warm">("all");

  if (isLoading && !data) {
    return <div className="panel p-8 text-center text-xs mono text-[var(--ink-muted)]">Loading git and benchmark history…</div>;
  }
  if (!data) {
    return <div className="panel p-6 text-sm text-[var(--danger)]">No telemetry available.</div>;
  }

  const { pc, project } = data;
  const chatTimings = pc.chatTimings ?? [];
  const inferenceEvents = infResp?.events ?? [];
  const hardwareHistory = historyResp?.points ?? [];
  const query = filter.trim().toLowerCase();
  const filteredRuns = pc.runs.filter((r) => {
    if (onlyLongCtx && (r.ctx ?? 0) < 131072) return false;
    if (!query) return true;
    const milestone = formatMilestoneBase({ model: r.model, label: r.label, bin: r.bin, spec: r.spec });
    return (
      milestone.toLowerCase().includes(query) ||
      r.label.toLowerCase().includes(query) ||
      (r.model ?? "").toLowerCase().includes(query) ||
      (r.bin ?? "").toLowerCase().includes(query) ||
      (r.kv ?? "").toLowerCase().includes(query) ||
      (r.spec ?? "").toLowerCase().includes(query) ||
      (r.sourceRef ?? "").toLowerCase().includes(query)
    );
  });

  const filteredChats = chatTimings.filter((c) => {
    if (chatLoadFilter !== "all" && c.load !== chatLoadFilter) return false;
    if (!query) return true;
    const milestone = formatMilestoneBase({ model: c.model, load: c.load, sourceRef: c.sourceRef });
    return (
      milestone.toLowerCase().includes(query) ||
      c.model.toLowerCase().includes(query) ||
      c.load.toLowerCase().includes(query) ||
      c.sourceRef.toLowerCase().includes(query)
    );
  });

  const filteredInference = inferenceEvents.filter((e) => {
    if (chatLoadFilter === "cold" && !e.source.toLowerCase().includes("cold") && (e.loadMs ?? 0) < 1000) {
      return false;
    }
    if (chatLoadFilter === "warm" && !e.source.toLowerCase().includes("warm") && (e.loadMs ?? 0) >= 1000) {
      return false;
    }
    if (!query) return true;
    const milestone = formatMilestoneBase({ model: e.modelId, sourceRef: e.id });
    return (
      milestone.toLowerCase().includes(query) ||
      e.modelId.toLowerCase().includes(query) ||
      e.source.toLowerCase().includes(query) ||
      e.id.toLowerCase().includes(query)
    );
  });

  const recentRuns = [...filteredRuns].reverse().slice(0, 60);
  const recentChats = [...filteredChats].reverse().slice(0, 40);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-[var(--ink)]">Run History &amp; Analytics</h1>
          <p className="text-xs mono text-[var(--ink-muted)]">
            {pc.runs.length} bench runs ({d1RunsResp?.totalCount ?? 0} in D1) · {chatTimings.length} chat timing runs ·{" "}
            {project.repo} ({project.dirtyCount} dirty) · Detroit EST
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter milestone, model, source…"
            className="px-3 py-1.5 rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] text-[var(--ink)] mono w-56 focus:outline-none focus:border-[var(--accent)]"
          />
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none px-2.5 py-1.5 rounded-md border border-[var(--rule)] bg-[var(--surface)] text-[var(--ink-secondary)] mono text-[11px]">
            <input
              type="checkbox"
              checked={onlyLongCtx}
              onChange={(e) => setOnlyLongCtx(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>131K–266K only</span>
          </label>
        </div>
      </div>

      {/* 1. Main interactive Recharts progression */}
      <BenchHistoryChart runs={filteredRuns} chatTimings={filteredChats} />

      {/* 2. p50 / p95 / p99 Latency & Throughput Percentiles */}
      <PercentileStatsPanel
        inferenceEvents={filteredInference}
        chatTimings={filteredChats}
        runs={filteredRuns}
        showBenchScope
      />

      {/* 3. Chat Latency Breakdown (All Cold default) + Throughput Progression */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="min-w-0">
          <ChatLatencyChart chatTimings={filteredChats} />
        </div>
        <div className="min-w-0">
          <ThroughputChart runs={filteredRuns} chatTimings={filteredChats} />
        </div>
      </section>

      {/* 4. Correlation Scatter Plots */}
      <CorrelationScatterPanel
        runs={filteredRuns}
        chatTimings={filteredChats}
        inferenceEvents={filteredInference}
        history={hardwareHistory}
      />

      {/* 5. Measured Chat Timings Table */}
      <section className="panel overflow-hidden">
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-[var(--ink)]">
            Chat Timing Records ({filteredChats.length})
          </h2>
          <div className="inline-flex rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] p-0.5 text-[11px] mono">
            {(["all", "cold", "warm"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                onClick={() => setChatLoadFilter(kind)}
                className={`px-2 py-0.5 rounded cursor-pointer ${
                  chatLoadFilter === kind
                    ? "bg-[var(--accent)] text-white font-medium"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {kind}
              </button>
            ))}
          </div>
        </div>

        {recentChats.length === 0 ? (
          <p className="p-4 text-xs mono text-[var(--ink-muted)]">No chat timing records match the current filter.</p>
        ) : (
          <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-[var(--surface-elevated)] z-10">
                <tr className="border-b border-[var(--rule)] text-[var(--ink-dim)] mono text-[11px]">
                  <th className="py-2 px-3 font-medium">Time (EST)</th>
                  <th className="py-2 px-2 font-medium">Milestone</th>
                  <th className="py-2 px-2 font-medium">Load</th>
                  <th className="py-2 px-2 font-medium text-right">Ready</th>
                  <th className="py-2 px-2 font-medium text-right">Prefill</th>
                  <th className="py-2 px-2 font-medium text-right">New tok</th>
                  <th className="py-2 px-2 font-medium text-right">1st reason</th>
                  <th className="py-2 px-2 font-medium text-right">1st tool</th>
                  <th className="py-2 px-2 font-medium text-right">Wall</th>
                  <th className="py-2 px-2 font-medium text-right">Decode</th>
                  <th className="py-2 px-3 font-medium text-right">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rule)] mono">
                {recentChats.map((c, idx) => {
                  const outlier = isDegradedColdChatRun(c);
                  const milestone = formatMilestoneBase({ model: c.model, load: c.load, sourceRef: c.sourceRef });
                  return (
                    <tr
                      key={`${c.sourceRef}-${idx}`}
                      className={outlier ? "bg-[var(--danger-soft)]/40" : "hover:bg-[var(--surface-elevated)]/60"}
                    >
                      <td className="py-1.5 px-3 text-[var(--ink-muted)] whitespace-nowrap">
                        {c.atMs ? formatDetroitDateTime(c.atMs) : "—"}
                      </td>
                      <td className="py-1.5 px-2 font-medium text-[var(--ink)] whitespace-nowrap">{milestone}</td>
                      <td className="py-1.5 px-2 whitespace-nowrap">
                        <span
                          className={`text-[11px] font-medium ${
                            outlier
                              ? "text-[var(--danger)]"
                              : c.load === "cold"
                                ? "text-[var(--warn)]"
                                : "text-[var(--ok)]"
                          }`}
                        >
                          {outlier ? "cold · outlier" : c.load}
                        </span>
                      </td>
                      <td className="py-1.5 px-2 text-right">{formatNum(c.readyS, 2, "s")}</td>
                      <td className="py-1.5 px-2 text-right">{formatNum(c.prefillS, 2, "s")}</td>
                      <td className="py-1.5 px-2 text-right text-[var(--ink-muted)]">{formatInt(c.newPromptTokens)}</td>
                      <td className="py-1.5 px-2 text-right">{formatNum(c.firstReasoningS, 2, "s")}</td>
                      <td className="py-1.5 px-2 text-right font-semibold text-[var(--ink)]">
                        {formatNum(c.firstAnswerOrToolS, 2, "s")}
                      </td>
                      <td className="py-1.5 px-2 text-right">{formatNum(c.wallS, 2, "s")}</td>
                      <td className="py-1.5 px-2 text-right font-semibold text-[var(--accent-bright)]">
                        {formatNum(c.decodeTps, 1)}
                      </td>
                      <td className="py-1.5 px-3 text-right text-[11px] text-[var(--ink-dim)] whitespace-nowrap">
                        {c.sourceRef}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 6. Benchmark Runs Table */}
      <section className="panel overflow-hidden">
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)]">
          <h2 className="text-xs font-semibold text-[var(--ink)]">
            Benchmark &amp; Eval Runs ({filteredRuns.length})
          </h2>
        </div>
        <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-[var(--surface-elevated)] z-10">
              <tr className="border-b border-[var(--rule)] text-[var(--ink-dim)] mono text-[11px]">
                <th className="py-2 px-3 font-medium">Milestone</th>
                <th className="py-2 px-2 font-medium">Label</th>
                <th className="py-2 px-2 font-medium">Engine</th>
                <th className="py-2 px-2 font-medium text-right">Decode</th>
                <th className="py-2 px-2 font-medium text-right">Prefill</th>
                <th className="py-2 px-2 font-medium text-right">Load</th>
                <th className="py-2 px-2 font-medium text-right">Accept</th>
                <th className="py-2 px-2 font-medium text-right">VRAM</th>
                <th className="py-2 px-2 font-medium text-right">Context</th>
                <th className="py-2 px-3 font-medium text-right">Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rule)] mono">
              {recentRuns.map((r) => {
                const milestone = formatMilestoneBase({
                  model: r.model,
                  label: r.label,
                  bin: r.bin,
                  spec: r.spec,
                  sourceRef: r.sourceRef,
                });
                return (
                  <tr key={`${r.n}-${r.label}`} className="hover:bg-[var(--surface-elevated)]/60">
                    <td className="py-1.5 px-3 font-medium text-[var(--ink)] whitespace-nowrap">{milestone}</td>
                    <td className="py-1.5 px-2 text-[var(--ink-secondary)]">{r.label}</td>
                    <td className="py-1.5 px-2 text-[var(--ink-muted)] whitespace-nowrap">{r.bin ?? "—"}</td>
                    <td className="py-1.5 px-2 text-right font-semibold text-[var(--accent-bright)]">{formatNum(r.tps, 1)}</td>
                    <td className="py-1.5 px-2 text-right">{formatNum(r.prefill, 0)}</td>
                    <td className="py-1.5 px-2 text-right">{formatNum(r.loadS, 2, "s")}</td>
                    <td className="py-1.5 px-2 text-right">{formatNum(r.accept, 1, "%")}</td>
                    <td className="py-1.5 px-2 text-right">{formatInt(r.vram)}</td>
                    <td className="py-1.5 px-2 text-right">{formatInt(r.ctx)}</td>
                    <td className="py-1.5 px-3 text-right text-[11px] text-[var(--ink-dim)] whitespace-nowrap">
                      {r.sourceRef ?? `#${r.n}`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 7. PolyStrata Git Status & Commits (Detroit EST) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <section className="lg:col-span-2 panel overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)]">
            <h2 className="text-xs font-semibold text-[var(--ink)]">
              Recent PolyStrata Commits
            </h2>
          </div>
          {project.commits.length === 0 ? (
            <p className="p-4 text-xs mono text-[var(--ink-muted)]">No git commits in snapshot.</p>
          ) : (
            <table className="w-full text-left text-xs">
              <tbody className="divide-y divide-[var(--rule)]">
                {project.commits.map((c) => (
                  <tr key={c.sha} className="hover:bg-[var(--surface-elevated)]/60">
                    <td className="py-2 px-3.5 mono font-semibold text-[var(--accent-bright)] whitespace-nowrap">{c.sha}</td>
                    <td className="py-2 px-2 text-[var(--ink)]">{c.subject}</td>
                    <td className="py-2 px-3.5 mono text-right text-[var(--ink-muted)] whitespace-nowrap">
                      {formatStateTimestampDetroit(c.date)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        <section className="panel overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)]">
            <h2 className="text-xs font-semibold text-[var(--ink)]">
              Branches &amp; Working Tree
            </h2>
          </div>
          <div className="p-4 space-y-3">
            <ul className="divide-y divide-[var(--rule)] text-xs mono">
              {project.branches.slice(0, 8).map((b) => (
                <li key={b.name} className="py-1.5 flex items-center justify-between gap-2">
                  <span className={b.head ? "font-semibold text-[var(--accent-bright)]" : "text-[var(--ink-secondary)]"}>
                    {b.head ? "* " : ""}
                    {b.name}
                  </span>
                  <span className="text-[var(--ink-dim)]">{formatStateTimestampDetroit(b.date.slice(0, 10))}</span>
                </li>
              ))}
            </ul>
            {project.dirtyFiles.length > 0 ? (
              <div className="pt-2 border-t border-[var(--rule)]">
                <div className="text-[11px] font-semibold text-[var(--ink-secondary)] mb-1">
                  Modified ({project.dirtyCount})
                </div>
                <ul className="text-[11px] mono text-[var(--ink-muted)] space-y-0.5 max-h-36 overflow-y-auto">
                  {project.dirtyFiles.map((f) => (
                    <li key={f} className="truncate">
                      {f}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        </section>
      </div>
    </div>
  );
}

export const Route = createFileRoute("/history")({
  component: HistoryPage,
});
