import { BF16_VS_Q8_SAME_TOP_P } from "./goal.ts";
import type {
  AgentRun,
  ChatTimingRun,
  LiveState,
  TelemetrySnapshot,
} from "./schema";

export interface ProvenanceMetric {
  value: number;
  kind: "measured" | "reference";
  sourceRef: string;
  atMs: number | null;
  detail?: string;
}

export interface MeasuredLatestSummary {
  coldLoadS: ProvenanceMetric;
  prefill15kS: ProvenanceMetric;
  prefill15kTps: ProvenanceMetric;
  firstReasoningS: ProvenanceMetric;
  firstToolS: ProvenanceMetric;
  decodeTpsCold: ProvenanceMetric;
  decodeTpsWarm: ProvenanceMetric | null;
  decodeTpsBench: ProvenanceMetric;
  decodeTpsEvalLatest: ProvenanceMetric;
  bestVpsTopP: ProvenanceMetric;
  bestVpsKld: number | null;
  coldLoadEngineS: number | null;
  degradedColdCount: number;
  chatRunCount: number;
  benchRunCount: number;
  latestColdChat: ChatTimingRun | null;
  latestRawColdChat: ChatTimingRun | null;
  latestWarmChat: ChatTimingRun | null;
}

export interface QualityFrontierPoint {
  id: string;
  label: string;
  shortLabel: string;
  sameTopP: number;
  kld: number;
  shard1Gb: number;
  bpw: number;
  source: string;
  isTarget?: boolean;
  isReference?: boolean;
}

export function isLatestModelName(model: string | null | undefined): boolean {
  if (!model) return false;
  const low = model.toLowerCase();
  return (
    low.includes("jonslatest") ||
    low.includes("qwen4-09") ||
    low.includes("qwen4-10") ||
    low.includes("obliterated")
  );
}

/**
 * Flag degraded / contended cold 10K+ chat runs (e.g., RAM-pressure or sampler-stall runs
 * with prefill < 1,000 tok/s or > 15 s) so headline KPIs reflect clean latest performance
 * instead of an outlier row.
 */
export function isDegradedColdChatRun(
  c: Pick<ChatTimingRun, "load" | "prefillTps" | "prefillS" | "firstAnswerOrToolS" | "newPromptTokens">,
): boolean {
  if (c.load !== "cold") return false;
  if (c.prefillTps !== null && c.prefillTps < 1000) return true;
  if (c.prefillS !== null && c.prefillS > 15 && (c.newPromptTokens === null || c.newPromptTokens >= 10_000)) {
    return true;
  }
  if (c.firstAnswerOrToolS !== null && c.firstAnswerOrToolS > 24 && (c.newPromptTokens === null || c.newPromptTokens >= 10_000)) {
    return true;
  }
  return false;
}

function parseStateMdQualityMetric(liveState: LiveState): {
  label: string;
  sameTopP: number;
  kld: number | null;
  sourceRef: string;
} | null {
  const haystack = [
    ...liveState.activeNow.map((r) => r.doing),
    ...liveState.openQueue.map((i) => `${i.title} ${i.detail}`),
    liveState.latest.measured ?? "",
  ].join(" | ");

  // Match patterns like: OBLITERATED-Q6-97Plus ... (95.404% Same top-p, 0.02147 KLD)
  const fullMatch =
    /(OBLITERATED-[A-Za-z0-9_-]+)[^|]{0,120}?(\d{2}\.\d{1,3})%\s*Same\s*top-p(?:[^|]{0,40}?(\d+\.\d{3,5})\s*KLD)?/i.exec(
      haystack,
    );
  if (fullMatch?.[1] && fullMatch[2]) {
    const topP = Number(fullMatch[2]);
    const kld = fullMatch[3] ? Number(fullMatch[3]) : null;
    if (Number.isFinite(topP)) {
      return {
        label: fullMatch[1],
        sameTopP: topP,
        kld: kld !== null && Number.isFinite(kld) ? kld : null,
        sourceRef: `STATE.md (${fullMatch[1]} 32/32 KLD)`,
      };
    }
  }

  // Fallback match: "OBLITERATED-Q6-97Plus finished 32/32 at 95.404 ± 0.232%"
  const altMatch = /(OBLITERATED-[A-Za-z0-9_-]+)[^|]{0,80}?(\d{2}\.\d{1,3})\s*(?:±|\+\/-)\s*\d+\.\d+%/i.exec(haystack);
  if (altMatch?.[1] && altMatch[2]) {
    const topP = Number(altMatch[2]);
    if (Number.isFinite(topP)) {
      return {
        label: altMatch[1],
        sameTopP: topP,
        kld: null,
        sourceRef: `STATE.md (${altMatch[1]})`,
      };
    }
  }
  return null;
}

/** Latest's own gate score from STATE.md's "Model" line, e.g. "93.81% Same top-p (KLD 0.0563, ...)". */
export function parseLatestQuality(liveState: LiveState): { sameTopP: number; kld: number } | null {
  const text = `${liveState.latest.model ?? ""} ${liveState.latest.measured ?? ""}`;
  const m = /(\d{2}\.\d{1,3})%\s*Same\s*top-p\s*\(\s*KLD\s*(\d+\.\d+)/i.exec(text);
  if (!m?.[1] || !m[2]) return null;
  const sameTopP = Number(m[1]);
  const kld = Number(m[2]);
  return Number.isFinite(sameTopP) && Number.isFinite(kld) ? { sameTopP, kld } : null;
}

function parseStateMdEngineLoadS(liveState: LiveState): number | null {
  const text = liveState.latest.measured ?? "";
  const m = /load\s+(\d+\.\d+)\s*s\s*\(engine\)/i.exec(text);
  if (!m?.[1]) return null;
  const val = Number(m[1]);
  return Number.isFinite(val) ? val : null;
}

function parseShardSizeFromText(text: string | null | undefined): number {
  if (!text) return 0;
  const mShard = /Shard1\s*=\s*(\d+(?:\.\d+)?)\s*(?:GiB|GB)/i.exec(text);
  if (mShard?.[1]) {
    const v = Number(mShard[1]);
    if (Number.isFinite(v) && v > 0) return Math.round(v * 10) / 10;
  }
  if (/dp[-_ ]?q6q8[-_ ]?29g/i.test(text)) return 29.4;
  if (/dp[-_ ]?4bit[-_ ]?20g/i.test(text)) return 20.5;
  return 0;
}

function classifyAgentRunQuality(run: AgentRun): { id: string; label: string; shortLabel: string; bpw: number } | null {
  const hay = `${run.runId} ${run.modelId ?? ""} ${run.stage ?? ""}`.toLowerCase();
  // Pinned-gate calibration rows: BF16 is the bar itself; Q8_0-vs-Q8_0 backend checks are not builds.
  if (hay.startsWith("calib-bf16")) {
    return { id: "bf16", label: "BF16 full model (the bar)", shortLabel: "BF16", bpw: 16.0 };
  }
  if (hay.startsWith("calib-q8")) return null;
  // Other base models are out of scope (AGENTS.md "One stack"); their runs stay in history only.
  if (/satv2|satellitedown|stock[-_ ]?qwen/.test(hay)) return null;
  if (/dp[-_ ]?q6q8/i.test(hay)) {
    return { id: "dp-q6q8-29g", label: "OBLITERATED-DP-Q6Q8-29G", shortLabel: "DP-Q6Q8", bpw: 6.4 };
  }
  if (/cshad256[-_ ]?dp20g/i.test(hay)) {
    return { id: "cshad256-dp20g", label: "OBLITERATED-CSHad256-DP20G", shortLabel: "CSHad-DP", bpw: 4.5 };
  }
  if (/cshad256[-_ ]?q4k/i.test(hay)) {
    return { id: "cshad256-q4k", label: "OBLITERATED-CSHad256-Q4K", shortLabel: "CSHad-Q4K", bpw: 4.6 };
  }
  if (/dp[-_ ]?4bit/i.test(hay)) {
    return { id: "dp-4bit-20g", label: "OBLITERATED-DP-4bit-20G", shortLabel: "DP-4bit", bpw: 4.5 };
  }
  if (/97plus/i.test(hay)) {
    return { id: "q6-97plus", label: "OBLITERATED-Q6-97Plus", shortLabel: "Q6-97Plus", bpw: 6.7 };
  }
  if (/q6[-_ ]?hq/i.test(hay)) {
    return { id: "q6-hq", label: "OBLITERATED-Q6-HQ", shortLabel: "Q6-HQ", bpw: 6.6 };
  }
  if (/q4[-_ ]?hq/i.test(hay)) {
    return { id: "q4-hq", label: "OBLITERATED-Q4-HQ (UD-IQ4_XS)", shortLabel: "Q4-HQ", bpw: 4.4 };
  }
  const rawName = (run.modelId || run.stage || run.runId).trim();
  if (!rawName) return null;
  const cleanShort = rawName
    .replace(/^.*[\\/]/, "")
    .replace(/^qwen4[-_]?/i, "")
    .replace(/^obliterated[-_]?/i, "")
    .replace(/^obl[-_]?/i, "")
    .slice(0, 12);
  return {
    id: `run-${rawName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`,
    label: rawName,
    shortLabel: cleanShort || rawName.slice(0, 12),
    bpw: 0,
  };
}

export function deriveQualityFrontier(
  snap: TelemetrySnapshot,
  agentRuns: readonly AgentRun[] = [],
): QualityFrontierPoint[] {
  const stateBest = parseStateMdQualityMetric(snap.liveState);
  const vpsEntries = [...snap.vps.results, ...snap.pc.kld, ...snap.colab.kld];

  const byKey = new Map<string, QualityFrontierPoint>();

  // Curated verified OBLITERATED quality frontier points (Shard 1 GB excludes 20.3 GB hardlinked Q8_0 PLE)
  const seeds: QualityFrontierPoint[] = [
    {
      id: "q4-hq",
      label: "OBLITERATED-Q4-HQ (UD-IQ4_XS)",
      shortLabel: "Q4-HQ",
      sameTopP: 91.99,
      kld: 0.0788,
      shard1Gb: 19.5,
      bpw: 4.4,
      source: "Local 32-chunk KLD (qwen4-10)",
    },
    {
      id: "q6-hq",
      label: "OBLITERATED-Q6-HQ",
      shortLabel: "Q6-HQ",
      sameTopP: 95.23,
      kld: 0.024,
      shard1Gb: 30.8,
      bpw: 6.6,
      source: "VPS 32/32 KLD",
    },
    {
      id: "q6-97plus",
      label: "OBLITERATED-Q6-97Plus",
      shortLabel: "Q6-97Plus",
      sameTopP: stateBest?.label.toLowerCase().includes("97plus") ? stateBest.sameTopP : 95.404,
      kld: stateBest?.label.toLowerCase().includes("97plus") && stateBest.kld !== null ? stateBest.kld : 0.02147,
      shard1Gb: 31.2,
      bpw: 6.7,
      source: stateBest?.label.toLowerCase().includes("97plus") ? stateBest.sourceRef : "VPS 32/32 KLD",
    },
    {
      id: "dp-q6q8-29g",
      label: "OBLITERATED-DP-Q6Q8-29G",
      shortLabel: "DP-Q6Q8",
      sameTopP: 95.47,
      kld: 0.0236,
      shard1Gb: 29.4,
      bpw: 6.4,
      source: "VPS CPU pinned gate (LOG 2026-12-07 01:45)",
    },
    {
      id: "bf16",
      label: "BF16 full model (the bar)",
      shortLabel: "BF16",
      sameTopP: BF16_VS_Q8_SAME_TOP_P,
      kld: 0.0249,
      shard1Gb: 70.0,
      bpw: 16.0,
      source: "VPS CPU pinned gate: BF16 vs Q8_0 (LOG 2026-12-07 01:45)",
      isReference: true,
    },
    {
      id: "q8-0",
      label: "OBLITERATED-Q8_0 (yardstick)",
      shortLabel: "Q8_0 Ref",
      sameTopP: 100.0,
      kld: 0.0,
      shard1Gb: 35.6,
      bpw: 8.5,
      source: "Ground truth reference (Pole 2)",
      isReference: true,
    },
  ];

  for (const s of seeds) {
    byKey.set(s.id, s);
  }

  const latestQuality = parseLatestQuality(snap.liveState);
  if (latestQuality) {
    byKey.set("latest", {
      id: "latest",
      label: `Latest (${snap.liveState.latest.alias ?? "qwen4-jonslatest"})`,
      shortLabel: "Latest",
      sameTopP: latestQuality.sameTopP,
      kld: latestQuality.kld,
      shard1Gb: 0,
      bpw: 0,
      source: "STATE.md Latest model line",
    });
  }

  // Merge verified D1 agent_runs with Same top-p measurements (e.g. DP-4bit-20G, DP-Q6Q8-29G, CSHad256)
  for (const run of agentRuns) {
    if (run.sameTopP === null || !Number.isFinite(run.sameTopP) || run.sameTopP <= 50 || run.sameTopP > 100) {
      continue;
    }
    const info = classifyAgentRunQuality(run);
    if (!info) continue;
    const kld = run.kldMean !== null && Number.isFinite(run.kldMean) && run.kldMean >= 0 ? run.kldMean : 0;
    const shard1Gb = parseShardSizeFromText(`${run.modelId ?? ""} ${run.notes ?? ""}`);
    const existing = byKey.get(info.id);
    // A pinned-gate (calib-*) score is the comparable one; older gates never replace it.
    if (existing?.source.startsWith("D1:calib-") && !run.runId.startsWith("calib-")) continue;
    if (existing) {
      existing.sameTopP = run.sameTopP;
      if (kld > 0) existing.kld = kld;
      if (shard1Gb > 0) existing.shard1Gb = shard1Gb;
      existing.source = `D1:${run.runId}`;
    } else {
      byKey.set(info.id, {
        id: info.id,
        label: info.label,
        shortLabel: info.shortLabel,
        sameTopP: run.sameTopP,
        kld,
        shard1Gb,
        bpw: info.bpw,
        source: `D1:${run.runId}`,
      });
    }
  }

  // Merge any live VPS/PC/Colab KLD rows that have a valid Same top-p
  for (const entry of vpsEntries) {
    if (entry.top === null || entry.top <= 0) continue;
    const low = entry.label.toLowerCase();
    if (low.includes("97plus")) {
      const existing = byKey.get("q6-97plus");
      if (existing) {
        existing.sameTopP = entry.top;
        existing.kld = entry.kld;
        existing.source = `${entry.source || "vps"}:${entry.label}`;
      }
    } else if (low.includes("q6_hq") || low.includes("q6-hq")) {
      const existing = byKey.get("q6-hq");
      if (existing) {
        existing.sameTopP = entry.top;
        existing.kld = entry.kld;
        existing.source = `${entry.source || "vps"}:${entry.label}`;
      }
    } else if (low.includes("q4_hq") || low.includes("q4-hq")) {
      const existing = byKey.get("q4-hq");
      if (existing) {
        existing.sameTopP = entry.top;
        existing.kld = entry.kld;
        existing.source = `${entry.source || "vps"}:${entry.label}`;
      }
    } else {
      const id = `live-${low.replace(/[^a-z0-9]+/g, "-")}`;
      byKey.set(id, {
        id,
        label: entry.label,
        shortLabel: entry.label.replace(/^obl[_-]?/i, "").slice(0, 14),
        sameTopP: entry.top,
        kld: entry.kld,
        shard1Gb: 0,
        bpw: 0,
        source: `${entry.source || "vps"}:${entry.label}`,
      });
    }
  }

  // Worst to best by KLD (the goal metric), yardsticks last; candidates without a KLD go first.
  return [...byKey.values()].sort((a, b) => {
    if (!!a.isReference !== !!b.isReference) return a.isReference ? 1 : -1;
    if (a.isReference) return b.kld - a.kld;
    const ak = a.kld > 0 ? a.kld : Number.POSITIVE_INFINITY;
    const bk = b.kld > 0 ? b.kld : Number.POSITIVE_INFINITY;
    return bk - ak || a.sameTopP - b.sameTopP;
  });
}

export function deriveMeasuredLatestSummary(
  snap: TelemetrySnapshot,
  agentRuns: readonly AgentRun[] = [],
): MeasuredLatestSummary {
  const fl = snap.project.facts.latest;
  const chatTimings = snap.pc.chatTimings ?? [];
  const runs = snap.pc.runs;

  const coldLatestRuns = chatTimings.filter(
    (c) =>
      c.load === "cold" &&
      isLatestModelName(c.model) &&
      (c.newPromptTokens === null || c.newPromptTokens >= 10_000),
  );
  const allColdRuns = coldLatestRuns.length > 0 ? coldLatestRuns : chatTimings.filter((c) => c.load === "cold");
  const latestRawColdChat = allColdRuns[allColdRuns.length - 1] ?? null;

  const healthyColdRuns = allColdRuns.filter((c) => !isDegradedColdChatRun(c));
  const degradedColdCount = allColdRuns.length - healthyColdRuns.length;
  const latestColdChat = healthyColdRuns[healthyColdRuns.length - 1] ?? latestRawColdChat;

  const warmRuns = chatTimings.filter(
    (c) => c.load === "warm" && isLatestModelName(c.model),
  );
  const latestWarmChat = warmRuns[warmRuns.length - 1] ?? chatTimings.filter((c) => c.load === "warm").at(-1) ?? null;
  const recentWarmPeak =
    warmRuns.slice(-6).reduce<ChatTimingRun | null>((best, cur) => {
      if (cur.decodeTps === null) return best;
      if (!best || (best.decodeTps ?? 0) < cur.decodeTps) return cur;
      return best;
    }, null) ?? latestWarmChat;

  const benchWithDecode = runs.filter((r) => r.tps !== null && r.tps > 0);
  const latestBenchDecode = benchWithDecode[benchWithDecode.length - 1] ?? null;
  const latestEvalRuns = benchWithDecode.filter((r) => {
    const hay = `${r.model ?? ""} ${r.label}`.toLowerCase();
    return hay.includes("qwen4-09") || hay.includes("jonslatest");
  });
  const bestLatestEval =
    latestEvalRuns.length > 0
      ? latestEvalRuns.reduce((best, cur) => ((cur.tps ?? 0) > (best.tps ?? 0) ? cur : best))
      : null;

  const latestBenchLoad = [...runs].reverse().find((r) => r.loadS !== null && r.loadS > 0) ?? null;
  const latestBenchPrefill = [...runs].reverse().find((r) => r.prefill !== null && r.prefill > 0) ?? null;

  const coldLoadEngineS = parseStateMdEngineLoadS(snap.liveState);

  // If latest raw cold run has a valid (faster) standby ready_s even when its prefill was contended,
  // keep ready_s from latestColdChat so every latency stage aligns to the same healthy cold run.
  const coldLoadS: ProvenanceMetric =
    latestColdChat?.readyS !== null && latestColdChat?.readyS !== undefined
      ? {
          value: latestColdChat.readyS,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
          detail:
            coldLoadEngineS !== null
              ? `standby · engine ${coldLoadEngineS.toFixed(2)} s`
              : `${latestColdChat.model} (${latestColdChat.load})`,
        }
      : latestBenchLoad?.loadS !== null && latestBenchLoad?.loadS !== undefined
        ? {
            value: latestBenchLoad.loadS,
            kind: "measured",
            sourceRef: latestBenchLoad.sourceRef ?? `bench/results.jsonl#L${latestBenchLoad.n + 1}`,
            atMs: null,
            detail: latestBenchLoad.label,
          }
        : {
            value: fl.coldLoadS,
            kind: "reference",
            sourceRef: "research/dashboard_facts.json",
            atMs: null,
          };

  const prefill15kS: ProvenanceMetric =
    latestColdChat?.prefillS !== null && latestColdChat?.prefillS !== undefined
      ? {
          value: latestColdChat.prefillS,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
          detail: latestColdChat.newPromptTokens ? `${latestColdChat.newPromptTokens.toLocaleString("en-US")} new tok` : undefined,
        }
      : {
          value: fl.prefill15kS,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const prefill15kTps: ProvenanceMetric =
    latestColdChat?.prefillTps !== null && latestColdChat?.prefillTps !== undefined
      ? {
          value: latestColdChat.prefillTps,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
        }
      : latestBenchPrefill?.prefill !== null && latestBenchPrefill?.prefill !== undefined
        ? {
            value: latestBenchPrefill.prefill,
            kind: "measured",
            sourceRef: latestBenchPrefill.sourceRef ?? `bench/results.jsonl#L${latestBenchPrefill.n + 1}`,
            atMs: null,
          }
        : {
            value: fl.prefill15kTps,
            kind: "reference",
            sourceRef: "research/dashboard_facts.json",
            atMs: null,
          };

  const firstReasoningS: ProvenanceMetric =
    latestColdChat?.firstReasoningS !== null && latestColdChat?.firstReasoningS !== undefined
      ? {
          value: latestColdChat.firstReasoningS,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
        }
      : {
          value: fl.firstReasoningS,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const firstToolS: ProvenanceMetric =
    latestColdChat?.firstAnswerOrToolS !== null && latestColdChat?.firstAnswerOrToolS !== undefined
      ? {
          value: latestColdChat.firstAnswerOrToolS,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
        }
      : {
          value: fl.firstToolS,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const decodeTpsCold: ProvenanceMetric =
    latestColdChat?.decodeTps !== null && latestColdChat?.decodeTps !== undefined
      ? {
          value: latestColdChat.decodeTps,
          kind: "measured",
          sourceRef: latestColdChat.sourceRef,
          atMs: latestColdChat.atMs,
        }
      : {
          value: fl.decodeTpsEval40,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const decodeTpsWarm: ProvenanceMetric | null =
    recentWarmPeak?.decodeTps !== null && recentWarmPeak?.decodeTps !== undefined
      ? {
          value: recentWarmPeak.decodeTps,
          kind: "measured",
          sourceRef: recentWarmPeak.sourceRef,
          atMs: recentWarmPeak.atMs,
        }
      : null;

  const decodeTpsBench: ProvenanceMetric =
    latestBenchDecode?.tps !== null && latestBenchDecode?.tps !== undefined
      ? {
          value: latestBenchDecode.tps,
          kind: "measured",
          sourceRef: latestBenchDecode.sourceRef ?? `bench/results.jsonl#L${latestBenchDecode.n + 1}`,
          atMs: null,
          detail: latestBenchDecode.label,
        }
      : {
          value: fl.decodeTpsEval40,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const decodeTpsEvalLatest: ProvenanceMetric =
    bestLatestEval?.tps !== null && bestLatestEval?.tps !== undefined
      ? {
          value: bestLatestEval.tps,
          kind: "measured",
          sourceRef: bestLatestEval.sourceRef ?? `bench/results.jsonl#L${bestLatestEval.n + 1}`,
          atMs: null,
          detail: bestLatestEval.label,
        }
      : {
          value: fl.decodeTpsEval40,
          kind: "reference",
          sourceRef: "research/dashboard_facts.json",
          atMs: null,
        };

  const vpsTopEntries = snap.vps.results.filter((r) => r.top !== null && r.top > 0);
  const bestVpsEntry =
    vpsTopEntries.length > 0
      ? vpsTopEntries.reduce((best, cur) => ((cur.top ?? 0) > (best.top ?? 0) ? cur : best))
      : null;
  const bestRunQuality =
    agentRuns
      .filter((r) => r.sameTopP !== null && r.sameTopP > 50 && r.sameTopP < 100)
      .reduce<AgentRun | null>((best, cur) => (!best || (cur.sameTopP ?? 0) > (best.sameTopP ?? 0) ? cur : best), null);
  const stateQuality = parseStateMdQualityMetric(snap.liveState);

  let bestVpsTopP: ProvenanceMetric;
  let bestVpsKld: number | null = null;

  const runTop = bestRunQuality?.sameTopP ?? null;
  const vpsTop = bestVpsEntry?.top ?? null;
  const stateTop = stateQuality?.sameTopP ?? null;

  if (
    runTop !== null &&
    bestRunQuality &&
    (vpsTop === null || runTop >= vpsTop) &&
    (stateTop === null || runTop >= stateTop)
  ) {
    bestVpsTopP = {
      value: runTop,
      kind: "measured",
      sourceRef: `D1:${bestRunQuality.runId}`,
      atMs: bestRunQuality.tsMs || snap.meta.receivedAtMs,
      detail: bestRunQuality.modelId ?? bestRunQuality.stage ?? bestRunQuality.runId,
    };
    bestVpsKld = bestRunQuality.kldMean;
  } else if (
    vpsTop !== null &&
    bestVpsEntry &&
    (stateTop === null || vpsTop >= stateTop)
  ) {
    bestVpsTopP = {
      value: vpsTop,
      kind: "measured",
      sourceRef: `vps:${bestVpsEntry.label}`,
      atMs: snap.meta.updatedTs?.["vps"] ?? null,
      detail: bestVpsEntry.label,
    };
    bestVpsKld = bestVpsEntry.kld;
  } else if (stateQuality) {
    bestVpsTopP = {
      value: stateQuality.sameTopP,
      kind: "measured",
      sourceRef: stateQuality.sourceRef,
      atMs: snap.meta.updatedTs?.["vps"] ?? snap.meta.receivedAtMs,
      detail: stateQuality.label,
    };
    bestVpsKld = stateQuality.kld;
  } else {
    bestVpsTopP = {
      value: 95.4,
      kind: "reference",
      sourceRef: "STATE.md (Q6-97Plus)",
      atMs: null,
      detail: "OBLITERATED-Q6-97Plus",
    };
    bestVpsKld = 0.02147;
  }

  return {
    coldLoadS,
    prefill15kS,
    prefill15kTps,
    firstReasoningS,
    firstToolS,
    decodeTpsCold,
    decodeTpsWarm,
    decodeTpsBench,
    decodeTpsEvalLatest,
    bestVpsTopP,
    bestVpsKld,
    coldLoadEngineS,
    degradedColdCount,
    chatRunCount: chatTimings.length,
    benchRunCount: runs.length,
    latestColdChat,
    latestRawColdChat,
    latestWarmChat,
  };
}

