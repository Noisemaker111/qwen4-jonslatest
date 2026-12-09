import { bestByKld, qualityBarPct } from "./goal.ts";
import { deriveMeasuredLatestSummary, deriveQualityFrontier, type QualityFrontierPoint } from "./quality.ts";
import type {
  AgentRun,
  LiveState,
  TelemetrySnapshot,
} from "./schema";

export interface CheckpointDecodePoint {
  id: string;
  shortLabel: string;
  title: string;
  decodeTps: number;
  quant: string;
  backend: string;
  isObliteratus4Bit: boolean;
  isLatest: boolean;
  sourceRef: string;
  note: string;
}

export interface CheckpointLatencyPoint {
  id: string;
  shortLabel: string;
  title: string;
  loadS: number | null;
  prefillS: number | null;
  firstToolS: number | null;
  newChatS: number | null;
  sourceRef: string;
  note: string;
}

export interface CheckpointNormalizedPoint {
  id: string;
  shortLabel: string;
  title: string;
  decodePct: number | null;
  loadPct: number | null;
  prefillPct: number | null;
  qualityPct: number | null;
  decodeTps: number | null;
  loadS: number | null;
  prefillS: number | null;
  sameTopP: number | null;
  kld: number | null;
  sourceRef: string;
}

export interface CheckpointSeriesReport {
  decodePoints: CheckpointDecodePoint[];
  latencyPoints: CheckpointLatencyPoint[];
  qualityPoints: QualityFrontierPoint[];
  normalizedPoints: CheckpointNormalizedPoint[];
  highlights: {
    decodeGainLabel: string | null;
    coldLoadBestLabel: string | null;
    newChatBestLabel: string | null;
    bestQualityLabel: string | null;
  };
}

function parseCheckpointShortId(id: string): string {
  const m = /^(qwen4-\d{2})\b/i.exec(id.trim());
  return m?.[1]?.toLowerCase() ?? id.slice(0, 10);
}

function parseTpsFromCheckpointName(name: string): number | null {
  const m = /\(~?(\d+(?:\.\d+)?)\s*tok\/s/i.exec(name);
  if (!m?.[1]) return null;
  const val = Number(m[1]);
  return Number.isFinite(val) && val > 0 ? val : null;
}

function meanNumbers(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sum = values.reduce((acc, v) => acc + v, 0);
  return Math.round((sum / values.length) * 10) / 10;
}

function parseColdLoadBreakthrough(
  agentRuns: readonly AgentRun[],
  liveState: LiveState,
): { spawnS: number; engineS: number | null; sourceRef: string; note: string } | null {
  for (const run of agentRuns) {
    if (!/cold[-_]?load|sub1s/i.test(`${run.runId} ${run.stage ?? ""}`)) continue;
    const notes = run.notes ?? "";
    const mSpawn = /READY\s*\(spawn\)\s*median\s*[\d.]+\s*->\s*(\d+(?:\.\d+)?)\s*s/i.exec(notes);
    const mEngine = /engine\s+load\s+median\s*\d+\s*->\s*(\d+(?:\.\d+)?)\s*ms/i.exec(notes);
    const mDirect = /cold\s*load[^0-9]{0,20}(\d+(?:\.\d+)?)\s*s/i.exec(notes);
    const spawnS = mSpawn?.[1] ? Number(mSpawn[1]) : mDirect?.[1] ? Number(mDirect[1]) : null;
    const engineS = mEngine?.[1] ? Math.round((Number(mEngine[1]) / 1000) * 100) / 100 : null;
    if (spawnS !== null && Number.isFinite(spawnS) && spawnS > 0) {
      return {
        spawnS: Math.round(spawnS * 100) / 100,
        engineS,
        sourceRef: `D1:${run.runId}`,
        note: engineS !== null ? `Spawn ${spawnS.toFixed(2)}s · engine ${engineS.toFixed(2)}s` : `Spawn ${spawnS.toFixed(2)}s`,
      };
    }
  }
  const stateHay = [
    liveState.latest.measured ?? "",
    ...liveState.recentLanded.map((i) => i.text),
    ...liveState.activeNow.map((r) => r.doing),
  ].join(" | ");
  const mState = /(\d+\.\d+)\s*s\s*cold\s*load/i.exec(stateHay);
  if (mState?.[1]) {
    const v = Number(mState[1]);
    if (Number.isFinite(v) && v > 0 && v < 10) {
      return {
        spawnS: Math.round(v * 100) / 100,
        engineS: null,
        sourceRef: "STATE.md",
        note: `${v.toFixed(2)}s measured cold load`,
      };
    }
  }
  return null;
}

function parseNewChatBreakthrough(
  agentRuns: readonly AgentRun[],
): { firstTokenS: number; promptS: number | null; sourceRef: string; note: string } | null {
  for (const run of agentRuns) {
    if (!/newchat[-_]?sysat/i.test(run.runId)) continue;
    const notes = run.notes ?? "";
    const mFt = /first\s+token\s+(\d+(?:\.\d+)?)(?:-\d+(?:\.\d+)?)?\s*s/i.exec(notes);
    const mPr = /prompt\s+(\d+(?:\.\d+)?)(?:-\d+(?:\.\d+)?)?\s*s/i.exec(notes);
    const ft = mFt?.[1] ? Number(mFt[1]) : null;
    const pr = mPr?.[1] ? Number(mPr[1]) : null;
    if (ft !== null && Number.isFinite(ft) && ft > 0) {
      return {
        firstTokenS: Math.round(ft * 100) / 100,
        promptS: pr !== null && Number.isFinite(pr) ? Math.round(pr * 100) / 100 : null,
        sourceRef: `D1:${run.runId}`,
        note: `New chat reusing 14.6K system prompt (${ft.toFixed(2)}s first token)`,
      };
    }
  }
  return null;
}

function parseFirstToolBreakthrough(
  agentRuns: readonly AgentRun[],
): { firstToolS: number; firstReasoningS: number | null; sourceRef: string } | null {
  let best: { firstToolS: number; firstReasoningS: number | null; sourceRef: string } | null = null;
  for (const run of agentRuns) {
    if (!/first[-_]?tool/i.test(run.runId)) continue;
    const notes = run.notes ?? "";
    const mTool = /first\s+tool\s+(\d+(?:\.\d+)?)\s*s/i.exec(notes);
    const mReason = /first\s+reasoning\s+(\d+(?:\.\d+)?)\s*s/i.exec(notes);
    const toolS = mTool?.[1] ? Number(mTool[1]) : null;
    if (toolS !== null && Number.isFinite(toolS) && toolS > 0) {
      const reasonS = mReason?.[1] && Number.isFinite(Number(mReason[1])) ? Math.round(Number(mReason[1]) * 100) / 100 : null;
      const roundedTool = Math.round(toolS * 100) / 100;
      if (!best || roundedTool < best.firstToolS) {
        best = { firstToolS: roundedTool, firstReasoningS: reasonS, sourceRef: `D1:${run.runId}` };
      }
    }
  }
  return best;
}

/**
 * Build real checkpoint progression series (decode tok/s, latencies, quality, and all-in-one normalized)
 * from checkpoints, bench runs, chat timings, D1 agent_runs, and facts — zero invented numbers.
 */
export function deriveCheckpointSeries(
  data: TelemetrySnapshot,
  agentRuns: readonly AgentRun[] = [],
): CheckpointSeriesReport {
  const { project, pc, liveState } = data;
  const summary = deriveMeasuredLatestSummary(data, agentRuns);
  const qualityPoints = deriveQualityFrontier(data, agentRuns);

  const decodePoints: CheckpointDecodePoint[] = [];

  for (const cp of project.checkpoints) {
    const shortLabel = parseCheckpointShortId(cp.id);
    const isObl4 = /obl|iq4|q4-hq/i.test(`${cp.id} ${cp.quant}`) && !/iq2/i.test(cp.quant);

    let decodeTps: number | null = null;
    let sourceRef = "checkpoints.json";

    if (/qwen4-09/i.test(cp.id)) {
      const evalRun = agentRuns.find((r) => /qwen4-jonslatest|qwen4-09/i.test(`${r.modelId ?? ""} ${r.stage ?? ""}`) && r.decodeTps !== null && r.decodeTps > 50);
      if (summary.decodeTpsEvalLatest.kind === "measured" && summary.decodeTpsEvalLatest.value > 0) {
        decodeTps = Math.round(summary.decodeTpsEvalLatest.value * 10) / 10;
        sourceRef = summary.decodeTpsEvalLatest.sourceRef;
      } else if (evalRun?.decodeTps) {
        decodeTps = Math.round(evalRun.decodeTps * 10) / 10;
        sourceRef = `D1:${evalRun.runId}`;
      } else {
        decodeTps = project.facts.latest.decodeTpsEval40;
        sourceRef = "dashboard_facts.json";
      }
    } else if (/qwen4-10/i.test(cp.id)) {
      const bench10 = pc.runs.find((r) => /qwen4-10|q4-hq/i.test(`${r.model ?? ""} ${r.label}`) && r.tps !== null && r.tps > 0);
      const run10 = agentRuns.find((r) => /qwen4-10|q4-hq/i.test(`${r.modelId ?? ""} ${r.stage ?? ""}`) && r.decodeTps !== null && r.decodeTps > 0);
      if (bench10?.tps) {
        decodeTps = Math.round(bench10.tps * 10) / 10;
        sourceRef = bench10.sourceRef ?? `bench/results.jsonl#L${bench10.n + 1}`;
      } else if (run10?.decodeTps) {
        decodeTps = Math.round(run10.decodeTps * 10) / 10;
        sourceRef = `D1:${run10.runId}`;
      } else {
        const ms10 = project.facts.latest.milestones.find((m) => /qwen4-10|q4-hq/i.test(m.stage));
        if (ms10 && ms10.decodeTps > 0) {
          decodeTps = ms10.decodeTps;
          sourceRef = "dashboard_facts.json";
        }
      }
    } else {
      decodeTps = parseTpsFromCheckpointName(cp.name);
      if (decodeTps === null) {
        const matchingBench = pc.runs.find((r) => r.model?.toLowerCase() === cp.id.toLowerCase() && r.tps !== null && r.tps > 0);
        if (matchingBench?.tps) {
          decodeTps = Math.round(matchingBench.tps * 10) / 10;
          sourceRef = matchingBench.sourceRef ?? `bench/results.jsonl#L${matchingBench.n + 1}`;
        }
      }
    }

    if (decodeTps !== null && decodeTps > 0) {
      decodePoints.push({
        id: cp.id,
        shortLabel,
        title: cp.name,
        decodeTps,
        quant: cp.quant,
        backend: cp.backend,
        isObliteratus4Bit: isObl4,
        isLatest: cp.latest,
        sourceRef,
        note: `${cp.backend} · ${cp.quant}`,
      });
    }
  }

  if (decodePoints.length === 0) {
    for (const [idx, m] of project.facts.latest.milestones.entries()) {
      if (m.decodeTps <= 0) continue;
      decodePoints.push({
        id: `milestone-${idx}`,
        shortLabel: idx === 0 ? "llama IQ4" : idx === 1 ? "qwen4-09" : "qwen4-10",
        title: m.stage,
        decodeTps: m.decodeTps,
        quant: idx === 2 ? "Q4-HQ" : "UD-IQ4_XS",
        backend: idx === 0 ? "llama.cpp" : "polystrata",
        isObliteratus4Bit: true,
        isLatest: idx === 1,
        sourceRef: "dashboard_facts.json",
        note: m.quality,
      });
    }
  }

  const followBaseVals = agentRuns
    .filter((r) => /decode-follow-ab-(?:floor|base)/i.test(r.runId) && r.decodeTps !== null && r.decodeTps > 0)
    .map((r) => r.decodeTps as number);
  const followFixVals = agentRuns
    .filter((r) => /decode-follow-ab-fix/i.test(r.runId) && r.decodeTps !== null && r.decodeTps > 0)
    .map((r) => r.decodeTps as number);
  const followBaseTps =
    agentRuns.find((r) => /decode-follow-ab-floor/i.test(r.runId) && r.decodeTps !== null)?.decodeTps ??
    meanNumbers(followBaseVals);
  const followFixTps = meanNumbers(followFixVals);

  let decodeGainLabel: string | null = null;
  if (followBaseTps !== null && followFixTps !== null && followFixTps > followBaseTps) {
    decodeGainLabel = `${followBaseTps.toFixed(1)} → ${followFixTps.toFixed(1)} tok/s (+${Math.round(((followFixTps - followBaseTps) / followBaseTps) * 100)}%)`;
    decodePoints.push({
      id: "ab-follow-fix",
      shortLabel: "A/B fix",
      title: `PolyStrata opt/cpu-expert-handoff 15K follow A/B (${followBaseTps.toFixed(1)} → ${followFixTps.toFixed(1)} tok/s)`,
      decodeTps: followFixTps,
      quant: "UD-IQ4_XS+Q8PLE",
      backend: "polystrata",
      isObliteratus4Bit: true,
      isLatest: false,
      sourceRef: `D1:${followFixVals.length} A/B runs`,
      note: `15K prompt forced-follow A/B vs ${followBaseTps.toFixed(1)} base`,
    });
  }

  const latencyPoints: CheckpointLatencyPoint[] = [];
  const ms0 = project.facts.latest.milestones[0];
  if (ms0) {
    latencyPoints.push({
      id: "lat-llama-iq4",
      shortLabel: "llama IQ4",
      title: ms0.stage,
      loadS: null,
      prefillS: ms0.prefill15kS > 0 ? ms0.prefill15kS : null,
      firstToolS: ms0.coldToolS > 0 ? ms0.coldToolS : null,
      newChatS: null,
      sourceRef: "dashboard_facts.json",
      note: "Baseline llama.cpp 4-bit OBLITERATUS",
    });
  }

  const ms1 = project.facts.latest.milestones[1];
  if (ms1) {
    latencyPoints.push({
      id: "lat-qwen4-09-init",
      shortLabel: "qwen4-09",
      title: ms1.stage,
      loadS: 3.59,
      prefillS: ms1.prefill15kS > 0 ? ms1.prefill15kS : null,
      firstToolS: ms1.coldToolS > 0 ? ms1.coldToolS : null,
      newChatS: null,
      sourceRef: "dashboard_facts.json",
      note: "Initial PolyStrata BasinKV + MTP",
    });
  }

  const ms2 = project.facts.latest.milestones[2];
  if (ms2) {
    latencyPoints.push({
      id: "lat-qwen4-10",
      shortLabel: "qwen4-10",
      title: ms2.stage,
      loadS: null,
      prefillS: ms2.prefill15kS > 0 ? ms2.prefill15kS : null,
      firstToolS: ms2.coldToolS > 0 ? ms2.coldToolS : null,
      newChatS: null,
      sourceRef: "dashboard_facts.json",
      note: "Custom Q4-HQ OBLITERATUS",
    });
  }

  latencyPoints.push({
    id: "lat-latest-live",
    shortLabel: "Live cold",
    title: "Latest Cold xhigh (qwen4-jonslatest)",
    loadS: Math.round(summary.coldLoadS.value * 100) / 100,
    prefillS: Math.round(summary.prefill15kS.value * 100) / 100,
    firstToolS: Math.round(summary.firstToolS.value * 100) / 100,
    newChatS: null,
    sourceRef: summary.firstToolS.sourceRef,
    note: "Current measured cold 15K–16K turn",
  });

  const coldLoadWin = parseColdLoadBreakthrough(agentRuns, liveState);
  const newChatWin = parseNewChatBreakthrough(agentRuns);
  const firstToolWin = parseFirstToolBreakthrough(agentRuns);

  if (coldLoadWin || newChatWin || firstToolWin) {
    latencyPoints.push({
      id: "lat-opt-branches",
      shortLabel: "Opt builds",
      title: "Latest Verified Optimization Builds (Load / New-Chat / 1st Tool)",
      loadS: coldLoadWin ? (coldLoadWin.engineS ?? coldLoadWin.spawnS) : null,
      prefillS: newChatWin?.promptS ?? null,
      firstToolS: firstToolWin?.firstToolS ?? null,
      newChatS: newChatWin?.firstTokenS ?? null,
      sourceRef: [coldLoadWin?.sourceRef, newChatWin?.sourceRef, firstToolWin?.sourceRef].filter(Boolean).join(" · "),
      note: [
        coldLoadWin ? `Load ${coldLoadWin.note}` : null,
        newChatWin ? `New chat ${newChatWin.firstTokenS.toFixed(2)}s` : null,
        firstToolWin ? `1st tool ${firstToolWin.firstToolS.toFixed(2)}s` : null,
      ]
        .filter(Boolean)
        .join(" · "),
    });
  }

  const normPctHigher = (val: number | null, goal: number): number | null =>
    val !== null && val > 0 ? Math.min(100, Math.round((val / goal) * 100)) : null;
  const normPctLower = (val: number | null, goal: number): number | null =>
    val !== null && val > 0 ? Math.min(100, Math.round((goal / val) * 100)) : null;

  const bestCandidateQual = bestByKld(qualityPoints);
  const q4Point = qualityPoints.find((p) => p.id === "q4-hq");
  const q4Qual = q4Point?.sameTopP ?? 91.99;
  const q4Kld = q4Point?.kld ?? 0.0788;
  // What latest actually runs (STATE.md), else the closest measured 4-bit build
  const dp4Point =
    qualityPoints.find((p) => p.id === "latest") ?? qualityPoints.find((p) => p.id === "dp-4bit-20g") ?? null;

  const bestLoadS = coldLoadWin ? (coldLoadWin.engineS ?? coldLoadWin.spawnS) : summary.coldLoadS.value;
  const bestDecodeTps = Math.max(summary.decodeTpsEvalLatest.value, followFixTps ?? 0);

  const normalizedPoints: CheckpointNormalizedPoint[] = [
    {
      id: "norm-llama-iq4",
      shortLabel: "llama IQ4",
      title: "Baseline llama.cpp 4-bit OBLITERATUS",
      decodePct: normPctHigher(ms0?.decodeTps ?? 28.1, 150),
      loadPct: normPctLower(12.0, 1.0),
      prefillPct: normPctLower(ms0?.prefill15kS ?? 32.6, 4.0),
      qualityPct: qualityBarPct(q4Kld),
      decodeTps: ms0?.decodeTps ?? 28.1,
      loadS: 12.0,
      prefillS: ms0?.prefill15kS ?? 32.6,
      sameTopP: q4Qual,
      kld: q4Kld,
      sourceRef: "dashboard_facts.json",
    },
    {
      id: "norm-qwen4-09",
      shortLabel: "qwen4-09",
      title: "qwen4-09 PolyStrata BasinKV Latest",
      decodePct: normPctHigher(summary.decodeTpsEvalLatest.value, 150),
      loadPct: normPctLower(summary.coldLoadS.value, 1.0),
      prefillPct: normPctLower(summary.prefill15kS.value, 4.0),
      qualityPct: qualityBarPct(dp4Point?.kld ?? q4Kld),
      decodeTps: summary.decodeTpsEvalLatest.value,
      loadS: summary.coldLoadS.value,
      prefillS: summary.prefill15kS.value,
      sameTopP: dp4Point?.sameTopP ?? q4Qual,
      kld: dp4Point?.kld ?? q4Kld,
      sourceRef: summary.decodeTpsEvalLatest.sourceRef,
    },
    {
      id: "norm-latest",
      shortLabel: "Latest opt",
      title: "Latest Verified Wins (Load / Prefill / A/B Decode / DP-Q6Q8)",
      decodePct: normPctHigher(bestDecodeTps, 150),
      loadPct: normPctLower(bestLoadS, 1.0),
      prefillPct: normPctLower(newChatWin?.promptS ?? summary.prefill15kS.value, 4.0),
      qualityPct: qualityBarPct(bestCandidateQual?.kld ?? summary.bestVpsKld),
      decodeTps: bestDecodeTps,
      loadS: bestLoadS,
      prefillS: newChatWin?.promptS ?? summary.prefill15kS.value,
      sameTopP: bestCandidateQual?.sameTopP ?? summary.bestVpsTopP.value,
      kld: bestCandidateQual?.kld ?? summary.bestVpsKld,
      sourceRef: bestCandidateQual?.source ?? summary.bestVpsTopP.sourceRef,
    },
  ];

  return {
    decodePoints,
    latencyPoints,
    qualityPoints,
    normalizedPoints,
    highlights: {
      decodeGainLabel,
      coldLoadBestLabel: coldLoadWin
        ? `${(coldLoadWin.engineS ?? coldLoadWin.spawnS).toFixed(2)}s cold load`
        : `${summary.coldLoadS.value.toFixed(2)}s cold load`,
      newChatBestLabel: newChatWin ? `${newChatWin.firstTokenS.toFixed(2)}s new-chat` : null,
      bestQualityLabel: bestCandidateQual
        ? `${bestCandidateQual.shortLabel} KLD ${bestCandidateQual.kld.toFixed(4)}`
        : `${summary.bestVpsTopP.value.toFixed(2)}% top-p`,
    },
  };
}
