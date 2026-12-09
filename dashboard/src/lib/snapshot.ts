import {
  formatCompactTokens,
} from "./format.ts";
import { asArr, asNullStr, asNum, asNumOr, asRec, asStr, normalizeEpochMs } from "./coerce.ts";
import { deriveMeasuredLatestSummary } from "./quality.ts";
import { normalizeLiveState } from "./state-md.ts";
import type {
  BenchmarkRun,
  ChatTimingRun,
  Checkpoint,
  ColabSession,
  ConcurrencySlot,
  ConcurrencyState,
  FactsData,
  GitCommit,
  HistoryPoint,
  InFlightInference,
  InferenceEvent,
  KldEntry,
  PcTelemetry,
  ProcEntry,
  RetryChainSummary,
  TelemetrySnapshot,
  VpsProcessSchema,
} from "./schema";

export const BASELINE_FACTS: FactsData = {
  hardware: {
    gpu: "RTX 3070 8 GB",
    vramGb: 8,
    vramBwGbs: 448,
    cpu: "Ryzen 9 3900X (12C/24T)",
    ram: "64 GB DDR4-3200",
    ramBwGbs: 51,
    pcieGbsMeasured: 24,
  },
  latest: {
    name: "Qwen4-35B-A3B OBLITERATUS",
    alias: "ollama/qwen4-jonslatest -> ollama/qwen4-09-obl-iq4-poly-q8ple",
    baseQuant: "UD-IQ4_XS + hardlinked Q8_0 PLE (42.3 GB)",
    engine: "PolyStrata BasinKV (4096 resident · quest · cap 16 · int8) + blk.40 MTP + --lazy",
    contextSlot: 266240,
    vramExpertCacheGib: 3.4,
    coldLoadS: 3.25,
    prefill15kS: 8.13,
    prefill15kTps: 2012,
    firstReasoningS: 11.83,
    firstToolS: 12.8,
    decodeTpsChat: "69-83",
    decodeTpsEval40: 83.3,
    mtpAcceptPct: 83.3,
    quality40Task: "38/40 (DP-Q6Q8-29G: KLD 0.0236 vs Q8_0, under BF16's 0.0249)",
    milestones: [
      {
        stage: "llama.cpp 4-bit OBLITERATUS (1.2 GiB cache)",
        coldToolS: 49.1,
        prefill15kS: 32.6,
        decodeTps: 28.1,
        quality: "38/40",
      },
      {
        stage: "PolyStrata BasinKV + MTP + Q8 PLE (qwen4-09)",
        coldToolS: 14.8,
        prefill15kS: 8.37,
        decodeTps: 83.3,
        quality: "38/40 (18/20 HE)",
      },
      {
        stage: "Custom Q4-HQ + PolyStrata (qwen4-10, 85.9% MTP)",
        coldToolS: 14.8,
        prefill15kS: 9.58,
        decodeTps: 71.4,
        quality: "38/40 (19/20 HE)",
      },
    ],
  },
  model: {
    name: "Qwen4-35B-A3B",
    paramsTotalB: 35,
    paramsActiveB: 3,
    ngramEmbeddingB: 20.5,
    layers: 40,
    layout: "10 x (3 Gated DeltaNet + 1 QSA sparse attention), all 40 layers MoE",
    experts: 256,
    expertsActive: "8 routed + 1 shared",
    expertFfn: 512,
    hidden: 2048,
    sparseAttentionBudgetTokens: 2048,
  },
  stepAnatomy: [
    { part: "Dense matmuls (1.78 GB VRAM)", today: 6.3, floor: 3.98, lever: "Per-shape Q6_K/Q8_0 kernels, slim lm_head" },
    { part: "Expert misses (PCIe 24 GB/s)", today: 5.0, floor: 1.86, lever: "Ping-pong staging, dedupe reads, DDR4 CPU assist" },
    { part: "Small ops + quantize + launches", today: 5.1, floor: 0.5, lever: "GDN/conv/shexp CUDA fusions" },
    { part: "Draft + host sync between steps", today: 3.7, floor: 1.23, lever: "Recalibrated DFlash2 + embedded blk.40 MTP" },
    { part: "Expert hits in VRAM", today: 3.0, floor: 1.59, lever: "Wider loads, larger 3.4+ GiB VRAM cache" },
  ],
  limits: [
    { what: "PolyStrata qwen4-09 4-bit + MTP (measured)", tps: 83.3, kind: "measured", note: "266K BasinKV, 3.59 s load, 8.37 s 15K prefill" },
    { what: "+ Recalibrated DFlash2 (Q4_0) on PolyStrata", tps: 200, kind: "engineering", note: "Lossless speculative decode target" },
    { what: "Serial byte roofline (4-token verify)", tps: 393, kind: "roofline", note: "448 GB/s VRAM + 24 GB/s PCIe" },
    { what: "Hidden misses + 8-wide draft roofline", tps: 610, kind: "roofline", note: "Overlap PCIe + DDR4 misses + draft trees" },
  ],
  quantReference: [
    { quant: "BF16 (unquantized)", bpw: 16.0, sizeGb: 70.0, kld: 0.0, top1: 100.0, acc: 95.3, expertMib: 6.4, roofTps: 48 },
    { quant: "Q8_0 (yardstick, vs BF16)", bpw: 8.5, sizeGb: 35.6, kld: 0.0249, top1: 95.21, acc: 95.3, expertMib: 3.4, roofTps: 90 },
    { quant: "OBLITERATED-Q6-97Plus (VPS)", bpw: 6.7, sizeGb: 31.2, kld: 0.0215, top1: 95.4, acc: 95.2, expertMib: 2.7, roofTps: 110 },
    { quant: "OBLITERATED-Q6-HQ (VPS)", bpw: 6.6, sizeGb: 30.8, kld: 0.024, top1: 95.23, acc: 95.2, expertMib: 2.65, roofTps: 112 },
    { quant: "UD-Q4_K_XL", bpw: 4.9, sizeGb: 22.0, kld: 0.0375, top1: 93.2, acc: 95.0, expertMib: 2.0, roofTps: 145 },
    { quant: "OBLITERATED-Q4-HQ (local)", bpw: 4.4, sizeGb: 19.5, kld: 0.0788, top1: 91.99, acc: 95.0, expertMib: 1.78, roofTps: 158 },
    { quant: "UD-IQ3_XXS", bpw: 3.2, sizeGb: 14.5, kld: 0.076, top1: 90.0, acc: 94.8, expertMib: 1.32, roofTps: 197 },
    { quant: "UD-Q2_K_XL", bpw: 3.0, sizeGb: 13.6, kld: 0.093, top1: 89.0, acc: 94.8, expertMib: 1.23, roofTps: 220 },
    { quant: "UD-IQ2_XXS", bpw: 2.2, sizeGb: 9.8, kld: 0.194, top1: 84.0, acc: 93.6, expertMib: 0.87, roofTps: 346 },
  ],
};


function normalizeKld(arr: unknown): KldEntry[] {
  return asArr(arr)
    .map((item) => {
      const r = asRec(item);
      const kld = asNum(r["kld"]);
      if (kld === null) return null;
      return {
        label: asStr(r["label"]),
        kld,
        top: asNum(r["top"]),
        source: asStr(r["source"]),
      };
    })
    .filter((x): x is KldEntry => x !== null);
}

function normalizeFacts(rawFacts: unknown): FactsData {
  const f = asRec(rawFacts);
  const hw = asRec(f["hardware"]);
  const fl = asRec(f["latest"] ?? f["flagship"]);
  const flm = asRec(fl["metrics"]);
  const mod = asRec(f["model"]);
  const stepRec = asRec(f["step_anatomy_ms"] ?? f["stepAnatomy"]);
  const rawParts = asArr(stepRec["parts"] ?? f["stepAnatomy"]);
  const rawLimits = asArr(f["limits"]);
  const qRefRec = asRec(f["quant_reference"]);
  const rawQuants = asArr(qRefRec["rows"] ?? f["quantReference"]);
  const rawMilestones = asArr(fl["milestones"]);

  return {
    hardware: {
      gpu: asStr(hw["gpu"], BASELINE_FACTS.hardware.gpu),
      vramGb: asNumOr(hw["vram_gb"] ?? hw["vramGb"], BASELINE_FACTS.hardware.vramGb),
      vramBwGbs: asNumOr(hw["vram_bw_gbs"] ?? hw["vramBwGbs"], BASELINE_FACTS.hardware.vramBwGbs),
      cpu: asStr(hw["cpu"], BASELINE_FACTS.hardware.cpu),
      ram: asStr(hw["ram"], BASELINE_FACTS.hardware.ram),
      ramBwGbs: asNumOr(hw["ram_bw_gbs"] ?? hw["ramBwGbs"], BASELINE_FACTS.hardware.ramBwGbs),
      pcieGbsMeasured: asNumOr(hw["pcie_gbs_measured"] ?? hw["pcieGbsMeasured"], BASELINE_FACTS.hardware.pcieGbsMeasured),
    },
    latest: {
      name: asStr(fl["name"], BASELINE_FACTS.latest.name),
      alias: asStr(fl["alias"], BASELINE_FACTS.latest.alias),
      baseQuant: asStr(fl["base_quant"] ?? fl["baseQuant"], BASELINE_FACTS.latest.baseQuant),
      engine: asStr(fl["engine"], BASELINE_FACTS.latest.engine),
      contextSlot: asNumOr(fl["context_slot"] ?? fl["contextSlot"], BASELINE_FACTS.latest.contextSlot),
      vramExpertCacheGib: asNumOr(fl["vram_expert_cache_gib"] ?? fl["vramExpertCacheGib"], BASELINE_FACTS.latest.vramExpertCacheGib),
      coldLoadS: asNumOr(flm["cold_load_s"] ?? fl["coldLoadS"], BASELINE_FACTS.latest.coldLoadS),
      prefill15kS: asNumOr(flm["prefill_15k_s"] ?? fl["prefill15kS"], BASELINE_FACTS.latest.prefill15kS),
      prefill15kTps: asNumOr(flm["prefill_15k_tps"] ?? fl["prefill15kTps"], BASELINE_FACTS.latest.prefill15kTps),
      firstReasoningS: asNumOr(flm["first_reasoning_s"] ?? fl["firstReasoningS"], BASELINE_FACTS.latest.firstReasoningS),
      firstToolS: asNumOr(flm["first_tool_s"] ?? fl["firstToolS"], BASELINE_FACTS.latest.firstToolS),
      decodeTpsChat: asStr(flm["decode_tps_chat"] ?? fl["decodeTpsChat"], BASELINE_FACTS.latest.decodeTpsChat),
      decodeTpsEval40: asNumOr(flm["decode_tps_eval40"] ?? fl["decodeTpsEval40"], BASELINE_FACTS.latest.decodeTpsEval40),
      mtpAcceptPct: asNumOr(flm["mtp_accept_pct"] ?? fl["mtpAcceptPct"], BASELINE_FACTS.latest.mtpAcceptPct),
      quality40Task: asStr(flm["quality_40_task"] ?? fl["quality40Task"], BASELINE_FACTS.latest.quality40Task),
      milestones:
        rawMilestones.length > 0
          ? rawMilestones.map((m) => {
              const r = asRec(m);
              return {
                stage: asStr(r["stage"]),
                coldToolS: asNumOr(r["cold_tool_s"] ?? r["coldToolS"], 0),
                prefill15kS: asNumOr(r["prefill_15k_s"] ?? r["prefill15kS"], 0),
                decodeTps: asNumOr(r["decode_tps"] ?? r["decodeTps"], 0),
                quality: asStr(r["quality"]),
              };
            })
          : BASELINE_FACTS.latest.milestones,
    },
    model: {
      name: asStr(mod["name"], BASELINE_FACTS.model.name),
      paramsTotalB: asNumOr(mod["params_total_b"] ?? mod["paramsTotalB"], BASELINE_FACTS.model.paramsTotalB),
      paramsActiveB: asNumOr(mod["params_active_b"] ?? mod["paramsActiveB"], BASELINE_FACTS.model.paramsActiveB),
      ngramEmbeddingB: asNumOr(mod["ngram_embedding_b"] ?? mod["ngramEmbeddingB"], BASELINE_FACTS.model.ngramEmbeddingB),
      layers: asNumOr(mod["layers"], BASELINE_FACTS.model.layers),
      layout: asStr(mod["layout"], BASELINE_FACTS.model.layout),
      experts: asNumOr(mod["experts"], BASELINE_FACTS.model.experts),
      expertsActive: asStr(mod["experts_active"] ?? mod["expertsActive"], BASELINE_FACTS.model.expertsActive),
      expertFfn: asNumOr(mod["expert_ffn"] ?? mod["expertFfn"], BASELINE_FACTS.model.expertFfn),
      hidden: asNumOr(mod["hidden"], BASELINE_FACTS.model.hidden),
      sparseAttentionBudgetTokens: asNumOr(
        mod["sparse_attention_budget_tokens"] ?? mod["sparseAttentionBudgetTokens"],
        BASELINE_FACTS.model.sparseAttentionBudgetTokens,
      ),
    },
    stepAnatomy:
      rawParts.length > 0
        ? rawParts.map((p) => {
            const r = asRec(p);
            return {
              part: asStr(r["part"]),
              today: asNumOr(r["today"], 0),
              floor: asNumOr(r["floor"], 0),
              lever: asStr(r["lever"]),
            };
          })
        : BASELINE_FACTS.stepAnatomy,
    limits:
      rawLimits.length > 0
        ? rawLimits.map((l) => {
            const r = asRec(l);
            return {
              what: asStr(r["what"]),
              tps: asNumOr(r["tps"], 0),
              kind: asStr(r["kind"]),
              note: asStr(r["note"]),
            };
          })
        : BASELINE_FACTS.limits,
    quantReference:
      rawQuants.length > 0
        ? rawQuants.map((q) => {
            const r = asRec(q);
            return {
              quant: asStr(r["quant"]),
              bpw: asNumOr(r["bpw"], 0),
              sizeGb: asNumOr(r["size_gb"] ?? r["sizeGb"], 0),
              kld: asNumOr(r["kld"], 0),
              top1: asNumOr(r["top1"], 0),
              acc: asNumOr(r["acc"], 0),
              expertMib: asNumOr(r["expert_mib"] ?? r["expertMib"], 0),
              roofTps: asNumOr(r["roof_tps"] ?? r["roofTps"], 0),
            };
          })
        : BASELINE_FACTS.quantReference,
  };
}


function normalizeChatTimingEntry(
  rawEntry: unknown,
  fallbackIndex: number,
  fallbackModel?: string,
  fallbackLoad?: string,
  fallbackSourceRef?: string,
): ChatTimingRun | null {
  const rec = asRec(rawEntry);
  const nested = asRec(rec["chat_timing"] ?? rec["chatTiming"]);
  const src = Object.keys(nested).length > 0 ? nested : rec;

  const readyS = asNum(src["ready_s"] ?? src["readyS"]);
  const prefillS = asNum(src["prefill_s"] ?? src["prefillS"]);
  const firstReasoningS = asNum(src["first_reasoning_s"] ?? src["firstReasoningS"]);
  const firstAnswerOrToolS = asNum(src["first_answer_or_tool_s"] ?? src["firstAnswerOrToolS"]);
  const wallS = asNum(src["wall_s"] ?? src["wallS"]);
  const decodeTps = asNum(src["decode_tps"] ?? src["decodeTps"]);
  if (
    readyS === null &&
    prefillS === null &&
    firstReasoningS === null &&
    firstAnswerOrToolS === null &&
    wallS === null &&
    decodeTps === null
  ) {
    return null;
  }

  const newPromptTokens = asNum(src["new_prompt_tokens"] ?? src["newPromptTokens"]);
  const computedPrefillTps =
    asNum(src["prefill_tps"] ?? src["prefillTps"]) ??
    (prefillS !== null && prefillS > 0 && newPromptTokens !== null && newPromptTokens > 0
      ? Math.round((newPromptTokens / prefillS) * 10) / 10
      : null);

  const n = asNumOr(rec["n"], fallbackIndex);
  const sourceRef =
    asNullStr(rec["source_ref"] ?? rec["sourceRef"] ?? src["source_ref"] ?? src["sourceRef"]) ??
    fallbackSourceRef ??
    `bench/results.jsonl#L${n + 1}`;

  return {
    n,
    model: asStr(rec["model"], fallbackModel ?? "unknown"),
    load: asStr(src["load"], fallbackLoad ?? "unknown"),
    reasoningEffort: asNullStr(src["reasoning_effort"] ?? src["reasoningEffort"]),
    readyS,
    prefillS,
    firstReasoningS,
    firstAnswerOrToolS,
    wallS,
    promptTokens: asNum(src["prompt_tokens"] ?? src["promptTokens"]),
    newPromptTokens,
    completionTokens: asNum(src["completion_tokens"] ?? src["completionTokens"]),
    decodeTps,
    prefillTps: computedPrefillTps,
    atMs: normalizeEpochMs(src["at_ms"] ?? src["atMs"] ?? src["at"]),
    sourceRef,
  };
}

function msOrSecToMs(msVal: unknown, secVal: unknown): number | null {
  const ms = asNum(msVal);
  if (ms !== null) return ms;
  const sec = asNum(secVal);
  return sec !== null ? Math.round(sec * 1000) : null;
}

function normalizeRetryChainSummary(raw: unknown, fallbackTsMs: number): RetryChainSummary | null {
  const r = asRec(raw);
  if (Object.keys(r).length === 0) return null;
  const retryCount = asNum(r["retry_count"] ?? r["retryCount"]);
  const retryWaitMs = msOrSecToMs(r["retry_wait_ms"] ?? r["retryWaitMs"], r["retry_wait_s"] ?? r["retryWaitS"]);
  if (retryCount === null && retryWaitMs === null) return null;
  const rawStatuses = asArr(r["statuses"] ?? r["outcomes"] ?? r["http_statuses"])
    .map((s) => asStr(s))
    .filter(Boolean);
  return {
    tsMs: normalizeEpochMs(r["ts_ms"] ?? r["tsMs"] ?? r["at_ms"] ?? r["at"]) ?? fallbackTsMs,
    modelId: asStr(r["model_id"] ?? r["modelId"] ?? r["model"], "qwen4-jonslatest"),
    retryCount: Math.max(0, Math.round(retryCount ?? 0)),
    retryWaitMs: Math.max(0, Math.round(retryWaitMs ?? 0)),
    engineTtftMs: msOrSecToMs(
      r["engine_ttft_ms"] ?? r["engineTtftMs"] ?? r["first_reasoning_ms"] ?? r["firstReasoningMs"],
      r["first_reasoning_s"] ?? r["firstReasoningS"],
    ),
    userPerceivedTtftMs: msOrSecToMs(
      r["user_perceived_ttft_ms"] ??
        r["userPerceivedTtftMs"] ??
        r["user_perceived_first_reasoning_ms"] ??
        r["userPerceivedFirstReasoningMs"],
      r["user_perceived_first_reasoning_s"] ?? r["userPerceivedFirstReasoningS"],
    ),
    engineWallMs: msOrSecToMs(
      r["engine_wall_ms"] ?? r["engineWallMs"] ?? r["wall_ms"] ?? r["wallMs"],
      r["wall_s"] ?? r["wallS"],
    ),
    userPerceivedWallMs: msOrSecToMs(
      r["user_perceived_wall_ms"] ?? r["userPerceivedWallMs"],
      r["user_perceived_wall_s"] ?? r["userPerceivedWallS"],
    ),
    lastError: asNullStr(r["last_error"] ?? r["lastError"] ?? r["error"]),
    statuses: rawStatuses,
  };
}

function normalizeConcurrencyState(
  raw: unknown,
  inFlight: readonly InFlightInference[],
  fallbackTsMs: number,
): ConcurrencyState | null {
  const r = asRec(raw);
  if (Object.keys(r).length === 0) return null;

  const slots: ConcurrencySlot[] = asArr(r["slots"]).map((item, idx) => {
    const s = asRec(item);
    const elapsedMs = asNum(s["elapsed_ms"] ?? s["elapsedMs"]);
    const elapsedS =
      asNum(s["elapsed_s"] ?? s["elapsedS"]) ??
      (elapsedMs !== null ? Math.round((elapsedMs / 1000) * 10) / 10 : null);
    const modelId = asNullStr(s["model_id"] ?? s["modelId"] ?? s["model"]);
    const requestId = asNullStr(s["request_id"] ?? s["requestId"] ?? s["id"]);
    return {
      slotId: Math.max(0, Math.round(asNumOr(s["slot_id"] ?? s["slotId"], idx))),
      state: asStr(s["state"], "idle"),
      phase: asNullStr(s["phase"]),
      ...(modelId !== null ? { modelId } : {}),
      ...(requestId !== null ? { requestId } : {}),
      promptTokens: asNum(s["prompt_tokens"] ?? s["promptTokens"]),
      cachedTokens: asNum(s["cached_tokens"] ?? s["cachedTokens"]),
      genTokens: asNum(s["gen_tokens"] ?? s["genTokens"] ?? s["completion_tokens"]),
      decodeTps: asNum(s["decode_tps"] ?? s["decodeTps"]),
      elapsedS,
    };
  });

  const activeSlotsFromArray = slots.filter((s) => s.state !== "idle" && s.state !== "parked" && s.state !== "empty").length;
  const activeChats = Math.max(
    0,
    Math.round(asNumOr(r["active_chats"] ?? r["activeChats"], Math.max(inFlight.length, activeSlotsFromArray))),
  );
  const maxBatchSlots = Math.max(
    1,
    Math.round(asNumOr(r["max_batch_slots"] ?? r["maxBatchSlots"], Math.max(2, activeChats, slots.length))),
  );
  const queuedChats = Math.max(0, Math.round(asNumOr(r["queued_chats"] ?? r["queuedChats"], 0)));
  const parkedConversations = Math.max(
    0,
    Math.round(asNumOr(r["parked_conversations"] ?? r["parkedConversations"], 0)),
  );
  const parkedTokens = Math.max(0, Math.round(asNumOr(r["parked_tokens"] ?? r["parkedTokens"], 0)));
  const parkedMib = Math.max(0, asNumOr(r["parked_mib"] ?? r["parkedMib"], 0));
  const recent503Count15m = Math.max(
    0,
    Math.round(asNumOr(r["recent_503_count_15m"] ?? r["recent503Count15m"], 0)),
  );
  const lastRetryChain = normalizeRetryChainSummary(
    r["last_retry_chain"] ?? r["lastRetryChain"],
    fallbackTsMs,
  );

  return {
    activeChats,
    maxBatchSlots,
    queuedChats,
    parkedConversations,
    parkedTokens,
    parkedMib,
    slots,
    recent503Count15m,
    lastRetryChain,
  };
}

export function resolveConcurrencyView(
  pc: Pick<PcTelemetry, "inFlight" | "concurrency">,
): ConcurrencyState {
  const inFlight = pc.inFlight ?? [];
  if (pc.concurrency) {
    return {
      ...pc.concurrency,
      activeChats: Math.max(pc.concurrency.activeChats, inFlight.length),
      maxBatchSlots: Math.max(pc.concurrency.maxBatchSlots, inFlight.length, 2),
    };
  }
  const activeChats = inFlight.length;
  const maxBatchSlots = Math.max(2, activeChats);
  return {
    activeChats,
    maxBatchSlots,
    queuedChats: 0,
    parkedConversations: 0,
    parkedTokens: 0,
    parkedMib: 0,
    slots: inFlight.map((req, idx) => ({
      slotId: req.slotId ?? idx,
      state: "active",
      phase: req.phase,
      modelId: req.modelId,
      requestId: req.requestId,
      promptTokens: req.promptTokens,
      cachedTokens: req.cachedTokens ?? null,
      genTokens: req.genTokens,
      decodeTps: req.decodeTps,
      elapsedS: Math.round((req.elapsedMs / 1000) * 10) / 10,
    })),
    recent503Count15m: 0,
    lastRetryChain: null,
  };
}

export function formatConcurrencyHeadline(
  concurrency: ConcurrencyState,
  vramUsedMib: number | null,
  hasRunningEngine = false,
): string {
  const { activeChats, maxBatchSlots, queuedChats, parkedConversations, parkedTokens, parkedMib } = concurrency;
  const parkedDetail =
    parkedConversations > 0
      ? ` · ${parkedConversations} parked in RAM (${
          parkedTokens > 0 ? `${formatCompactTokens(parkedTokens)} tok` : `${Math.round(parkedMib)} MiB`
        }${parkedTokens > 0 && parkedMib > 0 ? `, ${Math.round(parkedMib)} MiB` : ""})`
      : "";

  if (queuedChats > 0) {
    return `Scaling: ${activeChats} / ${maxBatchSlots} active + ${queuedChats} queued${parkedDetail}`;
  }
  if (activeChats > 0) {
    return `${activeChats} / ${maxBatchSlots} active slot${activeChats === 1 ? "" : "s"}${parkedDetail}`;
  }
  if (parkedConversations > 0) {
    return `Idle · ready for ${maxBatchSlots}+ chats${parkedDetail}`;
  }
  const standbyVram =
    !hasRunningEngine && (vramUsedMib === null || vramUsedMib < 1500)
      ? "0 MiB engine VRAM standby"
      : vramUsedMib !== null
        ? `${Math.round(vramUsedMib).toLocaleString("en-US")} MiB VRAM warm`
        : "0 MiB VRAM standby";
  return `Idle · ready for ${maxBatchSlots}+ concurrent chats (${standbyVram})`;
}

export function normalizeRawGatewayStatus(
  raw: Record<string, unknown>,
  opts: {
    source: "live-gateway" | "d1-snapshot" | "baseline";
    receivedAtMs?: number;
    gatewayReachable?: boolean;
    stateMdText?: string;
    gitOverride?: {
      repo: string;
      branches: Array<{ name: string; date: string; subject: string; head: boolean }>;
      commits: GitCommit[];
      dirtyFiles: string[];
      dirtyCount: number;
    };
  },
): TelemetrySnapshot {
  const pcRaw = asRec(raw["pc"]);
  const gpuArr = asArr(pcRaw["gpu"]);
  const ramRaw = asRec(pcRaw["ram"]);
  const colabRaw = asRec(raw["colab"]);
  const vpsRaw = asRec(raw["vps"]);
  const projRaw = asRec(raw["project"]);
  const workbenchRaw = asRec(raw["workbench"]);
  const updatedRaw = asRec(raw["updated"]);
  const updatedTsRaw = asRec(raw["updated_ts"] ?? raw["updatedTs"]);

  const updated: Record<string, string> = {};
  for (const [k, v] of Object.entries(updatedRaw)) {
    if (typeof v === "string") updated[k] = v;
  }

  const updatedTs: Record<string, number> = {};
  for (const [k, v] of Object.entries(updatedTsRaw)) {
    const ms = normalizeEpochMs(v);
    if (ms !== null) updatedTs[k] = ms;
  }

  const extractedChatTimings: ChatTimingRun[] = [];
  const runs: BenchmarkRun[] = [];
  for (const [idx, item] of asArr(pcRaw["runs"]).entries()) {
    const r = asRec(item);
    if (typeof r["chat_timing"] === "object" && r["chat_timing"] !== null) {
      const ct = normalizeChatTimingEntry(r, idx);
      if (ct) extractedChatTimings.push(ct);
      continue;
    }
    const evalRec = asRec(r["eval"]);
    const prefillDiag = asRec(r["prefill_diagnostic"] ?? r["prefillDiagnostic"]);
    const n = asNumOr(r["n"], idx);
    runs.push({
      n,
      label: asStr(r["label"], `run-${idx}`),
      model: asNullStr(r["model"]),
      tps: asNum(r["tps"] ?? evalRec["avg_decode_tps"]),
      code: asNum(r["code"]),
      prose: asNum(r["prose"]),
      edit: asNum(r["edit"]),
      prefill: asNum(r["prefill"] ?? evalRec["avg_prefill_tps"]),
      accept: asNum(r["accept"] ?? evalRec["draft_accept_rate"]),
      loadS: asNum(r["load_s"] ?? r["loadS"]),
      vram: asNum(r["vram"]),
      ctx: asNum(r["ctx"]),
      kv: asNullStr(r["kv"]),
      spec: asNullStr(r["spec"]),
      bin: asNullStr(r["bin"]),
      ts: asNullStr(r["ts"]),
      prefillMs: asNum(r["prefill_ms"] ?? r["prefillMs"] ?? prefillDiag["prefill_ms"]),
      firstAnswerS: asNum(r["first_answer_s"] ?? r["firstAnswerS"] ?? prefillDiag["first_answer_s"]),
      sourceRef: asNullStr(r["source_ref"] ?? r["sourceRef"]) ?? `bench/results.jsonl#L${n + 1}`,
    });
  }

  const rawChatTimingsArr = asArr(pcRaw["chat_timings"] ?? pcRaw["chatTimings"]);
  const chatTimings: ChatTimingRun[] = [];
  if (rawChatTimingsArr.length > 0) {
    for (const [idx, entry] of rawChatTimingsArr.entries()) {
      const parsed = normalizeChatTimingEntry(entry, idx);
      if (parsed) chatTimings.push(parsed);
    }
  } else if (extractedChatTimings.length > 0) {
    chatTimings.push(...extractedChatTimings);
  } else {
    const wbChatTimings = asRec(workbenchRaw["chat_timings"] ?? workbenchRaw["chatTimings"]);
    let fallbackIdx = 0;
    for (const [modelName, modesVal] of Object.entries(wbChatTimings)) {
      const modes = asRec(modesVal);
      for (const [loadKind, entry] of Object.entries(modes)) {
        const parsed = normalizeChatTimingEntry(
          entry,
          fallbackIdx++,
          modelName,
          loadKind,
          `workbench.chat_timings.${modelName}.${loadKind}`,
        );
        if (parsed) chatTimings.push(parsed);
      }
    }
  }
  chatTimings.sort((a, b) => (a.atMs ?? a.n) - (b.atMs ?? b.n));

  const procs: ProcEntry[] = asArr(pcRaw["procs"]).map((p) => {
    const r = asRec(p);
    return {
      name: asStr(r["name"]),
      cmd: asStr(r["cmd"]),
      ageS: asNumOr(r["age_s"] ?? r["ageS"], 0),
      ramMb: asNumOr(r["ram_mb"] ?? r["ramMb"], 0),
    };
  });

  const latestLogRaw = pcRaw["latest_log"] ?? pcRaw["latestLog"];
  const latestLog =
    typeof latestLogRaw === "object" && latestLogRaw !== null
      ? {
          name: asStr(asRec(latestLogRaw)["name"]),
          ageS: asNumOr(asRec(latestLogRaw)["age_s"] ?? asRec(latestLogRaw)["ageS"], 0),
          lines: asArr(asRec(latestLogRaw)["lines"]).map((l) => asStr(l)),
        }
      : null;

  const balance = asNum(colabRaw["balance"]);
  const rate = asNum(colabRaw["rate"]);
  const hoursLeft =
    asNum(colabRaw["hours_left"] ?? colabRaw["hoursLeft"]) ??
    (balance !== null && rate !== null && rate > 0 ? Math.round((balance / rate) * 10) / 10 : null);

  const colabActiveJob = asRec(colabRaw["active_job"] ?? colabRaw["activeJob"]);
  const colabGlobalJobName = asNullStr(
    colabActiveJob["job_name"] ??
      colabActiveJob["name"] ??
      colabActiveJob["stage"] ??
      colabRaw["gptq_pass"] ??
      colabRaw["active_job_name"],
  );

  // Colab sessions: support both detailed objects and legacy [name, hw] pairs
  const rawSessionDetails = asArr(colabRaw["session_details"] ?? colabRaw["sessionDetails"]);
  const rawSessionPairs = asArr(colabRaw["sessions"]);
  const rateIsBurning = rate !== null && rate > 0;
  const sessions: ColabSession[] =
    rawSessionDetails.length > 0
      ? rawSessionDetails.map((s) => {
          const r = asRec(s);
          const aj = asRec(r["active_job"] ?? r["activeJob"]);
          const probeStatus = asStr(
            r["probe_status"] ?? r["probeStatus"] ?? r["status"] ?? r["state"],
          )
            .trim()
            .toLowerCase();
          const explicitlyActive =
            probeStatus === "active" ||
            probeStatus === "running" ||
            probeStatus === "online" ||
            probeStatus === "busy";
          const explicitlyStopped =
            probeStatus === "stopped" ||
            probeStatus === "dead" ||
            probeStatus === "terminated" ||
            probeStatus === "offline";
          const activeJob =
            asNullStr(
              aj["job_name"] ??
                aj["name"] ??
                aj["stage"] ??
                r["active_job_name"] ??
                r["stage"] ??
                r["activeJob"],
            ) ?? (explicitlyActive || (rateIsBurning && !explicitlyStopped) ? colabGlobalJobName : null);
          const alive =
            r["alive"] === true ||
            r["ok"] === true ||
            explicitlyActive ||
            Boolean(activeJob) ||
            (rateIsBurning && !explicitlyStopped);
          const jobStage = asNullStr(aj["stage"] ?? r["jobStage"] ?? r["job_stage"] ?? r["stage"]);
          const progressText = asNullStr(aj["progress"] ?? r["progressText"] ?? r["progress_text"] ?? r["progress"]);
          const updatedAt = asNullStr(aj["updated_at"] ?? aj["updatedAt"] ?? r["updatedAt"] ?? r["updated_at"]);
          return {
            name: asStr(r["session"] ?? r["name"]),
            hardware: asStr(r["hardware"], "GPU"),
            alive,
            activeJob,
            logTail: asArr(r["log_tail"] ?? r["logTail"]).map((l) => asStr(l)),
            ...(jobStage !== null ? { jobStage } : {}),
            ...(progressText !== null ? { progressText } : {}),
            ...(updatedAt !== null ? { updatedAt } : {}),
          };
        })
      : rawSessionPairs.map((pair) => {
          if (Array.isArray(pair)) {
            return {
              name: asStr(pair[0]),
              hardware: asStr(pair[1], "GPU"),
              alive: true,
              activeJob: colabGlobalJobName,
              logTail: [],
            };
          }
          const r = asRec(pair);
          const probeStatus = asStr(
            r["probe_status"] ?? r["probeStatus"] ?? r["status"] ?? r["state"],
          )
            .trim()
            .toLowerCase();
          const explicitlyStopped =
            probeStatus === "stopped" ||
            probeStatus === "dead" ||
            probeStatus === "terminated" ||
            probeStatus === "offline";
          const activeJob =
            asNullStr(r["activeJob"] ?? r["active_job_name"] ?? r["stage"]) ??
            (!explicitlyStopped && rateIsBurning ? colabGlobalJobName : null);
          const alive =
            r["alive"] === true ||
            r["ok"] === true ||
            probeStatus === "active" ||
            probeStatus === "running" ||
            Boolean(activeJob) ||
            (!explicitlyStopped && (rateIsBurning || r["alive"] === undefined));
          const jobStage = asNullStr(r["jobStage"] ?? r["job_stage"] ?? r["stage"]);
          const progressText = asNullStr(r["progressText"] ?? r["progress_text"] ?? r["progress"]);
          const updatedAt = asNullStr(r["updatedAt"] ?? r["updated_at"]);
          return {
            name: asStr(r["name"] ?? r["session"]),
            hardware: asStr(r["hardware"], "GPU"),
            alive,
            activeJob,
            logTail: asArr(r["log_tail"] ?? r["logTail"]).map((l) => asStr(l)),
            ...(jobStage !== null ? { jobStage } : {}),
            ...(progressText !== null ? { progressText } : {}),
            ...(updatedAt !== null ? { updatedAt } : {}),
          };
        });

  const cuHistory = asArr(colabRaw["cu_history"] ?? colabRaw["cuHistory"])
    .map((pt) => {
      const r = asRec(pt);
      const t = asNum(r["t"]);
      const b = asNum(r["balance"]);
      if (t === null || b === null) return null;
      return { t, balance: b, rate: asNum(r["rate"]) };
    })
    .filter((x): x is { t: number; balance: number; rate: number | null } => x !== null);

  // VPS loadavg: support both float[] and legacy ["15.13 11.30 8.40", "47 10"]
  let loadavg: number[] = asArr(vpsRaw["loadavg"])
    .map((x) => asNum(x))
    .filter((x): x is number => x !== null);
  let ramTotalGb = asNum(vpsRaw["ram_total_gb"] ?? vpsRaw["ramTotalGb"]);
  let ramAvailGb = asNum(vpsRaw["ram_avail_gb"] ?? vpsRaw["ramAvailGb"]);
  const legacyLoad = asArr(vpsRaw["load"]);
  if (loadavg.length === 0 && typeof legacyLoad[0] === "string") {
    loadavg = legacyLoad[0]
      .trim()
      .split(/\s+/)
      .map((s) => Number(s))
      .filter((n) => Number.isFinite(n));
  }
  if (ramTotalGb === null && typeof legacyLoad[1] === "string") {
    const parts = legacyLoad[1].trim().split(/\s+/).map((s) => Number(s));
    if (parts[0] !== undefined && Number.isFinite(parts[0])) ramTotalGb = parts[0];
    if (parts[1] !== undefined && Number.isFinite(parts[1])) ramAvailGb = parts[1];
  }

  const vpsProcesses: Array<typeof VpsProcessSchema.Type> = asArr(vpsRaw["processes"]).map((p) => {
    const r = asRec(p);
    return {
      pid: asStr(r["pid"]),
      cpu: asStr(r["cpu"]),
      mem: asStr(r["mem"]),
      etime: asStr(r["etime"]),
      cmd: asStr(r["cmd"]),
    };
  });

  const vpsActiveJob = asRec(vpsRaw["active_job"] ?? vpsRaw["activeJob"]);
  const vpsLogTail = asArr(vpsRaw["newest_log_tail"] ?? vpsRaw["log"]).map((l) => asStr(l));
  const vpsReachable =
    typeof vpsRaw["reachable"] === "boolean"
      ? vpsRaw["reachable"]
      : vpsRaw["error"] === null || vpsRaw["error"] === undefined;

  const checkpoints: Checkpoint[] = asArr(projRaw["checkpoints"]).map((c) => {
    const r = asRec(c);
    return {
      id: asStr(r["id"]),
      name: asStr(r["name"]),
      quant: asStr(r["quant"]),
      backend: asStr(r["backend"], "llama.cpp"),
      context: asNum(r["context"]),
      // "best" and "flagship" are the pre-2026-12-05 names still in older stored snapshots
      latest: Boolean(r["latest"] ?? r["best"]),
      installed: Boolean(r["installed"]),
    };
  });

  const evals = asArr(projRaw["evals"]).map((e) => {
    const r = asRec(e);
    const sumRaw = asRec(r["summary"]);
    const summary: Record<string, string | number> = {};
    for (const [k, v] of Object.entries(sumRaw)) {
      if (typeof v === "string" || typeof v === "number") summary[k] = v;
    }
    return { label: asStr(r["label"]), summary };
  });

  const projCommits: GitCommit[] =
    opts.gitOverride?.commits ??
    asArr(projRaw["commits"]).map((c) => {
      const r = asRec(c);
      return {
        sha: asStr(r["sha"]),
        date: asStr(r["date"]),
        author: asStr(r["author"]),
        subject: asStr(r["subject"]),
      };
    });

  const projBranches =
    opts.gitOverride?.branches ??
    asArr(projRaw["branches"]).map((b) => {
      const r = asRec(b);
      return {
        name: asStr(r["name"]),
        date: asStr(r["date"]),
        subject: asStr(r["subject"]),
        head: r["head"] === "*" || r["head"] === true,
      };
    });

  const dirtyFiles = opts.gitOverride?.dirtyFiles ?? asArr(projRaw["dirty_files"]).map((f) => asStr(f));
  const dirtyCount = opts.gitOverride?.dirtyCount ?? asNumOr(projRaw["dirty_count"], dirtyFiles.length);

  const rawInFlight = asArr(workbenchRaw["in_flight"] ?? workbenchRaw["inFlight"] ?? pcRaw["in_flight"] ?? pcRaw["inFlight"]);
  const inFlight: InFlightInference[] = rawInFlight
    .map<InFlightInference | null>((item, idx) => {
      const r = asRec(item);
      const modelId = asStr(r["model_id"] ?? r["modelId"] ?? r["model"]);
      if (!modelId) return null;
      const slotId = asNum(r["slot_id"] ?? r["slotId"]);
      const cachedTokens = asNum(r["cached_tokens"] ?? r["cachedTokens"]);
      return {
        requestId: asStr(r["request_id"] ?? r["requestId"] ?? r["id"], `req-${idx}`),
        modelId,
        path: asStr(r["path"], "/v1/chat/completions"),
        phase: asStr(r["phase"], "generating"),
        loadKind: asNullStr(r["load_kind"] ?? r["loadKind"]),
        startedAtMs: normalizeEpochMs(r["started_at_ms"] ?? r["startedAtMs"]) ?? (opts.receivedAtMs ?? Date.now()),
        elapsedMs: asNumOr(r["elapsed_ms"] ?? r["elapsedMs"], (asNum(r["elapsed_s"] ?? r["elapsedS"]) ?? 0) * 1000),
        promptTokens: asNum(r["prompt_tokens"] ?? r["promptTokens"]),
        genTokens: asNum(r["gen_tokens"] ?? r["genTokens"] ?? r["completion_tokens"]),
        decodeTps: asNum(r["decode_tps"] ?? r["decodeTps"]),
        prefillTps: asNum(r["prefill_tps"] ?? r["prefillTps"]),
        ...(slotId !== null ? { slotId } : {}),
        ...(cachedTokens !== null ? { cachedTokens } : {}),
      };
    })
    .filter((x): x is InFlightInference => x !== null);

  const rawLastInf = asRec(workbenchRaw["last_inference"] ?? workbenchRaw["lastInference"] ?? pcRaw["last_inference"] ?? pcRaw["lastInference"]);
  const lastInfRetryCount = asNum(rawLastInf["retry_count"] ?? rawLastInf["retryCount"]);
  const lastInfRetryWaitMs = asNum(rawLastInf["retry_wait_ms"] ?? rawLastInf["retryWaitMs"]);
  const lastInfUserTtftMs = asNum(
    rawLastInf["user_perceived_first_reasoning_ms"] ?? rawLastInf["userPerceivedFirstReasoningMs"],
  );
  const lastInfUserWallMs = asNum(rawLastInf["user_perceived_wall_ms"] ?? rawLastInf["userPerceivedWallMs"]);
  const lastInference: InferenceEvent | null =
    Object.keys(rawLastInf).length > 0 && asNullStr(rawLastInf["model_id"] ?? rawLastInf["modelId"] ?? rawLastInf["model"])
      ? {
          id: asStr(rawLastInf["id"], `live-${normalizeEpochMs(rawLastInf["ts_ms"] ?? rawLastInf["tsMs"]) ?? Date.now()}`),
          tsMs: normalizeEpochMs(rawLastInf["ts_ms"] ?? rawLastInf["tsMs"] ?? rawLastInf["at"]) ?? (opts.receivedAtMs ?? Date.now()),
          modelId: asStr(rawLastInf["model_id"] ?? rawLastInf["modelId"] ?? rawLastInf["model"], "qwen4-jonslatest"),
          source: asStr(rawLastInf["source"], "gateway"),
          status: asStr(rawLastInf["status"], "completed"),
          promptTokens: asNum(rawLastInf["prompt_tokens"] ?? rawLastInf["promptTokens"]),
          genTokens: asNum(rawLastInf["gen_tokens"] ?? rawLastInf["genTokens"] ?? rawLastInf["completion_tokens"]),
          loadMs: asNum(rawLastInf["load_ms"] ?? rawLastInf["loadMs"]),
          prefillMs: asNum(rawLastInf["prefill_ms"] ?? rawLastInf["prefillMs"]),
          firstReasoningMs: asNum(rawLastInf["first_reasoning_ms"] ?? rawLastInf["firstReasoningMs"]),
          firstToolMs: asNum(rawLastInf["first_tool_ms"] ?? rawLastInf["firstToolMs"]),
          decodeMs: asNum(rawLastInf["decode_ms"] ?? rawLastInf["decodeMs"]),
          decodeTps: asNum(rawLastInf["decode_tps"] ?? rawLastInf["decodeTps"]),
          prefillTps: asNum(rawLastInf["prefill_tps"] ?? rawLastInf["prefillTps"]),
          mtpAccepted: asNum(rawLastInf["mtp_accepted"] ?? rawLastInf["mtpAccepted"]),
          mtpDrafted: asNum(rawLastInf["mtp_drafted"] ?? rawLastInf["mtpDrafted"]),
          wallMs: asNum(rawLastInf["wall_ms"] ?? rawLastInf["wallMs"]),
          error: asNullStr(rawLastInf["error"]),
          ...(lastInfRetryCount !== null ? { retryCount: lastInfRetryCount } : {}),
          ...(lastInfRetryWaitMs !== null ? { retryWaitMs: lastInfRetryWaitMs } : {}),
          ...(lastInfUserTtftMs !== null ? { userPerceivedFirstReasoningMs: lastInfUserTtftMs } : {}),
          ...(lastInfUserWallMs !== null ? { userPerceivedWallMs: lastInfUserWallMs } : {}),
        }
      : null;

  const concurrency = normalizeConcurrencyState(
    workbenchRaw["concurrency"] ?? pcRaw["concurrency"],
    inFlight,
    opts.receivedAtMs ?? Date.now(),
  );

  const liveState = normalizeLiveState(raw["live_state"] ?? projRaw["live_state"], opts.stateMdText);

  return {
    meta: {
      source: opts.source,
      seq: asNumOr(raw["seq"], 0),
      receivedAtMs: opts.receivedAtMs ?? Date.now(),
      updated,
      updatedTs,
      gatewayReachable: opts.gatewayReachable ?? true,
    },
    liveState,
    pc: {
      gpu: {
        utilPct: asNum(gpuArr[0]),
        vramUsedMib: asNum(gpuArr[1]),
        vramTotalMib: asNum(gpuArr[2]),
        tempC: asNum(gpuArr[3]),
        powerW: asNum(gpuArr[4]),
        clockMhz: asNum(gpuArr[5]),
        fanPct: asNum(gpuArr[6]),
      },
      ram:
        asNum(ramRaw["total_gb"] ?? ramRaw["totalGb"]) !== null
          ? {
              usedGb: asNumOr(ramRaw["used_gb"] ?? ramRaw["usedGb"], 0),
              totalGb: asNumOr(ramRaw["total_gb"] ?? ramRaw["totalGb"], 64),
              pct: asNumOr(ramRaw["pct"], 0),
            }
          : null,
      procs,
      games: asArr(pcRaw["games"]).map((g) => asStr(g)),
      runs,
      chatTimings,
      inFlight,
      lastInference,
      ...(concurrency !== null ? { concurrency } : {}),
      kld: normalizeKld(pcRaw["kld"]),
      latestLog,
      recentLogs: asArr(pcRaw["recent_logs"] ?? pcRaw["recentLogs"]).map((l) => {
        const r = asRec(l);
        return {
          name: asStr(r["name"]),
          kb: asNumOr(r["kb"], 0),
          ageS: asNumOr(r["age_s"] ?? r["ageS"], 0),
        };
      }),
      error: asNullStr(pcRaw["error"]),
    },
    colab: {
      balance,
      rate,
      hoursLeft,
      sessions,
      activeJobName: colabGlobalJobName,
      logName: asNullStr(colabRaw["log_name"]),
      logTail: asArr(colabRaw["log_tail"]).map((l) => asStr(l)),
      cuHistory,
      kld: normalizeKld(colabRaw["kld"]),
      error: asNullStr(colabRaw["error"]),
    },
    vps: {
      reachable: vpsReachable,
      activeJobName: asNullStr(vpsActiveJob["job_name"] ?? vpsActiveJob["name"]),
      step: asStr(vpsRaw["step"]),
      diskFreeGb: asNum(vpsRaw["disk_free_gb"] ?? vpsRaw["diskFreeGb"]),
      diskTotalGb: asNum(vpsRaw["disk_total_gb"] ?? vpsRaw["diskTotalGb"]),
      modelsGb: asNum(vpsRaw["models_gb"] ?? vpsRaw["modelsGb"]),
      ramTotalGb,
      ramAvailGb,
      loadavg,
      processes: vpsProcesses,
      logTail: vpsLogTail,
      results: normalizeKld(vpsRaw["results"]),
      error: asNullStr(vpsRaw["error"]),
    },
    project: {
      facts: normalizeFacts(projRaw["facts"]),
      checkpoints,
      evals,
      repo: opts.gitOverride?.repo ?? asStr(projRaw["repo"], "research/external/PolyStrata"),
      branches: projBranches,
      commits: projCommits,
      dirtyFiles,
      dirtyCount,
    },
  };
}


export type FreshnessLevel = "fresh" | "aging" | "stale" | "unavailable";

export interface FreshnessStatus {
  level: FreshnessLevel;
  ageMs: number | null;
  label: string;
}

export function getFreshnessStatus(
  observedAtMs: number | null | undefined,
  nowMs = Date.now(),
  opts?: { agingAfterMs?: number; staleAfterMs?: number },
): FreshnessStatus {
  if (observedAtMs === null || observedAtMs === undefined || !Number.isFinite(observedAtMs)) {
    return { level: "unavailable", ageMs: null, label: "Unavailable" };
  }
  const agingAfterMs = opts?.agingAfterMs ?? 90_000;
  const staleAfterMs = opts?.staleAfterMs ?? 300_000;
  const ageMs = Math.max(0, nowMs - observedAtMs);
  if (ageMs >= staleAfterMs) {
    return { level: "stale", ageMs, label: "Stale" };
  }
  if (ageMs >= agingAfterMs) {
    return { level: "aging", ageMs, label: "Aging" };
  }
  return { level: "fresh", ageMs, label: "Fresh" };
}

export function getSnapshotFreshness(
  meta: TelemetrySnapshot["meta"],
  nowMs = Date.now(),
): FreshnessStatus {
  if (meta.source === "baseline") {
    return { level: "unavailable", ageMs: null, label: "Offline baseline" };
  }
  return getFreshnessStatus(meta.receivedAtMs, nowMs);
}


export function extractHistoryPoint(snap: TelemetrySnapshot): HistoryPoint {
  const summary = deriveMeasuredLatestSummary(snap);
  return {
    ts: snap.meta.receivedAtMs,
    gpuUtil: snap.pc.gpu.utilPct,
    gpuVramMib: snap.pc.gpu.vramUsedMib,
    gpuTempC: snap.pc.gpu.tempC,
    gpuPowerW: snap.pc.gpu.powerW,
    ramUsedGb: snap.pc.ram?.usedGb ?? null,
    colabCu: snap.colab.balance,
    colabRate: snap.colab.rate,
    vpsLoad1m: snap.vps.loadavg[0] ?? null,
    vpsDiskFreeGb: snap.vps.diskFreeGb,
    latestDecodeTps:
      summary.decodeTpsCold.kind === "measured"
        ? summary.decodeTpsCold.value
        : summary.decodeTpsBench.value,
  };
}

export function createBaselineSnapshot(nowMs = Date.now()): TelemetrySnapshot {
  return normalizeRawGatewayStatus(
    {},
    {
      source: "baseline",
      receivedAtMs: nowMs,
      gatewayReachable: false,
    },
  );
}
