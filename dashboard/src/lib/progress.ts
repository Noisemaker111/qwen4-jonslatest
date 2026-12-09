import {
  formatAgeMs,
  formatCuRate,
  formatDetroitTime,
  formatDurationS,
  formatStateTimestampDetroit,
  normalizeHostRamGib,
} from "./format.ts";
import { parseIsoOrNullMs } from "./coerce.ts";
import {
  formatColabGpuChips,
  normalizeHardwareLabel,
  resolveColabOverview,
  type ResolvedColabSession,
} from "./colab.ts";
import type {
  HistoryPoint,
  TelemetrySnapshot,
} from "./schema";

export type ProgressHostKind = "colab" | "pc" | "vps";
export type ProgressStatus = "running" | "building" | "ready" | "idle" | "done" | "error" | "offline";

export interface LiveProgressItem {
  id: string;
  host: ProgressHostKind;
  hostBadge: string;
  sessionOrArea: string;
  title: string;
  status: ProgressStatus;
  statusLabel: string;
  progressPct: number | null;
  stageLabel: string;
  liveMetric: string | null;
  etaLabel: string | null;
  detail: string;
  updatedAtMs: number | null;
  updatedLabel: string | null;
  priority: number;
}

export interface PcResourceSummary {
  gpuUtilPct: number | null;
  vramUsedGib: number | null;
  vramTotalGib: number;
  vramPct: number | null;
  tempC: number | null;
  fanPct: number | null;
  powerW: number | null;
  ramUsedGib: number | null;
  ramTotalGib: number;
  ramPct: number | null;
  gpuLockOwner: string | null;
  activeBuildLabel: string | null;
  activeChatCount: number;
  statusLabel: string;
}

export interface ColabResourceSummary {
  activeGpuCount: number;
  hardwareMix: string;
  cuBalance: number | null;
  cuRatePerHr: number | null;
  hoursLeft: number | null;
  isBurning: boolean;
}

export interface VpsResourceSummary {
  reachable: boolean;
  statusLabel: string;
  load1m: number | null;
  ramUsedGib: number | null;
  ramTotalGib: number | null;
  ramPct: number | null;
  diskFreeGb: number | null;
  diskTotalGb: number | null;
  diskUsedPct: number | null;
  activeJobSummary: string;
}

export interface LiveProgressReport {
  items: LiveProgressItem[];
  activeCount: number;
  pc: PcResourceSummary;
  colab: ColabResourceSummary;
  vps: VpsResourceSummary;
}

const NON_ACTIVE_STATE_OWNER_RE =
  /^(?:free(?:\b.*)?|idle(?:\b.*)?|done(?:\b.*)?|built(?:\b.*)?|merged(?:\b.*)?|reserved(?:\b.*)?|live(?:\b.*)?|none|unclaimed|—|-+)$/i;

const TOKEN_DISPLAY_MAP: Record<string, string> = {
  obl: "OBLITERATUS",
  obliterated: "OBLITERATUS",
  satv2: "satellitedown v2",
  satellitedown: "satellitedown",
  gptq: "GPTQ",
  kld: "KLD",
  dp: "DP",
  dflash: "DFlash",
  dflash2: "DFlash2",
  iq4: "IQ4",
  iq3: "IQ3",
  iq2: "IQ2",
  q4: "Q4",
  q6: "Q6",
  q8: "Q8",
  q6q8: "Q6/Q8",
  ple: "PLE",
  mtp: "MTP",
  bf16: "BF16",
  fp16: "FP16",
  vram: "VRAM",
  imat: "Imatrix",
  cshad256: "CSHad256",
  dp20g: "DP-20G",
  dp29g: "DP-29G",
  "97plus": "97Plus",
};

function humanizeSlug(raw: string): string {
  const cleaned = raw
    .replace(/\.(?:log|sh|py|gguf|txt|json)$/i, "")
    .replace(/^job_/i, "")
    .replace(/_(?:a100|h100|l4|t4|g4|gpu\d+)$/i, "")
    .trim();
  const parts = cleaned
    .split(/[_-]+/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0) return raw.trim() || "GPU Workload";
  return parts
    .map((tok) => {
      const low = tok.toLowerCase();
      const mapped = TOKEN_DISPLAY_MAP[low];
      if (mapped) return mapped;
      if (/^\d+g$/i.test(tok)) return tok.toUpperCase();
      if (/^[a-z]\d/i.test(tok) && tok.length <= 5) return tok.toUpperCase();
      return tok.charAt(0).toUpperCase() + tok.slice(1);
    })
    .join(" ");
}


export function humanizeColabJobTitle(
  jobName: string | null | undefined,
  hardware: string,
  sessionName: string,
  stateHint?: string | null,
): string {
  const hw = normalizeHardwareLabel(hardware);
  const raw = (jobName ?? "").trim();
  const low = raw.toLowerCase();

  if (low === "job_satv2_dp_a100" || (/satv2|satellitedown/.test(low) && /dp|gptq/.test(low))) {
    return `Colab ${hw} — satellitedown v2 Mixed-Precision GPTQ`;
  }
  if (
    low === "job_dflash2_obl_t4" ||
    low === "job_dflash2_obl_l4" ||
    low === "job_dflash2_obl" ||
    /dflash2?/.test(low)
  ) {
    return `Colab ${hw} — OBLITERATUS Multi-Word Predictor`;
  }
  if (low === "job_obl_l4_gptq" || (/obl/.test(low) && /l4/.test(low) && /gptq/.test(low))) {
    return `Colab ${hw} — OBLITERATUS IQ4 & Q6 GPTQ`;
  }
  if (low === "obl_dp_gptq_t4" || low === "job_obl_dp_gptq_t4" || (/obl/.test(low) && /dp/.test(low) && /gptq/.test(low))) {
    return `Colab ${hw} — OBLITERATUS DP-20G & DP-Q6Q8 GPTQ`;
  }
  if (low === "job_obl_h100_gptq" || (/obl/.test(low) && /h100/.test(low) && /gptq/.test(low))) {
    return `Colab ${hw} — OBLITERATUS H100 Quality GPTQ`;
  }
  if (raw) {
    return `Colab ${hw} — ${humanizeSlug(raw)}`;
  }
  if (stateHint && stateHint.trim()) {
    const cleanHint = stateHint.replace(/^LIVE\s+NVIDIA\s+\S+\s+/i, "").trim();
    if (cleanHint) {
      return `Colab ${hw} — ${cleanHint.length > 72 ? `${cleanHint.slice(0, 72)}…` : cleanHint}`;
    }
  }
  return `Colab ${hw} — GPU Workload (${sessionName})`;
}

export function extractLogHeadlineMetrics(lines: readonly string[]): string[] {
  const rev = [...lines].reverse();
  let al: string | null = null;
  let sameTopP: string | null = null;
  let meanKld: string | null = null;
  let loss: string | null = null;
  let peakVram: string | null = null;

  for (const line of rev) {
    if (!al) {
      const mAl = /\bAL\s*=\s*(\d+(?:\.\d+)?)/i.exec(line) ?? /"mean_al"\s*:\s*(\d+(?:\.\d+)?)/i.exec(line);
      if (mAl?.[1]) al = `AL=${Number(mAl[1]).toFixed(2)}`;
    }
    if (!sameTopP) {
      const mTop = /Same\s+top[- ]?p\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:(?:±|\+\/-)\s*\d+(?:\.\d+)?\s*)?%/i.exec(line);
      if (mTop?.[1]) sameTopP = `Same top-p: ${Number(mTop[1]).toFixed(2)}%`;
    }
    if (!meanKld) {
      const mKld =
        /Mean\s+KLD\s*[:=]\s*(\d+(?:\.\d+)?)/i.exec(line) ??
        /\bKLD\s*[:=]\s*(\d+\.\d{3,5})\b/i.exec(line);
      if (mKld?.[1]) meanKld = `Mean KLD: ${Number(mKld[1]).toFixed(4)}`;
    }
    if (!loss) {
      const mLoss = /\bloss\s*=\s*(\d+(?:\.\d+)?)/i.exec(line);
      if (mLoss?.[1]) loss = `loss=${Number(mLoss[1]).toFixed(2)}`;
    }
    if (!peakVram) {
      const mVram = /\bpeak_vram\s*=\s*(\d+(?:\.\d+)?)\s*GiB\b/i.exec(line);
      if (mVram?.[1]) peakVram = `peak_vram=${Number(mVram[1]).toFixed(2)} GiB`;
    }
  }

  return [al, sameTopP, meanKld, loss, peakVram].filter((x): x is string => x !== null);
}

interface ParsedSessionProgress {
  status: ProgressStatus;
  statusLabel: string;
  progressPct: number | null;
  stageLabel: string;
  stepSummary: string | null;
  etaLabel: string | null;
  detail: string;
}

function formatEtaRemaining(seconds: number): string | null {
  if (!Number.isFinite(seconds) || seconds <= 5) return null;
  const rounded = Math.round(seconds);
  if (rounded < 60) return `~${rounded}s left`;
  return `~${formatDurationS(rounded)} left`;
}

function mapPipelineStage(
  stageRaw: string | null,
  isDflash: boolean,
  logLines: readonly string[],
): { pct: number; stageLabel: string; statusLabel: string; detail: string } | null {
  const s = (stageRaw ?? "").trim().toLowerCase();
  const rev = [...logLines].reverse();

  const matchKey = (needle: string): boolean => s.includes(needle);

  if (s === "complete" || s === "done") {
    return {
      pct: 100,
      stageLabel: "Completed and verified",
      statusLabel: "Done",
      detail: "All stages finished and output artifacts verified.",
    };
  }
  if (matchKey("finalize")) {
    return {
      pct: 96,
      stageLabel: "Writing verified output manifest",
      statusLabel: "Finishing",
      detail: "Recording checksums and final verification metadata.",
    };
  }
  if (matchKey("verify")) {
    return {
      pct: 94,
      stageLabel: "Validating PolyStrata export",
      statusLabel: "Verifying",
      detail: "Checking tensor shapes and BF16 compatibility for local inference.",
    };
  }
  if (matchKey("strip")) {
    const target = s.replace(/^strip_/, "");
    return {
      pct: 92,
      stageLabel: `Stripping shared 20.3 GB embedding shard${target ? ` (${humanizeSlug(target)})` : ""}`,
      statusLabel: "Packaging",
      detail: "Removing duplicate embedding weights so the model hardlinks locally.",
    };
  }
  if (matchKey("kld_base")) {
    return {
      pct: 45,
      stageLabel: "Measuring Q8_0 quality baseline",
      statusLabel: "Evaluating",
      detail: "Computing reference logits on the pinned 32-chunk quality corpus.",
    };
  }
  if (s.startsWith("kld_") || s === "kld") {
    const target = s.replace(/^kld_/, "");
    return {
      pct: 82,
      stageLabel: `Evaluating quality (32-chunk KLD)${target ? ` · ${humanizeSlug(target)}` : ""}`,
      statusLabel: "Evaluating",
      detail: "Comparing quantized model predictions against the Q8_0 reference.",
    };
  }
  if (s.startsWith("gptq_") || s === "gptq") {
    const target = s.replace(/^gptq_/, "");
    return {
      pct: 68,
      stageLabel: `GPU GPTQ weight polish${target ? ` · ${humanizeSlug(target)}` : ""}`,
      statusLabel: "Polishing",
      detail: "Optimizing expert quantization weights layer by layer on GPU.",
    };
  }
  if (s.startsWith("quant_") || s === "quant") {
    const target = s.replace(/^quant_/, "");
    return {
      pct: 55,
      stageLabel: `Quantizing candidate weights${target ? ` · ${humanizeSlug(target)}` : ""}`,
      statusLabel: "Quantizing",
      detail: "Building importance-weighted candidate GGUF from Q8_0 source.",
    };
  }
  if (matchKey("hessian") || matchKey("imatrix")) {
    return {
      pct: 35,
      stageLabel: "Collecting expert Hessians & importance matrix",
      statusLabel: "Calibrating",
      detail: "Measuring per-expert sensitivity across calibration batches.",
    };
  }
  if (matchKey("calib")) {
    return {
      pct: 22,
      stageLabel: "Preparing calibration dataset",
      statusLabel: "Calibrating",
      detail: "Assembling token calibration corpus for quantization.",
    };
  }
  if (matchKey("train")) {
    return {
      pct: 68,
      stageLabel: "Training multi-word predictor",
      statusLabel: "Training",
      detail: "Recalibrating draft head to match OBLITERATUS hidden states.",
    };
  }
  if (matchKey("extract")) {
    return {
      pct: 38,
      stageLabel: "Extracting OBLITERATUS hidden-state features",
      statusLabel: "Extracting",
      detail: "Streaming target model layers to build predictor training cache.",
    };
  }
  if (matchKey("setup") || matchKey("download") || matchKey("build")) {
    return {
      pct: isDflash ? 15 : 12,
      stageLabel: isDflash
        ? "Installing dependencies & downloading model weights"
        : "Building tools & downloading base weights",
      statusLabel: "Setting up",
      detail: "Compiling GPU binaries and fetching pinned model files in parallel.",
    };
  }
  if (matchKey("preflight") || matchKey("verify_inputs")) {
    return {
      pct: 5,
      stageLabel: "Preflight GPU, disk & corpus check",
      statusLabel: "Starting",
      detail: "Verifying GPU memory, free disk space, and pinned corpus checksum.",
    };
  }

  // Fallback: infer pipeline stage from bottom-to-top log cues when active_job.stage wasn't sent
  for (const line of rev) {
    if (/\b(?:writing verified manifest|finalize)\b/i.test(line)) {
      return {
        pct: 96,
        stageLabel: "Writing verified output manifest",
        statusLabel: "Finishing",
        detail: "Recording checksums and final verification metadata.",
      };
    }
    if (/stripp?ing\s+20\.3\s*GB|strip_ple/i.test(line)) {
      return {
        pct: 92,
        stageLabel: "Stripping shared 20.3 GB embedding shard",
        statusLabel: "Packaging",
        detail: "Packaging compact shard for local hardlinked PLE.",
      };
    }
    const mKldLine = /(?:\]\s*|^)KLD\s+([A-Za-z0-9_.-]+)/i.exec(line);
    if (mKldLine?.[1]) {
      const target = humanizeSlug(mKldLine[1]);
      return {
        pct: 82,
        stageLabel: `Evaluating quality (32-chunk KLD) · ${target}`,
        statusLabel: "Evaluating",
        detail: "Measuring Same top-p agreement and KLD against Q8_0 reference.",
      };
    }
    if (/\bgptq_quant\b/i.test(line) && !/Resuming verified/i.test(line)) {
      return {
        pct: 68,
        stageLabel: "Running GPU GPTQ polish",
        statusLabel: "Polishing",
        detail: "Optimizing expert quantization weights on GPU.",
      };
    }
    if (/\bllama-quantize\b|Quantizing\b/i.test(line) && !/Resuming verified/i.test(line)) {
      return {
        pct: 55,
        stageLabel: "Quantizing candidate weights",
        statusLabel: "Quantizing",
        detail: "Building candidate GGUF weights from Q8_0.",
      };
    }
    if (/\b(?:kld_base|Q8_0 KLD baseline)\b/i.test(line) && !/Resuming verified/i.test(line)) {
      return {
        pct: 45,
        stageLabel: "Measuring Q8_0 quality baseline",
        statusLabel: "Evaluating",
        detail: "Computing reference logits on the pinned 32-chunk corpus.",
      };
    }
    if (/\b(?:hessian|imatrix)\b/i.test(line) && !/Resuming verified/i.test(line)) {
      return {
        pct: 35,
        stageLabel: "Collecting expert Hessians & importance matrix",
        statusLabel: "Calibrating",
        detail: "Measuring per-expert sensitivity across calibration batches.",
      };
    }
    if (/Starting parallel pinned setup|Waiting for parallel pre-download|llama\.cpp\s+SM\d+\s+(?:ready|built)|Build \+ downloads complete|Resuming verified/i.test(line)) {
      const builtDone = /Build \+ downloads complete|Resuming verified/i.test(line);
      return {
        pct: builtDone ? 20 : 12,
        stageLabel: builtDone
          ? "Setup complete · resuming verified checkpoints"
          : "Building tools & downloading base weights",
        statusLabel: "Setting up",
        detail: builtDone
          ? "Skipped cached stages and moving to the next active step."
          : "Compiling pinned llama.cpp and pre-downloading Q8_0 weights.",
      };
    }
  }

  return null;
}

function parseColabSessionProgress(
  session: ResolvedColabSession,
  fallbackLogTail: readonly string[],
): ParsedSessionProgress {
  const lines = session.logTail.length > 0 ? session.logTail : fallbackLogTail;
  const rev = [...lines].reverse();
  const isDflash = /dflash/i.test(`${session.stage ?? ""} ${session.name} ${lines.join(" ")}`);

  if (
    session.jobStage?.toLowerCase() === "complete" ||
    rev.some((l) => /\[train\]\s*DONE\b|all\s+.*\bverified\b|recalibration\s+verified/i.test(l))
  ) {
    return {
      status: "done",
      statusLabel: "Done",
      progressPct: 100,
      stageLabel: "Completed and verified",
      stepSummary: null,
      etaLabel: null,
      detail: "All stages finished and verified.",
    };
  }

  const fatalLine = rev.find((l) => /\bFATAL:|Traceback \(most recent call last\)|CUDA out of memory|exited rc=[1-9]/i.test(l));
  if (session.jobStage?.toLowerCase() === "failed" || fatalLine) {
    return {
      status: "error",
      statusLabel: "Failed",
      progressPct: null,
      stageLabel: "Job stopped with error",
      stepSummary: null,
      etaLabel: null,
      detail: fatalLine ? fatalLine.replace(/^\[[^\]]+\]\s*/, "").slice(0, 140) : "Check fleet logs for details.",
    };
  }

  // Training epoch + step (e.g. "[train] ep 2/2 step 180/256 | loss=3.28 | 142.0s")
  for (const line of rev) {
    const mTrain = /\b(?:ep(?:och)?)\s*(\d+)\s*\/\s*(\d+)[^\n]*?\bstep\s*(\d+)\s*\/\s*(\d+)/i.exec(line);
    if (mTrain?.[1] && mTrain[2] && mTrain[3] && mTrain[4]) {
      const ep = Number(mTrain[1]);
      const totalEp = Math.max(1, Number(mTrain[2]));
      const step = Number(mTrain[3]);
      const totalStep = Math.max(1, Number(mTrain[4]));
      // Distinguish global step across all epochs (e.g. ep 2/2 step 180/256) vs per-epoch step (ep 2/2 step 40/128)
      const isPerEpochStep = totalEp > 1 && ep > 1 && step <= totalStep / totalEp;
      const fraction = isPerEpochStep
        ? ((ep - 1) + step / totalStep) / totalEp
        : step / totalStep;
      const pct = Math.min(100, Math.max(0, Math.round(fraction * 100)));
      const elapsedMatch = /\|\s*(\d+(?:\.\d+)?)s\b/.exec(line);
      let etaLabel: string | null = null;
      if (elapsedMatch?.[1] && fraction > 0.02 && fraction < 1) {
        const elapsedS = Number(elapsedMatch[1]);
        etaLabel = formatEtaRemaining((elapsedS / fraction) * (1 - fraction));
      }
      return {
        status: "running",
        statusLabel: "Training",
        progressPct: pct,
        stageLabel: `Training predictor · Epoch ${ep} of ${totalEp}`,
        stepSummary: `ep ${ep}/${totalEp} step ${step}/${totalStep}`,
        etaLabel,
        detail: `Step ${step} of ${totalStep} in epoch ${ep}/${totalEp}.`,
      };
    }

    const mEndEp = /END\s+EPOCH\s+(\d+)\s*\/\s*(\d+)/i.exec(line);
    if (mEndEp?.[1] && mEndEp[2]) {
      const ep = Number(mEndEp[1]);
      const totalEp = Math.max(1, Number(mEndEp[2]));
      const pct = Math.min(100, Math.round((ep / totalEp) * 100));
      return {
        status: "running",
        statusLabel: "Training",
        progressPct: pct,
        stageLabel: `Finished epoch ${ep} of ${totalEp}`,
        stepSummary: `epoch ${ep}/${totalEp} evaluated`,
        etaLabel: null,
        detail: `Validation checkpoint evaluated after epoch ${ep}.`,
      };
    }
  }

  // Layer progress: explicit "layer X/Y" or "layer X done (in 40 s)" or "blk.X.ffn_"
  for (const line of rev) {
    const mLayerRatio = /\blayer\s+(\d+)\s*\/\s*(\d+)\b/i.exec(line);
    if (mLayerRatio?.[1] && mLayerRatio[2]) {
      const cur = Number(mLayerRatio[1]);
      const denom = Math.max(1, Number(mLayerRatio[2]));
      const isDone = /\bdone\b/i.test(line);
      const isExtract = /extract|macro/i.test(line) || denom === 35;
      // 0-indexed max_tap=35 (layers 0..35 -> 36 layers total)
      const effectiveDone = isExtract && denom === 35 ? cur + (isDone ? 1 : 0) : cur;
      const effectiveTotal = isExtract && denom === 35 ? 36 : denom;
      const pct = Math.min(100, Math.max(0, Math.round((effectiveDone / effectiveTotal) * 100)));
      const secMatch = /\((\d+(?:\.\d+)?)s\b/.exec(line);
      const etaLabel =
        secMatch?.[1] && effectiveDone < effectiveTotal
          ? formatEtaRemaining((effectiveTotal - effectiveDone) * Number(secMatch[1]))
          : null;
      return {
        status: "running",
        statusLabel: isExtract ? "Extracting" : "Polishing",
        progressPct: pct,
        stageLabel: isExtract
          ? `Extracting hidden states · layer ${cur}/${denom}`
          : `GPU GPTQ polish · layer ${cur} of ${denom}`,
        stepSummary: `layer ${cur}/${denom}`,
        etaLabel,
        detail: isExtract
          ? `Streaming model layers to cache target representations (${cur}/${denom}).`
          : `Polishing expert quantization weights (${cur}/${denom}).`,
      };
    }

    const mLayerDone = /\blayer\s+(\d+)\s+done(?:\s+in\s+(\d+(?:\.\d+)?)\s*s)?/i.exec(line);
    if (mLayerDone?.[1]) {
      const layerIdx = Number(mLayerDone[1]);
      const doneCount = Math.min(40, layerIdx + 1);
      const pct = Math.min(100, Math.round((doneCount / 40) * 100));
      const secPerLayer = mLayerDone[2] ? Number(mLayerDone[2]) : null;
      const etaLabel =
        secPerLayer !== null && doneCount < 40
          ? formatEtaRemaining((40 - doneCount) * secPerLayer)
          : null;
      return {
        status: "running",
        statusLabel: "Polishing",
        progressPct: pct,
        stageLabel: `GPU GPTQ polish · layer ${doneCount} of 40`,
        stepSummary: `layer ${doneCount}/40${secPerLayer !== null ? ` · ${Math.round(secPerLayer)}s/layer` : ""}`,
        etaLabel,
        detail: `Completed layer ${layerIdx} of 0–39 (MoE gate, up, and down projections).`,
      };
    }

    const mBlk = /\bblk\.(\d+)\.ffn_(?:gate|up|down)_exps\b/i.exec(line);
    if (mBlk?.[1]) {
      const layerIdx = Number(mBlk[1]);
      const activeNum = Math.min(40, layerIdx + 1);
      const pct = Math.min(99, Math.max(1, Math.round(((layerIdx + 0.5) / 40) * 100)));
      return {
        status: "running",
        statusLabel: "Polishing",
        progressPct: pct,
        stageLabel: `GPU GPTQ polish · layer ${activeNum} of 40`,
        stepSummary: `layer ${activeNum}/40`,
        etaLabel: null,
        detail: `Polishing MoE experts in layer ${layerIdx} of 0–39.`,
      };
    }
  }

  // Shard sweep (e.g. "[extract] PLE layer 1 shard sweep 96/128")
  for (const line of rev) {
    const mSweep = /shard\s+sweep\s+(\d+)\s*\/\s*(\d+)/i.exec(line);
    if (mSweep?.[1] && mSweep[2]) {
      const cur = Number(mSweep[1]);
      const total = Math.max(1, Number(mSweep[2]));
      const pct = Math.min(100, Math.round((cur / total) * 100));
      return {
        status: "running",
        statusLabel: "Extracting",
        progressPct: pct,
        stageLabel: `Precomputing embedding shards (${cur}/${total})`,
        stepSummary: `shard sweep ${cur}/${total}`,
        etaLabel: null,
        detail: `Streaming safetensors shards sequentially to extract layer features.`,
      };
    }

    const mChunk = /(?:chunk|chunks)\s+(\d+)\s*\/\s*(\d+)|\[(\d+)\/(\d+)\]/i.exec(line);
    if (mChunk) {
      const cur = Number(mChunk[1] ?? mChunk[3]);
      const total = Math.max(1, Number(mChunk[2] ?? mChunk[4]));
      if (total >= 4 && cur <= total) {
        const pct = Math.min(100, Math.round((cur / total) * 100));
        return {
          status: "running",
          statusLabel: "Evaluating",
          progressPct: pct,
          stageLabel: `Evaluating quality (${cur}/${total} chunks)`,
          stepSummary: `chunk ${cur}/${total}`,
          etaLabel: null,
          detail: `Running perplexity & Same top-p quality verification.`,
        };
      }
    }

    const mStep = /\bStep\s+(\d+)\s*\/\s*(\d+)(?:\s*:\s*([^!\n]+)|(\s+complete))?/i.exec(line);
    if (mStep?.[1] && mStep[2]) {
      const cur = Number(mStep[1]);
      const total = Math.max(1, Number(mStep[2]));
      const isStepComplete = Boolean(mStep[4]) || /complete/i.test(line);
      const pct = Math.min(100, Math.round(((isStepComplete ? cur : cur - 0.5) / total) * 100));
      const desc = mStep[3]?.trim();
      return {
        status: "running",
        statusLabel: cur === 1 ? "Setting up" : "Running",
        progressPct: pct,
        stageLabel: desc ? `Step ${cur}/${total}: ${desc}` : `Step ${cur} of ${total}`,
        stepSummary: `step ${cur}/${total}`,
        etaLabel: null,
        detail: desc || `Pipeline step ${cur} of ${total}.`,
      };
    }
  }

  const stageFallback = mapPipelineStage(session.jobStage, isDflash, lines);
  if (stageFallback) {
    return {
      status: stageFallback.pct >= 100 ? "done" : "running",
      statusLabel: stageFallback.statusLabel,
      progressPct: stageFallback.pct,
      stageLabel: stageFallback.stageLabel,
      stepSummary: null,
      etaLabel: null,
      detail: stageFallback.detail,
    };
  }

  return {
    status: session.running ? "running" : "idle",
    statusLabel: session.running ? "Running" : "Idle",
    progressPct: null,
    stageLabel: session.running ? "Active GPU workload" : "Session idle",
    stepSummary: null,
    etaLabel: null,
    detail: session.progressText || (session.running ? "GPU allocated and executing job." : "Waiting for next job."),
  };
}

function formatFreshLabel(tsMs: number | null, nowMs: number, fallbackStateTime?: string | null): string | null {
  if (tsMs !== null && Number.isFinite(tsMs)) {
    return `${formatDetroitTime(tsMs)} EST · ${formatAgeMs(tsMs, nowMs)}`;
  }
  if (fallbackStateTime && fallbackStateTime.trim()) {
    return formatStateTimestampDetroit(fallbackStateTime);
  }
  return null;
}

function humanizePcLockJob(lockCmd: string): { owner: string; title: string; detail: string } {
  const ownerMatch = /owner=([^\s]+)/i.exec(lockCmd);
  const rawOwner = ownerMatch?.[1] ?? "local-job";
  const cleanOwner = rawOwner.replace(/^opus-(\d+)-?/i, "Opus $1 · ").replace(/[-_]+/g, " ").trim();

  if (/follow_ab|ab_/i.test(lockCmd)) {
    return {
      owner: cleanOwner,
      title: "Local RTX 3070 — Engine Speed A/B Benchmark",
      detail: `Comparing candidate PolyStrata engine speed against baseline (${cleanOwner}).`,
    };
  }
  if (/quality|eval|humaneval|gsm8k/i.test(lockCmd)) {
    return {
      owner: cleanOwner,
      title: "Local RTX 3070 — Quality Benchmark",
      detail: `Running coding & math accuracy checks on latest, qwen4-jonslatest (${cleanOwner}).`,
    };
  }
  if (/kld|perplexity/i.test(lockCmd)) {
    return {
      owner: cleanOwner,
      title: "Local RTX 3070 — Quality KLD Verification",
      detail: `Measuring output agreement against Q8_0 reference (${cleanOwner}).`,
    };
  }
  if (/poly_bench|bench/i.test(lockCmd)) {
    return {
      owner: cleanOwner,
      title: "Local RTX 3070 — PolyStrata Performance Probe",
      detail: `Profiling local prefill and decode throughput (${cleanOwner}).`,
    };
  }
  return {
    owner: cleanOwner,
    title: `Local RTX 3070 — Guarded GPU Task`,
    detail: `Exclusive GPU lock held by ${cleanOwner}.`,
  };
}

function formatHardwareMix(sessions: readonly ResolvedColabSession[]): string {
  return formatColabGpuChips(sessions, { alwaysPrefixCount: true, emptyLabel: "No active GPUs" });
}

function humanizeVpsStepName(step: string | null | undefined, activeJobName: string | null | undefined): string {
  const raw = (activeJobName || step || "").trim();
  if (!raw) return "CPU Quant & Quality Server";
  if (/kld/i.test(raw)) {
    const clean = humanizeSlug(raw.replace(/^kld[_-]?/i, ""));
    return `${clean} KLD Quality Eval`;
  }
  if (/quant/i.test(raw)) {
    const clean = humanizeSlug(raw.replace(/^quant[_-]?/i, ""));
    return `${clean} CPU Quantization`;
  }
  if (/strip/i.test(raw)) {
    return "PLE Shard Packaging";
  }
  return humanizeSlug(raw);
}

/**
 * Derive a deterministic, plain-English live progress board & resource summary
 * across all Colab GPUs, the Local PC, and the VPS from a telemetry snapshot.
 */
export function deriveLiveProgressItems(
  data: TelemetrySnapshot,
  opts?: { history?: readonly HistoryPoint[]; nowMs?: number },
): LiveProgressReport {
  const nowMs = opts?.nowMs ?? Date.now();
  const history = opts?.history ?? [];
  const { pc, colab, vps, liveState, meta } = data;
  const colabResolved = resolveColabOverview(colab, history, liveState);

  const pcTsMs = meta.updatedTs?.["pc"] ?? (meta.source === "baseline" ? null : meta.receivedAtMs);
  const colabTsMs = meta.updatedTs?.["colab"] ?? (colabResolved.sessions.length > 0 ? meta.receivedAtMs : null);
  const vpsTsMs = meta.updatedTs?.["vps"] ?? (meta.source === "baseline" ? null : meta.receivedAtMs);

  const items: LiveProgressItem[] = [];

  const matchedColabStateRows = new Set<string>();
  for (const session of colabResolved.sessions) {
    const hw = normalizeHardwareLabel(session.hardware);
    const stateRow = liveState.activeNow.find(
      (r) =>
        r.area.toLowerCase().includes(session.name.toLowerCase()) ||
        r.files.toLowerCase().includes(session.name.toLowerCase()) ||
        (session.stage && r.doing.toLowerCase().includes(session.stage.toLowerCase())),
    );
    if (stateRow) matchedColabStateRows.add(`${stateRow.area}|${stateRow.owner}`);

    const fallbackTail =
      session.logTail.length === 0 && colab.logName?.startsWith(`${session.name}:`)
        ? colab.logTail
        : [];
    const parsed = parseColabSessionProgress(session, fallbackTail);
    const metrics = extractLogHeadlineMetrics(session.logTail.length > 0 ? session.logTail : fallbackTail);
    const metricParts = [parsed.stepSummary, ...metrics.slice(0, 2), parsed.etaLabel].filter(
      (x): x is string => Boolean(x),
    );
    const dedupedMetrics = [...new Set(metricParts)];

    const sessionUpdatedMs = colabTsMs ?? parseIsoOrNullMs(session.updatedAt);
    items.push({
      id: `colab-${session.name}`,
      host: "colab",
      hostBadge: `Colab ${hw}`,
      sessionOrArea: session.name,
      title: humanizeColabJobTitle(session.stage, hw, session.name, stateRow?.doing),
      status: parsed.status,
      statusLabel: parsed.statusLabel,
      progressPct: parsed.progressPct,
      stageLabel: parsed.stageLabel,
      liveMetric: dedupedMetrics.length > 0 ? dedupedMetrics.join(" · ") : null,
      etaLabel: parsed.etaLabel,
      detail: parsed.detail,
      updatedAtMs: sessionUpdatedMs,
      updatedLabel: formatFreshLabel(sessionUpdatedMs, nowMs, stateRow?.updated),
      priority: parsed.status === "error" ? 5 : parsed.status === "running" ? 10 : parsed.status === "done" ? 35 : 55,
    });
  }

  // Fallback row if Colab CU is burning but individual session list hasn't arrived yet
  if (colabResolved.sessions.length === 0 && colabResolved.isBurning) {
    const stateColabRow = liveState.activeNow.find((r) => /colab/i.test(r.area) && !r.isIdle);
    const fallbackMetrics = extractLogHeadlineMetrics(colab.logTail);
    items.push({
      id: "colab-burning-fallback",
      host: "colab",
      hostBadge: "Colab GPU",
      sessionOrArea: "colab-gpu",
      title: humanizeColabJobTitle(colabResolved.activeStage, "GPU", "colab-gpu", stateColabRow?.doing),
      status: "running",
      statusLabel: "Running",
      progressPct: null,
      stageLabel: "Active GPU workload (syncing session logs)",
      liveMetric:
        [
          colabResolved.rate !== null ? formatCuRate(colabResolved.rate) : null,
          ...fallbackMetrics.slice(0, 2),
        ]
          .filter(Boolean)
          .join(" · ") || null,
      etaLabel: null,
      detail: "Compute units are actively burning; detailed per-session logs refresh every 30s.",
      updatedAtMs: colabTsMs,
      updatedLabel: formatFreshLabel(colabTsMs, nowMs, stateColabRow?.updated),
      priority: 15,
    });
  }

  const vramTotalMib = pc.gpu.vramTotalMib ?? 8192;
  const vramTotalGib = Math.round((vramTotalMib / 1024) * 10) / 10;
  const vramUsedGib = pc.gpu.vramUsedMib !== null ? Math.round((pc.gpu.vramUsedMib / 1024) * 10) / 10 : null;
  const vramPct =
    pc.gpu.vramUsedMib !== null && vramTotalMib > 0
      ? Math.min(100, Math.round((pc.gpu.vramUsedMib / vramTotalMib) * 100))
      : null;

  const normRam = normalizeHostRamGib(pc.ram);
  const lockProc = pc.procs.find((p) => p.name.toLowerCase() === "gpu-lock") ?? null;
  const buildProcs = pc.procs.filter((p) =>
    /^(?:cl\.exe|nvcc(?:\.exe)?|ninja(?:\.exe)?|cmake(?:\.exe)?)$/i.test(p.name) ||
    (/python/i.test(p.name) && /build_poly\.py/i.test(p.cmd)),
  );
  const inFlight = pc.inFlight ?? [];
  const activeChatCount = Math.max(inFlight.length, pc.concurrency?.activeChats ?? 0);

  let pcGpuLockOwner: string | null = null;
  if (lockProc) {
    const lockInfo = humanizePcLockJob(lockProc.cmd);
    pcGpuLockOwner = lockInfo.owner;
    const gpuMetrics = [
      pc.gpu.utilPct !== null ? `GPU ${Math.round(pc.gpu.utilPct)}%` : null,
      vramUsedGib !== null ? `VRAM ${vramUsedGib.toFixed(1)}/${vramTotalGib.toFixed(0)} GB` : null,
      pc.gpu.tempC !== null ? `${Math.round(pc.gpu.tempC)}°C` : null,
      lockProc.ageS > 0 ? `elapsed ${formatDurationS(lockProc.ageS)}` : null,
    ].filter((x): x is string => x !== null);

    items.push({
      id: "pc-gpu-lock",
      host: "pc",
      hostBadge: "RTX 3070 PC",
      sessionOrArea: "Local RTX 3070",
      title: lockInfo.title,
      status: "running",
      statusLabel: "Running",
      progressPct: null,
      stageLabel: `Holding exclusive GPU lock · ${lockInfo.owner}`,
      liveMetric: gpuMetrics.length > 0 ? gpuMetrics.join(" · ") : null,
      etaLabel: null,
      detail: lockInfo.detail,
      updatedAtMs: pcTsMs,
      updatedLabel: formatFreshLabel(pcTsMs, nowMs),
      priority: 12,
    });
  }

  if (activeChatCount > 0) {
    const topChat = inFlight[0];
    const tpsStr = topChat?.decodeTps ? `${topChat.decodeTps.toFixed(1)} tok/s` : null;
    items.push({
      id: "pc-live-inference",
      host: "pc",
      hostBadge: "RTX 3070 PC",
      sessionOrArea: "Live Chat",
      title: "Local RTX 3070 — Live Inference on Latest",
      status: "running",
      statusLabel: "Generating",
      progressPct: null,
      stageLabel: `${activeChatCount} active chat${activeChatCount === 1 ? "" : "s"} on PolyStrata`,
      liveMetric: [tpsStr, topChat?.phase ? `phase: ${topChat.phase}` : null].filter(Boolean).join(" · ") || null,
      etaLabel: null,
      detail: "Serving real-time streaming responses on local RTX 3070.",
      updatedAtMs: pcTsMs,
      updatedLabel: formatFreshLabel(pcTsMs, nowMs),
      priority: 8,
    });
  }

  let activeBuildLabel: string | null = null;
  if (buildProcs.length > 0) {
    activeBuildLabel = "Compiling PolyStrata C++ engine";
    let buildPct: number | null = null;
    let buildStep: string | null = null;
    if (pc.latestLog && pc.latestLog.ageS < 300) {
      for (const line of [...pc.latestLog.lines].reverse()) {
        const m = /\[(\d+)\/(\d+)\]/.exec(line);
        if (m?.[1] && m[2]) {
          const cur = Number(m[1]);
          const total = Math.max(1, Number(m[2]));
          buildPct = Math.min(100, Math.round((cur / total) * 100));
          buildStep = `build step ${cur}/${total}`;
          break;
        }
      }
    }
    items.push({
      id: "pc-engine-build",
      host: "pc",
      hostBadge: "Ryzen 9 3900X",
      sessionOrArea: "PolyStrata Build",
      title: "Local PC — Compiling PolyStrata C++ Engine",
      status: "building",
      statusLabel: "Building",
      progressPct: buildPct,
      stageLabel: buildStep ? `Compiling & linking (${buildStep})` : "Compiling CUDA & C++ engine targets",
      liveMetric: [buildStep, `${buildProcs.length} compiler proc${buildProcs.length === 1 ? "" : "s"}`]
        .filter(Boolean)
        .join(" · "),
      etaLabel: null,
      detail: "Incremental sccache C++/CUDA build running on local CPU.",
      updatedAtMs: pcTsMs,
      updatedLabel: formatFreshLabel(pcTsMs, nowMs),
      priority: 14,
    });
  }

  // Non-idle local engineering work rows from STATE.md (skip Colab/VPS rows already covered by live telemetry)
  for (const row of liveState.activeNow) {
    if (row.isIdle || NON_ACTIVE_STATE_OWNER_RE.test(row.owner.trim())) continue;
    if (matchedColabStateRows.has(`${row.area}|${row.owner}`)) continue;
    if (/^colab\b/i.test(row.area) && (colabResolved.sessions.length > 0 || colabResolved.isBurning)) continue;
    if (/^vps\b/i.test(row.area)) continue;
    if (/^dashboard\b/i.test(row.area)) continue;

    const cleanArea = row.area.replace(/\s*\([^)]*Opus[^)]*\)/i, "").trim() || row.area;
    const isColabRow = /colab/i.test(row.area);
    items.push({
      id: `state-${row.area.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`,
      host: isColabRow ? "colab" : "pc",
      hostBadge: isColabRow ? "Colab" : "Local Track",
      sessionOrArea: row.area,
      title: `${cleanArea} — Active Engineering Track`,
      status: "running",
      statusLabel: "In Progress",
      progressPct: null,
      stageLabel: row.doing || "Active development",
      liveMetric: row.owner ? `Owner: ${row.owner.replace(/^lead\s*->\s*/i, "")}` : null,
      etaLabel: null,
      detail: row.doing,
      updatedAtMs: null,
      updatedLabel: row.updated ? formatStateTimestampDetroit(row.updated) : null,
      priority: 25,
    });
  }

  // If no live PC GPU activity at all, add a crisp Ready standby row so PC is always visible
  if (!lockProc && activeChatCount === 0 && buildProcs.length === 0) {
    const gpuMetrics = [
      pc.gpu.tempC !== null ? `${Math.round(pc.gpu.tempC)}°C` : null,
      vramUsedGib !== null ? `VRAM ${vramUsedGib.toFixed(1)}/${vramTotalGib.toFixed(0)} GB` : null,
      normRam ? `RAM ${normRam.usedGib.toFixed(1)}/${normRam.totalGib.toFixed(0)} GiB` : null,
    ].filter((x): x is string => x !== null);
    items.push({
      id: "pc-standby",
      host: "pc",
      hostBadge: "RTX 3070 PC",
      sessionOrArea: "Local RTX 3070",
      title: "Local RTX 3070 — Latest Engine Ready",
      status: "ready",
      statusLabel: "Ready",
      progressPct: null,
      stageLabel: "Hot standby · ready for instant chats or benchmarks",
      liveMetric: gpuMetrics.length > 0 ? gpuMetrics.join(" · ") : null,
      etaLabel: null,
      detail: "No local GPU lock held; engine loads on demand in ~2s.",
      updatedAtMs: pcTsMs,
      updatedLabel: formatFreshLabel(pcTsMs, nowMs),
      priority: 60,
    });
  }

  const vpsLoad1 = vps.loadavg[0] ?? null;
  const vpsRamUsedGib =
    vps.ramTotalGb !== null && vps.ramAvailGb !== null
      ? Math.max(0, Math.round((vps.ramTotalGb - vps.ramAvailGb) * 10) / 10)
      : null;
  const vpsRamPct =
    vpsRamUsedGib !== null && vps.ramTotalGb !== null && vps.ramTotalGb > 0
      ? Math.min(100, Math.round((vpsRamUsedGib / vps.ramTotalGb) * 100))
      : null;
  const vpsDiskUsedPct =
    vps.diskFreeGb !== null && vps.diskTotalGb !== null && vps.diskTotalGb > 0
      ? Math.min(100, Math.round(((vps.diskTotalGb - vps.diskFreeGb) / vps.diskTotalGb) * 100))
      : null;

  const vpsIsActive =
    vps.reachable && (vps.processes.length > 0 || Boolean(vps.activeJobName) || (vpsLoad1 !== null && vpsLoad1 >= 2.0));
  const vpsMetrics = extractLogHeadlineMetrics(vps.logTail);
  const vpsMilestone = humanizeVpsStepName(vps.step, vps.activeJobName);

  let vpsProgressPct: number | null = null;
  let vpsStepSummary: string | null = null;
  if (vpsIsActive) {
    for (const line of [...vps.logTail].reverse()) {
      const mChunk = /(?:chunk|chunks)\s+(\d+)\s*\/\s*(\d+)|\[(\d+)\/(\d+)\]/i.exec(line);
      if (mChunk) {
        const cur = Number(mChunk[1] ?? mChunk[3]);
        const total = Math.max(1, Number(mChunk[2] ?? mChunk[4]));
        if (total >= 2 && cur <= total) {
          vpsProgressPct = Math.min(100, Math.round((cur / total) * 100));
          vpsStepSummary = `${cur}/${total} chunks`;
          break;
        }
      }
      const mPct = /\b(\d{1,3})%\b/.exec(line);
      if (mPct?.[1] && !/Δp|top[- ]?p/i.test(line)) {
        const val = Number(mPct[1]);
        if (val >= 0 && val <= 100) {
          vpsProgressPct = val;
          break;
        }
      }
    }
  }

  const vpsActiveJobSummary = !vps.reachable
    ? "VPS unreachable"
    : vpsIsActive
      ? vpsMilestone
      : vpsMetrics.length > 0
        ? `Last completed: ${vpsMilestone} (${vpsMetrics[0]})`
        : vps.step
          ? `Last completed: ${vpsMilestone}`
          : "Standing by for CPU quant or KLD runs";

  items.push({
    id: "vps-qwen4",
    host: "vps",
    hostBadge: "VPS qwen4",
    sessionOrArea: "VPS ssh gpu-host",
    title: vpsIsActive ? `VPS qwen4 — ${vpsMilestone}` : "VPS qwen4 — CPU Quant & Quality Server",
    status: !vps.reachable ? "offline" : vpsIsActive ? "running" : "idle",
    statusLabel: !vps.reachable ? "Offline" : vpsIsActive ? "Running" : "Idle",
    progressPct: vpsIsActive ? vpsProgressPct : null,
    stageLabel: !vps.reachable
      ? "Connection unreachable"
      : vpsIsActive
        ? `Active CPU workload${vpsLoad1 !== null ? ` · load ${vpsLoad1.toFixed(2)}` : ""}`
        : vpsActiveJobSummary,
    liveMetric:
      [
        vpsStepSummary,
        ...vpsMetrics.slice(0, 2),
        vps.diskFreeGb !== null ? `${vps.diskFreeGb.toFixed(1)} GB disk free` : null,
      ]
        .filter(Boolean)
        .join(" · ") || null,
    etaLabel: null,
    detail: !vps.reachable
      ? vps.error ?? "SSH probe timed out."
      : vpsIsActive
        ? vps.processes[0]?.cmd
          ? `Running ${humanizeVpsStepName(vps.step, vps.activeJobName)}.`
          : "Running remote CPU task."
        : vpsActiveJobSummary,
    updatedAtMs: vpsTsMs,
    updatedLabel: formatFreshLabel(vpsTsMs, nowMs),
    priority: !vps.reachable ? 8 : vpsIsActive ? 16 : 65,
  });

  items.sort((a, b) => a.priority - b.priority || a.title.localeCompare(b.title));

  const activeCount = items.filter(
    (it) => it.status === "running" || it.status === "building" || it.status === "error",
  ).length;

  const pcStatusLabel =
    activeChatCount > 0
      ? `Serving ${activeChatCount} chat${activeChatCount === 1 ? "" : "s"}`
      : pcGpuLockOwner
        ? `Busy (${pcGpuLockOwner})`
        : activeBuildLabel
          ? "Building C++"
          : "Ready";

  return {
    items,
    activeCount,
    pc: {
      gpuUtilPct: pc.gpu.utilPct,
      vramUsedGib,
      vramTotalGib,
      vramPct,
      tempC: pc.gpu.tempC,
      fanPct: pc.gpu.fanPct ?? null,
      powerW: pc.gpu.powerW,
      ramUsedGib: normRam?.usedGib ?? null,
      ramTotalGib: normRam?.totalGib ?? 64,
      ramPct: normRam ? Math.round(normRam.pct) : null,
      gpuLockOwner: pcGpuLockOwner,
      activeBuildLabel,
      activeChatCount,
      statusLabel: pcStatusLabel,
    },
    colab: {
      activeGpuCount: colabResolved.activeSessionCount,
      hardwareMix: formatHardwareMix(colabResolved.sessions),
      cuBalance: colabResolved.balance,
      cuRatePerHr: colabResolved.rate,
      hoursLeft: colabResolved.hoursLeft,
      isBurning: colabResolved.isBurning,
    },
    vps: {
      reachable: vps.reachable,
      statusLabel: !vps.reachable ? "Offline" : vpsIsActive ? "Active" : "Idle",
      load1m: vpsLoad1,
      ramUsedGib: vpsRamUsedGib,
      ramTotalGib: vps.ramTotalGb,
      ramPct: vpsRamPct,
      diskFreeGb: vps.diskFreeGb,
      diskTotalGb: vps.diskTotalGb,
      diskUsedPct: vpsDiskUsedPct,
      activeJobSummary: vpsActiveJobSummary,
    },
  };
}
