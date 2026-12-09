import { Schema } from "effect";
import { describe, expect, it } from "vitest";
import { deriveCheckpointSeries } from "./checkpoints.ts";
import { deriveColabCreditsSummary, formatColabGpuChips, resolveColabOverview } from "./colab.ts";
import { formatCuAmount, formatCuRate, formatRunwayHours } from "./format.ts";
import { computeTelemetryPercentiles } from "./percentiles.ts";
import { deriveLiveProgressItems, extractLogHeadlineMetrics, humanizeColabJobTitle } from "./progress.ts";
import { deriveMeasuredLatestSummary, deriveQualityFrontier } from "./quality.ts";
import { type AgentRun, TelemetrySnapshotSchema } from "./schema.ts";
import { normalizeRawGatewayStatus } from "./snapshot.ts";

describe("deriveLiveProgressItems (fleet progress & resource board)", () => {
  it("parses multi-GPU Colab sessions: training epochs/steps, GPTQ layers+ETA, KLD metrics, and stage ordinals", () => {
    const nowMs = Date.UTC(2026, 11, 6, 1, 5, 0); // Dec 5, 8:05 PM EST
    const stateMd = `# Qwen4 Jon's Latest — Live State
*Updated: 2026-12-05 19:40 EST*

## Active now
| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |
|---|---|---|---|---|
| PolyStrata Cold Load | *merged (61a1262)* | Landed in unified binary | \`strata-poly.exe\` | 19:25 |
| PolyStrata Prefill (Opus 5.5) | \`lead -> opus-2 (prefill-ttft)\` | Driving 15K prefill 6.9s -> 3-4s | \`.worktrees/opus-prefill-ttft\` | 19:20 |
| Local RTX 3070 | *reserved for Opus 1-3* | Deferred sweep | \`bench/logs/\` | 18:15 |
| Colab GPU #4 (\`probe_a100\`) | \`sub-16\` | A100 GPTQ | \`colab/*\` | 19:40 |
| Dashboard (\`dashboard/\`) | *live on Cloudflare Workers* | Deployed live | \`dashboard/**\` | 17:24 |
`;

    const raw = {
      seq: 512,
      updated_ts: {
        pc: Math.floor((nowMs - 8_000) / 1000),
        colab: Math.floor((nowMs - 15_000) / 1000),
        vps: Math.floor((nowMs - 20_000) / 1000),
      },
      pc: {
        gpu: ["57", "7517", "8192", "60", "130.2", "1950", "48"],
        ram: { used_gb: 53.4, total_gb: 68.6, pct: 77.8 },
        procs: [
          {
            name: "gpu-lock",
            cmd: "owner=opus-4-batched-avx2-df2 pid=6860 bench/follow_ab.py --arm base=strata.exe",
            age_s: 126,
            ram_mb: 0,
          },
          {
            name: "ninja.exe",
            cmd: "ninja -C build strata-poly.exe",
            age_s: 14,
            ram_mb: 120,
          },
        ],
        latest_log: {
          name: "build-poly.log",
          age_s: 10,
          lines: ["[1/4] Building CXX object engine.cpp.obj", "[3/4] Building CUDA object kernels.cu.obj"],
        },
      },
      colab: {
        balance: 1079.24,
        rate: 16.66,
        hours_left: 64.8,
        session_details: [
          {
            session: "probe_a100",
            hardware: "A100",
            alive: true,
            active_job: {
              job_name: "job_satv2_dp_a100",
              stage: "setup_build_and_download",
              updated_at: "2026-12-06T01:04:40Z",
            },
            log_tail: [
              "[01:04:10] Starting parallel pinned setup (llama.cpp=59b716523f1b)...",
              "[01:04:40] llama.cpp SM80 ready at pinned commit 59b716523f1b!",
            ],
          },
          {
            session: "qwen4_l4",
            hardware: "L4",
            alive: true,
            active_job: {
              job_name: "job_obl_l4_gptq",
              stage: "gptq_q6_97plus",
            },
            log_tail: [
              "blk.38.ffn_down_exps.weight Q6_K damp 1.0",
              "layer 38 done in 40 s",
            ],
          },
          {
            session: "qwen4_dflash_t4",
            hardware: "T4",
            alive: true,
            active_job: {
              job_name: "job_dflash2_obl_t4",
              stage: "train",
            },
            log_tail: [
              "[train] New best AL=3.2300 exported to /content/dflash_obl/out",
              "[train] ep 2/2 step 180/256 | loss=3.2814 (unary=2.10, sel=1.18) | lr=1.1e-5 | 180.0s",
            ],
          },
          {
            session: "qwen4_gpu3",
            hardware: "T4",
            alive: true,
            active_job: {
              job_name: "obl_dp_gptq_t4",
              stage: "kld_dp_q6q8_29g",
            },
            log_tail: [
              "[01:01:15] KLD obl_dp_q6q8_29g_imat...",
              "Mean KLD: 0.0486",
              "Same top-p: 93.76%",
            ],
          },
        ],
      },
      vps: {
        reachable: true,
        step: "kld_obl_cshad256_dp20g.log",
        disk_free_gb: 12.86,
        disk_total_gb: 386.43,
        ram_total_gb: 47,
        ram_avail_gb: 11.8,
        loadavg: [0.83, 0.52, 0.8],
        processes: [],
        newest_log_tail: [
          "RMS Δp    :  6.444 ± 0.230 %",
          "Same top p: 93.958 ± 0.264 %",
        ],
      },
    };

    const snap = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(
      normalizeRawGatewayStatus(raw, {
        source: "live-gateway",
        receivedAtMs: nowMs,
        stateMdText: stateMd,
      }),
    );

    expect(snap.pc.gpu.fanPct).toBe(48);
    expect(snap.colab.sessions[0]?.jobStage).toBe("setup_build_and_download");

    const report = deriveLiveProgressItems(snap, { nowMs });

    // Resource summaries
    expect(report.pc.gpuUtilPct).toBe(57);
    expect(report.pc.fanPct).toBe(48);
    expect(report.pc.vramPct).toBe(92);
    expect(report.pc.ramTotalGib).toBeCloseTo(63.9, 1);
    expect(report.pc.gpuLockOwner).toContain("Opus 4");
    expect(report.colab.activeGpuCount).toBe(4);
    expect(report.colab.hardwareMix).toBe("1× A100 · 1× L4 · 2× T4");
    expect(report.colab.cuBalance).toBe(1079.24);
    expect(report.vps.statusLabel).toBe("Idle");
    expect(report.vps.diskFreeGb).toBeCloseTo(12.86, 2);

    // 1. A100 satellitedown v2 (setup stage ordinal -> 12%)
    const a100 = report.items.find((i) => i.id === "colab-probe_a100");
    expect(a100?.title).toBe("Colab A100 — satellitedown v2 Mixed-Precision GPTQ");
    expect(a100?.progressPct).toBe(12);
    expect(a100?.statusLabel).toBe("Setting up");

    // 2. L4 GPTQ (layer 38 done -> (38+1)/40 = 98% with ETA)
    const l4 = report.items.find((i) => i.id === "colab-qwen4_l4");
    expect(l4?.title).toBe("Colab L4 — OBLITERATUS IQ4 & Q6 GPTQ");
    expect(l4?.progressPct).toBe(98);
    expect(l4?.statusLabel).toBe("Polishing");
    expect(l4?.liveMetric).toContain("layer 39/40");
    expect(l4?.etaLabel).toBe("~40s left");

    // 3. T4 DFlash2 (ep 2/2 step 180/256 -> 70%, AL=3.23, loss=3.28)
    const dflash = report.items.find((i) => i.id === "colab-qwen4_dflash_t4");
    expect(dflash?.title).toBe("Colab T4 — OBLITERATUS Multi-Word Predictor");
    expect(dflash?.progressPct).toBe(70);
    expect(dflash?.statusLabel).toBe("Training");
    expect(dflash?.liveMetric).toContain("ep 2/2 step 180/256");
    expect(dflash?.liveMetric).toContain("AL=3.23");
    expect(dflash?.liveMetric).toContain("loss=3.28");

    // 4. T4 DP GPTQ (KLD stage ordinal -> 82% + Same top-p 93.76% + Mean KLD 0.0486)
    const gpu3 = report.items.find((i) => i.id === "colab-qwen4_gpu3");
    expect(gpu3?.title).toBe("Colab T4 — OBLITERATUS DP-20G & DP-Q6Q8 GPTQ");
    expect(gpu3?.progressPct).toBe(82);
    expect(gpu3?.statusLabel).toBe("Evaluating");
    expect(gpu3?.liveMetric).toContain("Same top-p: 93.76%");
    expect(gpu3?.liveMetric).toContain("Mean KLD: 0.0486");

    // 5. PC GPU lock + C++ build + active STATE.md track (filtering out merged/reserved/live rows)
    const pcLock = report.items.find((i) => i.id === "pc-gpu-lock");
    expect(pcLock?.title).toBe("Local RTX 3070 — Engine Speed A/B Benchmark");
    expect(pcLock?.liveMetric).toContain("GPU 57%");

    const pcBuild = report.items.find((i) => i.id === "pc-engine-build");
    expect(pcBuild?.status).toBe("building");
    expect(pcBuild?.progressPct).toBe(75);

    expect(report.items.some((i) => i.sessionOrArea.includes("PolyStrata Prefill"))).toBe(true);
    expect(report.items.some((i) => i.sessionOrArea.includes("Cold Load"))).toBe(false);
    expect(report.items.some((i) => i.sessionOrArea.includes("Dashboard"))).toBe(false);

    // 6. VPS idle shows clean milestone (no raw .log filename)
    const vpsRow = report.items.find((i) => i.id === "vps-qwen4");
    expect(vpsRow?.status).toBe("idle");
    expect(vpsRow?.stageLabel).toContain("Last completed:");
    expect(vpsRow?.stageLabel).not.toContain(".log");
    expect(vpsRow?.liveMetric).toContain("Same top-p: 93.96%");
  });

  it("parses extract layer 29/35 with peak_vram, shard sweep 96/128, and clean fallback job titles", () => {
    const snap = normalizeRawGatewayStatus(
      {
        seq: 513,
        colab: {
          balance: 900,
          rate: 4.34,
          session_details: [
            {
              session: "extract_l4",
              hardware: "L4",
              alive: true,
              active_job: { job_name: "job_custom_future_eval_l4" },
              log_tail: ["[extract] train macro 1/1: layer 29/35 done (3.2s, peak_vram=5.42 GiB)"],
            },
            {
              session: "sweep_t4",
              hardware: "T4",
              alive: true,
              active_job: { job_name: "job_dflash2_obl_t4" },
              log_tail: ["[extract] PLE layer 1 shard sweep 96/128 (elapsed 42.1s)"],
            },
          ],
        },
        vps: {
          reachable: true,
          active_job: { job_name: "kld_obl_q4_hq" },
          processes: [{ pid: "991", cpu: "780%", mem: "42%", etime: "05:12", cmd: "llama-perplexity --kl-divergence" }],
          newest_log_tail: ["[16/32] Mean KLD: 0.0312, Same top-p: 94.80%"],
          disk_free_gb: 80.5,
          disk_total_gb: 386.4,
          ram_total_gb: 47,
          ram_avail_gb: 20,
          loadavg: [8.4, 7.1, 6.2],
        },
      },
      { source: "d1-snapshot", receivedAtMs: 1_796_520_000_000 },
    );

    const report = deriveLiveProgressItems(snap, { nowMs: 1_796_520_005_000 });

    const extract = report.items.find((i) => i.id === "colab-extract_l4");
    expect(extract?.title).toBe("Colab L4 — Custom Future Eval");
    expect(extract?.progressPct).toBe(83);
    expect(extract?.liveMetric).toContain("layer 29/35");
    expect(extract?.liveMetric).toContain("peak_vram=5.42 GiB");

    const sweep = report.items.find((i) => i.id === "colab-sweep_t4");
    expect(sweep?.progressPct).toBe(75);
    expect(sweep?.liveMetric).toContain("shard sweep 96/128");

    const vpsRow = report.items.find((i) => i.id === "vps-qwen4");
    expect(vpsRow?.status).toBe("running");
    expect(vpsRow?.progressPct).toBe(50);
    expect(vpsRow?.liveMetric).toContain("16/32 chunks");
    expect(vpsRow?.liveMetric).toContain("Same top-p: 94.80%");

    // Helper checks
    expect(humanizeColabJobTitle("job_new_vq_quant_h100", "H100", "s1")).toBe("Colab H100 — New Vq Quant");
    expect(extractLogHeadlineMetrics(["AL=3.23", "loss=3.28", "peak_vram=5.42 GiB"])).toEqual([
      "AL=3.23",
      "loss=3.28",
      "peak_vram=5.42 GiB",
    ]);
  });

  it("formats Colab CU credits, burn rate, runway, and GPU chips cleanly without noisy decimals", () => {
    expect(formatCuAmount(1075.84)).toBe("1,076 CU");
    expect(formatCuAmount(48.54)).toBe("48.5 CU");
    expect(formatCuAmount(48.0)).toBe("48 CU");
    expect(formatCuAmount(null)).toBe("—");

    expect(formatCuRate(17.22)).toBe("17.2 CU/h");
    expect(formatCuRate(0)).toBe("0 CU/h");
    expect(formatCuRate(null)).toBe("—");

    expect(formatRunwayHours(62.4)).toBe("~62h left");
    expect(formatRunwayHours(4.65, " runway")).toBe("~4.7h runway");
    expect(formatRunwayHours(null)).toBe("Standby");

    const snap = normalizeRawGatewayStatus(
      {
        colab: {
          balance: 1075.8,
          rate: 17.22,
          hours_left: 62.4,
          session_details: [
            { session: "probe_a100", hardware: "A100", alive: true },
            { session: "qwen4_dflash", hardware: "L4", alive: true },
            { session: "qwen4_l4", hardware: "L4", alive: true },
            { session: "qwen4_gpu3", hardware: "T4", alive: true },
          ],
        },
      },
      { source: "d1-snapshot", receivedAtMs: 1_796_525_000_000 },
    );

    const resolved = resolveColabOverview(snap.colab, [], snap.liveState);
    expect(formatColabGpuChips(resolved.sessions)).toBe("A100 · 2× L4 · T4");

    const credits = deriveColabCreditsSummary(resolved, [{ balance: 1101.79 }], []);
    expect(credits.remainingLabel).toBe("1,076 CU left");
    expect(credits.remainingValueLabel).toBe("1,076 CU");
    expect(credits.planBudgetCu).toBe(1102);
    expect(credits.remainingPct).toBe(98);
    expect(credits.burnLabel).toBe("17.2 CU/h");
    expect(credits.runwayLabel).toBe("~62h runway");
    expect(credits.runwayShortLabel).toBe("~62h left");
    expect(credits.gpuChipSummary).toBe("A100 · 2× L4 · T4");
    expect(credits.outOfPocketLabel).toContain("$0 out-of-pocket");
    expect(credits.gcpCreditShortLabel).toContain("$40/mo");
  });

  it("extracts real checkpoint progression, D1 agent_runs milestones, and quality frontier points", () => {
    const snap = normalizeRawGatewayStatus(
      {
        project: {
          checkpoints: [
            { id: "qwen4-01-stock-iq4", name: "Qwen4 01: stock llama.cpp (~27 tok/s)", quant: "UD-IQ4_XS", backend: "llama.cpp", best: false, installed: false },
            { id: "qwen4-08-obl-iq4-uva-mtp", name: "Qwen4 08: 4-bit OBLITERATUS (37.5 tok/s, 266K)", quant: "UD-IQ4_XS+Q8PLE", backend: "llama.cpp", best: false, installed: false },
            { id: "qwen4-09-obl-iq4-poly-q8ple", name: "Qwen4 09: unified PolyStrata", quant: "UD-IQ4_XS+Q8PLE", backend: "polystrata", best: true, installed: true },
            { id: "qwen4-10-obl-q4-hq-poly", name: "Qwen4 10: Custom Q4-HQ OBLITERATUS", quant: "Q4-HQ+Q8PLE", backend: "polystrata", best: false, installed: true },
          ],
        },
        pc: {
          runs: [
            { n: 408, label: "qwen4-09 eval", model: "qwen4-09-obl-iq4-poly-q8ple", tps: 83.3 },
            { n: 414, label: "qwen4-10 eval", model: "qwen4-10-obl-q4-hq-poly", tps: 71.4 },
          ],
          chat_timings: [
            {
              n: 426,
              model: "qwen4-jonslatest",
              chat_timing: {
                load: "cold",
                ready_s: 3.25,
                prefill_s: 8.13,
                first_reasoning_s: 11.83,
                first_answer_or_tool_s: 12.8,
                wall_s: 16.4,
                new_prompt_tokens: 16358,
                decode_tps: 71.2,
                at_ms: 1_796_500_000_000,
              },
            },
          ],
        },
      },
      { source: "d1-snapshot", receivedAtMs: 1_796_525_000_000 },
    );

    const agentRuns: AgentRun[] = [
      {
        runId: "opus-decode-follow-ab-floor-20261205-181421",
        tsMs: 1_796_510_000_000,
        host: "pc",
        kind: "bench",
        modelId: "qwen4-obliterated-UD-IQ4_XS-Q8PLE",
        stage: "decode same-text A/B: floor",
        status: "ok",
        scorePct: null,
        kldMean: null,
        sameTopP: null,
        decodeTps: 63.09,
        prefillTps: 1998.2,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: null,
        payloadJson: null,
      },
      {
        runId: "opus3b-decode-follow-ab-fix-0-20261205-184739",
        tsMs: 1_796_512_000_000,
        host: "pc",
        kind: "bench",
        modelId: "qwen4-obliterated-UD-IQ4_XS-Q8PLE",
        stage: "decode same-text A/B: fix",
        status: "ok",
        scorePct: null,
        kldMean: null,
        sameTopP: null,
        decodeTps: 75.51,
        prefillTps: 2101.4,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: null,
        payloadJson: null,
      },
      {
        runId: "opus3b-decode-follow-ab-fix-1-20261205-184739",
        tsMs: 1_796_512_100_000,
        host: "pc",
        kind: "bench",
        modelId: "qwen4-obliterated-UD-IQ4_XS-Q8PLE",
        stage: "decode same-text A/B: fix",
        status: "ok",
        scorePct: null,
        kldMean: null,
        sameTopP: null,
        decodeTps: 76.15,
        prefillTps: 2135,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: null,
        payloadJson: null,
      },
      {
        runId: "coldload-sub1s-7465325-20261205T182739",
        tsMs: 1_796_511_000_000,
        host: "pc",
        kind: "bench",
        modelId: "qwen4-jonslatest",
        stage: "cold_load_ab",
        status: "ok",
        scorePct: null,
        kldMean: null,
        sameTopP: null,
        decodeTps: null,
        prefillTps: null,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: "READY (spawn) median 3.115 -> 2.027 s; engine load median 2600 -> 1654 ms",
        payloadJson: null,
      },
      {
        runId: "opus2-newchat-sysat-602f33b",
        tsMs: 1_796_513_000_000,
        host: "pc",
        kind: "bench",
        modelId: "qwen4-obliterated-iq4xs",
        stage: "new chat",
        status: "ok",
        scorePct: null,
        kldMean: null,
        sameTopP: null,
        decodeTps: null,
        prefillTps: 141.9,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: "reused 14600, read 205: prompt 1.34-1.45 s, first token 1.66-1.84 s",
        payloadJson: null,
      },
      {
        runId: "dp-local-kld-dp-4bit-20g",
        tsMs: 1_796_514_000_000,
        host: "pc",
        kind: "kld",
        modelId: "OBLITERATED-DP-4bit-20G",
        stage: "kld-32chunk-DP-4bit-20G",
        status: "ok",
        scorePct: null,
        kldMean: 0.042509,
        sameTopP: 94.559,
        decodeTps: null,
        prefillTps: null,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: "Shard1=20.5 GiB",
        payloadJson: null,
      },
      {
        runId: "dp-local-kld-dp-q6q8-29g",
        tsMs: 1_796_515_000_000,
        host: "pc",
        kind: "kld",
        modelId: "OBLITERATED-DP-Q6Q8-29G",
        stage: "kld-32chunk-DP-Q6Q8-29G",
        status: "ok",
        scorePct: null,
        kldMean: 0.022337,
        sameTopP: 95.772,
        decodeTps: null,
        prefillTps: null,
        cuUsed: null,
        artifactPath: null,
        artifactSha256: null,
        notes: "Shard1=29.4 GiB",
        payloadJson: null,
      },
    ];

    const series = deriveCheckpointSeries(snap, agentRuns);
    expect(series.decodePoints.map((p) => p.shortLabel)).toEqual([
      "qwen4-01",
      "qwen4-08",
      "qwen4-09",
      "qwen4-10",
      "A/B fix",
    ]);
    expect(series.decodePoints.find((p) => p.shortLabel === "qwen4-09")?.decodeTps).toBe(83.3);
    expect(series.decodePoints.find((p) => p.shortLabel === "A/B fix")?.decodeTps).toBe(75.8);
    expect(series.highlights.decodeGainLabel).toContain("63.1 → 75.8 tok/s");
    expect(series.highlights.coldLoadBestLabel).toBe("1.65s cold load");
    expect(series.highlights.newChatBestLabel).toBe("1.66s new-chat");
    expect(series.highlights.bestQualityLabel).toBe("Q6-97Plus KLD 0.0215");
    expect(series.normalizedPoints.map((p) => p.id)).not.toContain("norm-qwen4-08");

    // Quality frontier & summary pick up DP-4bit and DP-Q6Q8 from agentRuns
    const frontier = deriveQualityFrontier(snap, agentRuns);
    expect(frontier.some((p) => p.shortLabel === "DP-4bit" && p.sameTopP === 94.559)).toBe(true);
    expect(frontier.some((p) => p.shortLabel === "DP-Q6Q8" && p.sameTopP === 95.772)).toBe(true);
    const summary = deriveMeasuredLatestSummary(snap, agentRuns);
    expect(summary.bestVpsTopP.value).toBe(95.772);

    // Unified percentile extraction preserves single-sample n=1 values cleanly instead of nulls
    const pct = computeTelemetryPercentiles({
      chatTimings: snap.pc.chatTimings ?? [],
      scope: "cold",
      range: "all",
    });
    expect(pct.decodeTps.n).toBe(1);
    expect(pct.decodeTps.p50).toBe(71.2);
    expect(pct.decodeTps.p99).toBe(71.2);
    expect(pct.loadS.p50).toBe(3.25);
    expect(pct.prefillS.p50).toBe(8.13);
    expect(pct.firstReasoningS.p50).toBe(11.83);
    expect(pct.firstToolS.p50).toBe(12.8);
    expect(pct.wallS.p50).toBe(16.4);
  });
});
