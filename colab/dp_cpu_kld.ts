// Stateless CPU plain-DP build + KLD scoring job through the compute pool: downloads pinned Q8_0 + Unsloth imatrix
// (rate-capped), builds llama.cpp, computes Q8_0 CPU KLD base, quantizes exact DP plans (e.g. budget_b 24 GiB,
// budget_a 20 GiB), scores each on the pinned 32x512 corpus, writes a JSON receipt, and leaves 0 B behind on the node.
import { spawn, spawnSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statfsSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { PINNED, parsePerplexityLog, sanitizeUrlForLog, sha256File, type KldSummary } from "../tools/cpu_kld";

export const UNSLOTH_IMATRIX = {
  url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/imatrix_unsloth.gguf_file",
  bytes: 389_173_984,
  sha256: "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694",
} as const;

export const EXPECTED_CPU_KLD_BASE_SHA256 = "8de2f9b6797d8f72d69911e1ffedae25b7c362afc7c7ad63a1441cfc3166e8e2";

function log(msg: string) {
  const ts = new Date().toISOString().slice(11, 19);
  console.log(`[dp_cpu_kld ${ts}] ${msg}`);
}

function freeGib(dir: string): number {
  const st = statfsSync(dir);
  return Number(((Number(st.bavail) * Number(st.bsize)) / 2 ** 30).toFixed(2));
}

function runSync(argv: string[], opts: { cwd?: string } = {}) {
  const res = spawnSync(argv[0], argv.slice(1), { cwd: opts.cwd, stdio: "inherit", encoding: "utf8" });
  if (res.error) throw res.error;
  if (res.status !== 0) throw new Error(`Command failed (exit ${res.status}): ${argv.join(" ")}`);
}

function runTee(argv: string[]): Promise<{ code: number; output: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(argv[0], argv.slice(1), { stdio: ["ignore", "pipe", "pipe"] });
    const chunks: string[] = [];
    const onData = (buf: Buffer, dest: NodeJS.WriteStream) => {
      const s = buf.toString("utf8");
      chunks.push(s);
      dest.write(s);
    };
    child.stdout.on("data", (b: Buffer) => onData(b, process.stdout));
    child.stderr.on("data", (b: Buffer) => onData(b, process.stderr));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code: code ?? 1, output: chunks.join("") }));
  });
}

function runCurlToFile(url: string, dst: string, wantBytes: number, rateLimit: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const startHave = existsSync(dst) ? statSync(dst).size : 0;
    const args = [
      "curl",
      "-fLsS",
      "-C",
      "-",
      "-o",
      dst,
      "--retry",
      "8",
      "--retry-all-errors",
      "--retry-delay",
      "4",
      "--connect-timeout",
      "20",
      "--speed-limit",
      "100000",
      "--speed-time",
      "60",
      "--limit-rate",
      rateLimit,
      url,
    ];
    const child = spawn(args[0], args.slice(1), { stdio: ["ignore", "inherit", "inherit"] });
    const timer = setInterval(() => {
      const cur = existsSync(dst) ? statSync(dst).size : 0;
      const dt = Math.max(0.1, (Date.now() - t0) / 1000);
      const mbps = (cur - startHave) / 1e6 / dt;
      const pct = wantBytes > 0 ? ((cur / wantBytes) * 100).toFixed(1) : "?";
      log(`  download ${path.basename(dst)}: ${(cur / 2 ** 30).toFixed(2)} / ${(wantBytes / 2 ** 30).toFixed(2)} GiB (${pct}%, ${mbps.toFixed(1)} MB/s)`);
    }, 30_000);
    child.on("error", (err) => {
      clearInterval(timer);
      reject(err);
    });
    child.on("close", (code) => {
      clearInterval(timer);
      resolve(code ?? 1);
    });
  });
}

async function downloadVerified(urls: readonly string[], dst: string, wantBytes: number, wantSha: string, rateLimit: string): Promise<number> {
  mkdirSync(path.dirname(dst), { recursive: true });
  const part = `${dst}.part`;
  const t0 = Date.now();
  let lastErr: unknown;
  for (const url of urls) {
    try {
      log(`Downloading ${(wantBytes / 2 ** 30).toFixed(2)} GiB -> ${path.basename(dst)} from ${sanitizeUrlForLog(url)} (cap ${rateLimit}/s)`);
      const rc = await runCurlToFile(url, part, wantBytes, rateLimit);
      if (rc !== 0) throw new Error(`curl exited ${rc}`);
      const sz = statSync(part).size;
      if (sz !== wantBytes) throw new Error(`Size mismatch: got ${sz}, expected ${wantBytes}`);
      log(`Hashing ${path.basename(dst)}...`);
      const got = sha256File(part);
      if (got !== wantSha) {
        unlinkSync(part);
        throw new Error(`SHA-256 mismatch: got ${got}, expected ${wantSha}`);
      }
      renameSync(part, dst);
      const sec = (Date.now() - t0) / 1000;
      log(`Verified ${path.basename(dst)} in ${sec.toFixed(1)}s (sha ${got.slice(0, 12)})`);
      return sec;
    } catch (e) {
      lastErr = e;
      log(`Source failed (${sanitizeUrlForLog(url)}): ${(e as Error).message}`);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

function buildLlama(workDir: string, threads: number): { perplexityPath: string; quantizePath: string; sec: number } {
  const t0 = Date.now();
  const srcDir = path.join(workDir, "llama-src");
  const bldDir = path.join(workDir, "llama-bld");
  const binDir = path.join(workDir, "bin");
  mkdirSync(srcDir, { recursive: true });
  mkdirSync(binDir, { recursive: true });

  try {
    log(`Cloning llama.cpp @ ${PINNED.llamaCommit.slice(0, 9)}...`);
    runSync(["git", "init", "-q", srcDir]);
    runSync(["git", "-C", srcDir, "remote", "add", "origin", PINNED.llamaRepo]);
    runSync(["git", "-C", srcDir, "fetch", "--depth", "1", "origin", PINNED.llamaCommit]);
    runSync(["git", "-C", srcDir, "checkout", "-q", "FETCH_HEAD"]);

    log(`Building CPU-only Release (${threads} threads)...`);
    runSync([
      "cmake",
      "-S",
      srcDir,
      "-B",
      bldDir,
      "-G",
      "Ninja",
      "-DCMAKE_BUILD_TYPE=Release",
      "-DBUILD_SHARED_LIBS=OFF",
      "-DGGML_NATIVE=ON",
      "-DLLAMA_CURL=OFF",
      "-DLLAMA_BUILD_TESTS=OFF",
      "-DLLAMA_BUILD_EXAMPLES=OFF",
      "-DLLAMA_BUILD_SERVER=OFF",
      "-DLLAMA_BUILD_TOOLS=ON",
    ]);
    runSync(["cmake", "--build", bldDir, "--target", "llama-perplexity", "llama-quantize", "-j", String(threads)]);

    for (const target of ["llama-perplexity", "llama-quantize"]) {
      const dst = path.join(binDir, target);
      copyFileSync(path.join(bldDir, "bin", target), dst);
      chmodSync(dst, 0o755);
    }
    const sec = (Date.now() - t0) / 1000;
    log(`Built llama-perplexity + llama-quantize in ${sec.toFixed(1)}s`);
    return {
      perplexityPath: path.join(binDir, "llama-perplexity"),
      quantizePath: path.join(binDir, "llama-quantize"),
      sec,
    };
  } finally {
    rmSync(srcDir, { recursive: true, force: true });
    rmSync(bldDir, { recursive: true, force: true });
  }
}

export interface PlanScoreResult {
  plan: string;
  monolithic_bytes: number;
  core_no_ple_bytes: number;
  core_no_ple_gib: number;
  monolithic_sha256: string;
  tensor_type_flags: string[];
  quantize_sec: number;
  score_sec: number;
  score: KldSummary;
}

export function planFlagsFromJson(planFile: string, planKey: string): string[] {
  const data = JSON.parse(readFileSync(planFile, "utf8"));
  const p = data?.plans?.[planKey];
  if (!p?.llama_quantize?.tensor_type_flags) {
    throw new Error(`Plan '${planKey}' missing llama_quantize.tensor_type_flags in ${planFile}`);
  }
  return p.llama_quantize.tensor_type_flags as string[];
}

async function runWorker(opts: { plans: string[]; threads: number; rateLimit: string; outPath: string }) {
  const repoRoot = process.cwd();
  const workDir = path.join(repoRoot, ".dp_cpu_kld_work");
  const corpusPath = path.join(repoRoot, "bench", "kld_corpus.txt");
  const planFile = path.join(repoRoot, "research", "obliterated_dp_quant_plan.json");
  const diskBeforeGib = freeGib(repoRoot);
  const jobT0 = Date.now();

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      rmSync(workDir, { recursive: true, force: true });
    } catch {}
  };
  const onSignal = (sig: NodeJS.Signals) => {
    log(`Received ${sig}; removing ephemeral ${workDir} before exit...`);
    cleanup();
    process.exit(128);
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);
  process.on("SIGHUP", onSignal);

  const timingsSec: Record<string, number> = {};
  let kldBaseBytes = 0;
  let kldBaseSha256 = "";
  let baseSummary: KldSummary = {};
  const results: PlanScoreResult[] = [];

  try {
    const needGib = 140;
    if (diskBeforeGib < needGib) {
      throw new Error(`Insufficient free disk on node (${diskBeforeGib} GiB free < ${needGib} GiB required)`);
    }
    if (!existsSync(corpusPath) || statSync(corpusPath).size !== PINNED.corpusBytes || sha256File(corpusPath) !== PINNED.corpusSha256) {
      throw new Error(`Pinned KLD corpus missing or mismatched at ${corpusPath}`);
    }
    const planFlags = new Map<string, string[]>();
    for (const pl of opts.plans) {
      planFlags.set(pl, planFlagsFromJson(planFile, pl));
    }

    mkdirSync(workDir, { recursive: true });
    log(`Starting stateless DP CPU KLD job on ${os.hostname()} (${diskBeforeGib} GiB free, ${opts.threads} threads, cap ${opts.rateLimit}/s, plans=${opts.plans.join(",")})`);

    // 1. Build llama-perplexity + llama-quantize
    const llama = buildLlama(workDir, opts.threads);
    timingsSec.llama_build = Number(llama.sec.toFixed(1));

    // 2. Download Unsloth imatrix (371 MiB) and pinned Q8_0 (55.02 GiB), rate-capped
    const imatPath = path.join(workDir, "imatrix_unsloth.gguf");
    timingsSec.imatrix_download = Number(
      (await downloadVerified([UNSLOTH_IMATRIX.url], imatPath, UNSLOTH_IMATRIX.bytes, UNSLOTH_IMATRIX.sha256, opts.rateLimit)).toFixed(1),
    );
    const q8Path = path.join(workDir, "obl_q8_d3ca.gguf");
    timingsSec.q8_download = Number(
      (await downloadVerified(PINNED.q8.urls, q8Path, PINNED.q8.bytes, PINNED.q8.sha256, opts.rateLimit)).toFixed(1),
    );

    // 3. Compute Q8_0 CPU KLD base on the pinned 32x512 corpus
    const kldBasePath = path.join(workDir, "obl_q8_base.kld");
    log(`Computing fresh CPU KLD base on ${opts.threads} threads...`);
    const tBase = Date.now();
    const baseRes = await runTee([
      llama.perplexityPath,
      "-m",
      q8Path,
      "-f",
      corpusPath,
      "-c",
      "512",
      "--chunks",
      "32",
      "-t",
      String(opts.threads),
      "-fa",
      "on",
      "-ngl",
      "0",
      "--no-repack",
      "--kl-divergence-base",
      kldBasePath,
    ]);
    if (baseRes.code !== 0) throw new Error(`llama-perplexity base failed (exit ${baseRes.code})`);
    timingsSec.kld_base_compute = Number(((Date.now() - tBase) / 1000).toFixed(1));
    baseSummary = parsePerplexityLog(baseRes.output);
    kldBaseBytes = statSync(kldBasePath).size;
    kldBaseSha256 = sha256File(kldBasePath);
    log(`Fresh KLD base done in ${timingsSec.kld_base_compute}s: PPL=${baseSummary.pplFinal} ± ${baseSummary.pplFinalErr}, sha=${kldBaseSha256.slice(0, 12)} (matches pinned=${kldBaseSha256 === EXPECTED_CPU_KLD_BASE_SHA256})`);

    // 4. Quantize each plan from Q8_0 using imatrix_unsloth.gguf, then drop Q8_0 to keep disk headroom high
    const builtPaths: { plan: string; ggufPath: string; quantSec: number; flags: string[]; bytes: number; sha: string }[] = [];
    for (const plan of opts.plans) {
      const flags = planFlags.get(plan)!;
      const outGguf = path.join(workDir, `dp_${plan}.gguf`);
      log(`Quantizing exact DP plan '${plan}' with imatrix_unsloth.gguf (${opts.threads} threads)...`);
      const tQ = Date.now();
      runSync([
        llama.quantizePath,
        "--allow-requantize",
        "--imatrix",
        imatPath,
        ...flags,
        q8Path,
        outGguf,
        "Q8_0",
        String(opts.threads),
      ]);
      const quantSec = Number(((Date.now() - tQ) / 1000).toFixed(1));
      const bytes = statSync(outGguf).size;
      const sha = sha256File(outGguf);
      log(`Quantized ${plan} in ${quantSec}s: ${(bytes / 2 ** 30).toFixed(2)} GiB monolithic (core ~${((bytes - PINNED.ple.tensorBytes) / 2 ** 30).toFixed(2)} GiB), sha=${sha.slice(0, 12)}`);
      builtPaths.push({ plan, ggufPath: outGguf, quantSec, flags, bytes, sha });
    }
    // Remove 55.02 GiB Q8_0 + imatrix before scoring
    rmSync(q8Path, { force: true });
    rmSync(imatPath, { force: true });

    // 5. Score each quantized DP plan vs CPU KLD base, deleting each file right after scoring
    for (const item of builtPaths) {
      log(`Scoring plain DP '${item.plan}' vs CPU KLD base on ${opts.threads} threads...`);
      const tS = Date.now();
      const scoreRes = await runTee([
        llama.perplexityPath,
        "-m",
        item.ggufPath,
        "-f",
        corpusPath,
        "-c",
        "512",
        "--chunks",
        "32",
        "-t",
        String(opts.threads),
        "-fa",
        "on",
        "-ngl",
        "0",
        "--no-repack",
        "--kl-divergence-base",
        kldBasePath,
        "--kl-divergence",
      ]);
      if (scoreRes.code !== 0) throw new Error(`llama-perplexity score failed for ${item.plan} (exit ${scoreRes.code})`);
      const scoreSec = Number(((Date.now() - tS) / 1000).toFixed(1));
      const score = parsePerplexityLog(scoreRes.output);
      const coreBytes = item.bytes - PINNED.ple.tensorBytes;
      log(`Scored ${item.plan} in ${scoreSec}s: Same top-p=${score.sameTopPPct}% ± ${score.sameTopPErrPct}%, Mean KLD=${score.meanKld} ± ${score.meanKldErr}, Median=${score.medianKld}`);
      results.push({
        plan: item.plan,
        monolithic_bytes: item.bytes,
        core_no_ple_bytes: coreBytes,
        core_no_ple_gib: Number((coreBytes / 2 ** 30).toFixed(4)),
        monolithic_sha256: item.sha,
        tensor_type_flags: item.flags,
        quantize_sec: item.quantSec,
        score_sec: scoreSec,
        score,
      });
      rmSync(item.ggufPath, { force: true });
    }
  } finally {
    cleanup();
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    process.off("SIGHUP", onSignal);
  }

  const diskAfterGib = freeGib(repoRoot);
  timingsSec.total = Number(((Date.now() - jobT0) / 1000).toFixed(1));

  const receipt = {
    host: os.hostname(),
    imatrix_sha256: UNSLOTH_IMATRIX.sha256,
    q8_bytes: PINNED.q8.bytes,
    q8_sha256: PINNED.q8.sha256,
    kld_base_bytes: kldBaseBytes,
    kld_base_sha256: kldBaseSha256,
    kld_base_matches_pinned: kldBaseSha256 === EXPECTED_CPU_KLD_BASE_SHA256,
    llama_commit: PINNED.llamaCommit,
    threads: opts.threads,
    rate_limit: opts.rateLimit,
    base: baseSummary,
    plans: results,
    timings_sec: timingsSec,
    timings_min: Object.fromEntries(Object.entries(timingsSec).map(([k, v]) => [k, Number((v / 60).toFixed(2))])),
    disk_free_before_gib: diskBeforeGib,
    disk_free_after_gib: diskAfterGib,
    work_dir_removed: !existsSync(workDir),
    completed_at_utc: new Date().toISOString(),
  };

  mkdirSync(path.dirname(opts.outPath), { recursive: true });
  writeFileSync(opts.outPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");
  log(`Cleanup verified (work_dir_removed=${receipt.work_dir_removed}, disk ${diskBeforeGib} -> ${diskAfterGib} GiB free). Receipt -> ${opts.outPath}`);
  console.log(JSON.stringify(receipt, null, 2));
}

async function runLauncher(argv: string[]) {
  let plans = "budget_b,budget_a";
  let threads = 6;
  let rateLimit = "70M";
  let outRel = "bench/logs/cpu_kld/dp_plain_ab.json";
  let node: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--plans") plans = argv[++i];
    else if (a === "--threads") threads = Number(argv[++i]);
    else if (a === "--rate-limit") rateLimit = argv[++i];
    else if (a === "--out") outRel = argv[++i];
    else if (a === "--node") node = argv[++i];
    else throw new Error(`Unknown argument: ${a}`);
  }

  const computeArgs = [
    "run",
    "--need",
    "cpu",
    "--no-paid",
    "--out",
    outRel,
    ...(node ? ["--node", node] : []),
    "--",
    "bun",
    "colab/dp_cpu_kld.ts",
    "--worker",
    "--plans",
    plans,
    "--threads",
    String(threads),
    "--rate-limit",
    rateLimit,
    "--out",
    outRel,
  ];
  log(`Dispatching via compute: compute ${computeArgs.join(" ")}`);
  const child = spawn("compute", computeArgs, { stdio: "inherit", shell: process.platform === "win32" });
  const rc = await new Promise<number>((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => resolve(code ?? 1));
  });
  process.exit(rc);
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  if (argv.includes("--worker")) {
    let plans = "budget_b,budget_a";
    let threads = 6;
    let rateLimit = "70M";
    let outPath = "bench/logs/cpu_kld/dp_plain_ab.json";
    for (let i = 0; i < argv.length; i++) {
      const a = argv[i];
      if (a === "--worker") continue;
      else if (a === "--plans") plans = argv[++i];
      else if (a === "--threads") threads = Number(argv[++i]);
      else if (a === "--rate-limit") rateLimit = argv[++i];
      else if (a === "--out") outPath = argv[++i];
      else throw new Error(`Unknown worker argument: ${a}`);
    }
    await runWorker({
      plans: plans.split(",").map((s) => s.trim()).filter(Boolean),
      threads,
      rateLimit,
      outPath,
    });
  } else {
    await runLauncher(argv);
  }
}
