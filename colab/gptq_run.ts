// Staged single-visit 80 GB Colab GPU runner for the GPTQv2 + EBSS verdict (budget_a 20 GiB smoke + full 40L,
// plus conditional budget_b 24 GiB on the same card). Retries every 4 min with --detach --no-paid (like
// colab/klab_run.ts) without competing with the 4 exam sessions, and releases the session automatically on exit.
//
//   bun colab/gptq_run.ts --run gptq-dp-v1 [--need vram=80] [--poly-rev 11b3f23] [--stage-only]
//       [--max-colab-before-ask 3] [--max-attempts 360] [--detach --log FILE]
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, cpSync, existsSync, mkdirSync, openSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
const POLY = path.join(ROOT, "research/external/PolyStrata");
const KLD_CORPUS_SHA = "57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63";

let args = process.argv.slice(2);
if (args.includes("--detach")) {
  const li = args.indexOf("--log");
  if (li < 0 || !args[li + 1]) {
    console.error("--detach needs --log FILE");
    process.exit(2);
  }
  const logFile = path.resolve(args[li + 1]);
  const rest = args.filter((a, i) => a !== "--detach" && i !== li && i !== li + 1);
  mkdirSync(path.dirname(logFile), { recursive: true });
  const fd = openSync(logFile, "a");
  const child = spawn(process.execPath, [import.meta.path, ...rest], {
    cwd: ROOT,
    detached: true,
    stdio: ["ignore", fd, fd],
    windowsHide: true,
  });
  child.unref();
  console.log(`detached pid ${child.pid}: ${rest.join(" ")} -> ${logFile}`);
  process.exit(0);
}

const opt = (f: string, d: string) => {
  const i = args.indexOf(f);
  return i >= 0 && args[i + 1] ? args[i + 1] : d;
};
const flag = (f: string) => args.includes(f);

const run = opt("--run", "gptq-dp-v1");
const need = opt("--need", "vram=80"); // single 80 GB card (Colab H100 80 GB > G4 96 GB); never L4/T4
const polyRev = opt("--poly-rev", "11b3f23");
const maxAttempts = Number(opt("--max-attempts", "360")); // 24 h at 4 min/attempt
const retryMs = Number(opt("--retry-sec", "240")) * 1000;
const maxColabBeforeAsk = Number(opt("--max-colab-before-ask", "3")); // wait while 4+ Colab sessions (exams) are active
const stageOnly = flag("--stage-only");
const calibDir = path.resolve(ROOT, opt("--calib-dir", "bench/logs/gptq_calib"));
const outDir = path.join(ROOT, "bench/logs/gptq_verdict", run);
const stage = path.join(os.homedir(), ".cache/qwen4-gptq", run);

const t0 = Date.now();
const log = (m: string) =>
  console.log(
    `[${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })} +${((Date.now() - t0) / 60000).toFixed(1)}m] gptq ${run}: ${m}`,
  );

function sha256(p: string): string {
  return createHash("sha256").update(readFileSync(p)).digest("hex");
}

function buildRunSh(): string {
  return `#!/bin/bash
set -euo pipefail
HERE=$(pwd)
mkdir -p "$HERE/out" "$HERE/out/logs"
SUDO=""
[ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null && SUDO=sudo

if ! mountpoint -q /content 2>/dev/null; then
  DEV=$(ls /dev/disk/by-id/google-local-nvme-ssd-0 2>/dev/null || ls /dev/nvme0n2 2>/dev/null || true)
  $SUDO mkdir -p /content
  if [ -n "$DEV" ]; then
    echo "[boot] mounting local NVMe $DEV on /content"
    $SUDO mkfs.ext4 -F -q -E nodiscard "$DEV"
    $SUDO mount -o noatime "$DEV" /content
  fi
  $SUDO chmod 1777 /content
fi
mkdir -p /content/logs

if ! command -v g++ >/dev/null || ! command -v cmake >/dev/null || ! command -v curl >/dev/null; then
  echo "[boot] installing cmake + build-essential + curl"
  $SUDO apt-get -qq update
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 -qq install -y cmake build-essential curl >/dev/null
fi

if ls /usr/lib/python*/EXTERNALLY-MANAGED >/dev/null 2>&1 && [ ! -x /content/venv/bin/pip ]; then
  echo "[boot] creating /content/venv over system PyTorch"
  python3 -m venv --system-site-packages --without-pip /content/venv
  printf '#!/bin/sh\\nexec /content/venv/bin/python -m pip "$@"\\n' > /content/venv/bin/pip
  chmod +x /content/venv/bin/pip
fi
if [ -x /content/venv/bin/python ]; then
  export PATH="/content/venv/bin:/usr/local/cuda/bin:$PATH"
else
  export PATH="/usr/local/cuda/bin:$PATH"
fi

for f in "$HERE"/*; do
  [ -f "$f" ] || continue
  [ "$(basename "$f")" = "run.sh" ] && continue
  cp -f "$f" /content/
done

cleanup() {
  local rc=$?
  set +e
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$HERE/out/gpu.txt" 2>&1
  for f in /content/nw/results.txt /content/nw/manifest.json /content/nw/smoke_diag.jsonl /content/nw/ebss_report.json /content/nw/genome.json /content/nw/poly_*.json; do
    [ -f "$f" ] && cp -f "$f" "$HERE/out/"
  done
  for f in /content/logs/kld_*.log /content/logs/poly_kld_*.log /content/logs/gptqv2_*.log /content/logs/smoke_diag.log /content/logs/ebss_*.log /content/logs/quant_*.log /content/logs/pip.log; do
    [ -f "$f" ] && cp -f "$f" "$HERE/out/logs/"
  done
  # Bring back a passing shard 1 ONLY if it cleared KEEP_SHARD_MAX_KLD (wrote .package.json)
  for pkg in /content/out/*.package.json; do
    [ -f "$pkg" ] || continue
    cp -f "$pkg" "$HERE/out/"
    s1="\${pkg%.package.json}"
    [ -f "$s1" ] && cp -f "$s1" "$HERE/out/"
  done
  rm -rf /content/models /content/nw /content/out /content/llama.cpp /content/poly_src /content/poly_build
  exit "$rc"
}
trap cleanup EXIT

cd /content
export RUN_ID="gptq_dp_verdict_$(date -u +%Y%m%dT%H%M%SZ)"
export JOB_NAME="job_gptqv2_ebss_a100"
export LIB_DIR=/content
export DP_PLAN=budget_a
export SECOND_DP_PLAN=budget_b
export IMATRIX=unsloth
export TOKENS=131072
export CORPUS_TOKENS=131072
export GEN_TOKENS=131072
export SMOKE_LAYERS=0-1
export TEMPLATE_MAX_KLD=0.044
export EARLY_STOP_DELTA=0.0015
export KEEP_SHARD_MAX_KLD=0.027
export MOE_FLAGS=auto
export DAMP=1.0
export PRIOR=256
export ASYM_ALPHA=1.0
export HF_HUB_DISABLE_PROGRESS_BARS=1

bash /content/job_gptqv2_ebss_a100.sh 2>&1 | tee "$HERE/out/job.log"
`;
}

function stageBundle(): { fileCount: number; totalBytes: number } {
  rmSync(stage, { recursive: true, force: true });
  mkdirSync(stage, { recursive: true });

  const textFiles = [
    "colab/job_gptqv2_ebss_a100.sh",
    "colab/lib_job.sh",
    "colab/stage_util.py",
    "colab/milestone.py",
    "colab/prebuilt.py",
    "colab/q4_hdump.patch",
    "colab/gptq_quant.py",
    "colab/gptqv2_quant.py",
    "colab/ebss_generate.py",
    "colab/ebss_select.py",
    "colab/gguf_stitch.py",
    "colab/evopress_search.py",
    "research/external/PolyStrata/tools/poly_kld.py",
  ];
  for (const rel of textFiles) {
    const src = path.join(ROOT, rel);
    if (!existsSync(src)) throw new Error(`Missing required file: ${src}`);
    const data = readFileSync(src).toString("utf8").replace(/\r\n/g, "\n");
    writeFileSync(path.join(stage, path.basename(src)), data, "utf8");
  }

  const kldPath = path.join(ROOT, "bench/kld_corpus.txt");
  if (!existsSync(kldPath) || sha256(kldPath) !== KLD_CORPUS_SHA) {
    throw new Error(`Pinned KLD corpus missing or SHA mismatch at ${kldPath}`);
  }
  copyFileSync(kldPath, path.join(stage, "kld_corpus.txt"));
  copyFileSync(path.join(ROOT, "research/obliterated_dp_quant_plan.json"), path.join(stage, "obliterated_dp_quant_plan.json"));

  // Bundle pre-built pinned calibration + fitness corpus (built off-GPU so the GPU never streams HF datasets)
  for (const name of ["corpus.txt", "fitness.txt"]) {
    const p = path.join(calibDir, name);
    if (existsSync(p) && statSync(p).size > 0) {
      const data = readFileSync(p).toString("utf8").replace(/\r\n/g, "\n");
      writeFileSync(path.join(stage, name), data, "utf8");
    }
  }

  // Export PolyStrata engine/ at polyRev (latest 11b3f23) with LF line endings
  const tarOut = path.join(stage, "poly_engine.tar.gz");
  const ar = spawnSync(
    "git",
    ["-C", POLY, "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "-o", tarOut, polyRev, "engine"],
    { encoding: "utf8" },
  );
  if (ar.status !== 0) {
    throw new Error(`git archive PolyStrata@${polyRev} failed: ${ar.stderr}`);
  }

  writeFileSync(path.join(stage, "run.sh"), buildRunSh(), "utf8");
  const entries = readdirSync(stage).map((f) => statSync(path.join(stage, f)).size);
  return { fileCount: entries.length, totalBytes: entries.reduce((a, b) => a + b, 0) };
}

function activeColabJobCount(): number {
  const r = spawnSync("compute", ["ps"], { encoding: "utf8", shell: process.platform === "win32" });
  if (r.status !== 0) return 0;
  return (r.stdout || "")
    .split(/\r?\n/)
    .filter((ln) => /\bon\s+colab:/i.test(ln)).length;
}

const info = stageBundle();
log(`staged ${info.fileCount} files (${(info.totalBytes / 1e6).toFixed(2)} MB, PolyStrata@${polyRev}, need=${need}) in ${stage}`);

if (stageOnly) {
  process.exit(0);
}

mkdirSync(outDir, { recursive: true });
let child: ReturnType<typeof spawn> | null = null;
for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"] as const) {
  process.on(sig, () => {
    log(`${sig}: stopping`);
    child?.kill();
    process.exit(130);
  });
}

for (let a = 1; a <= maxAttempts; a++) {
  const activeColab = activeColabJobCount();
  if (activeColab > maxColabBeforeAsk) {
    if (a === 1 || a % 15 === 0) {
      log(`attempt ${a}: ${activeColab} Colab pool jobs active (> ${maxColabBeforeAsk}; letting exams finish); rechecking in ${retryMs / 1000}s`);
    }
    await Bun.sleep(retryMs);
    continue;
  }

  const attemptLog = path.join(outDir, `attempt-${a}.log`);
  const fd = openSync(attemptLog, "a");
  log(`attempt ${a}: requesting one ${need} session (--no-paid, ${activeColab} Colab jobs active)`);
  child = spawn("compute", ["run", "--need", need, "--no-paid", "--cwd", stage, "--out", "out/**", "--", "bash", "run.sh"], {
    cwd: stage,
    stdio: ["ignore", fd, fd],
    shell: process.platform === "win32",
  });
  const rc: number = await new Promise((resolve) => child!.on("exit", (c) => resolve(c ?? 1)));
  child = null;
  if (rc === 69) {
    rmSync(attemptLog, { force: true });
    if (a % 15 === 1) log(`attempt ${a}: no ${need} card free (69); asking every ${retryMs / 1000}s`);
    await Bun.sleep(retryMs);
    continue;
  }
  const out = path.join(stage, "out");
  if (existsSync(out)) cpSync(out, outDir, { recursive: true });
  log(`attempt ${a}: exit ${rc}; results in ${outDir} (${existsSync(out) ? readdirSync(out).join(", ") : "none"}), log ${attemptLog}`);
  process.exit(rc);
}

log(`no ${need} card in ${maxAttempts} attempts`);
process.exit(69);
