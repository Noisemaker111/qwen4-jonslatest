// Runs one build's frontier exams on the compute pool to the end: stage, run, pull the streamed answers back, resume.
//
//   bun colab/frontier_eval_run.ts <fast|smart|q8> [--run NAME] [--commit SHA (PolyStrata; latest's engine unless --candidate)] [--shard i/n] [--need gpu:20g] [--env K=V]... [--max-attempts 200]
//       [--detach --log FILE]   (hours-long runs: returns at once, the runner writes FILE)
//       [--launch FILE|latest]  (default colab/frontier_eval_launch.json: the exam's frozen 34a6698 launch)
//       [--fallback-need N]     (asked at once when --need is refused)
//       [--redo-errors]         (rerun only the items whose last row is a server error; done by itself once after exit 0)
//
// --shard i/n runs every n-th item from i on its own card (start one runner per shard: as many cards as the pool gives);
// its answers land in <run>/shards/i-of-n/ and are merged into <run>/ when the shard ends.
// Each attempt: `python colab/frontier_eval_prep.py` (stages the answers already in bench/logs/frontier_eval/<run>/ as
// prior_*.jsonl), `compute run --need <need> --no-paid` (logged to <run>/jobs/attempt-N.log), then
// `frontier_eval.py recover` of that log into <run>/. Exit 0 ends it. Exit 69 (Colab has no capacity) waits and asks
// again: nothing else announces capacity, so this is the one timed wait, 4 min (inside Colab's own 503 rhythm).
// Any other exit (VM lost, job failed) reruns at once if it brought back new answers, and stops after 3 failed
// attempts in a row that brought back none, printing the log to read.
import { spawnSync, spawn } from "node:child_process";
import { mkdirSync, existsSync, readdirSync, readFileSync, rmSync, createWriteStream, openSync } from "node:fs";
import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
let args = process.argv.slice(2);
// --detach --log FILE: start this same command as its own process writing to FILE and return at once. A shard runs
// for hours; the agent's shell tool stops a background command after 2 h (it killed the 2026-12-09 smoke runner), and
// a detached runner still lives inside the session's job (it ends with the session, never outlives it).
if (args.includes("--detach")) {
  const li = args.indexOf("--log");
  if (li < 0) { console.error("--detach needs --log FILE"); process.exit(2); }
  const logFile = path.resolve(args[li + 1]);
  const rest = args.filter((a, i) => a !== "--detach" && i !== li && i !== li + 1);
  mkdirSync(path.dirname(logFile), { recursive: true });
  const fd = openSync(logFile, "a");
  const child = spawn(process.execPath, [import.meta.path, ...rest], { cwd: ROOT, detached: true, stdio: ["ignore", fd, fd], windowsHide: true });
  child.unref();
  console.log(`detached pid ${child.pid}: ${rest.join(" ")} -> ${logFile}`);
  process.exit(0);
}
const build = args[0];
if (!["fast", "smart", "q8"].includes(build)) {
  console.error("usage: bun colab/frontier_eval_run.ts <fast|smart|q8> [--run NAME] [--commit SHA] [--need gpu:l4] [--env K=V]... [--max-attempts N]");
  process.exit(2);
}
const opt = (f: string, d: string) => { const i = args.indexOf(f); return i > 0 ? args[i + 1] : d; };
const envs: string[] = args.flatMap((a, i) => (a === "--env" ? [args[i + 1]] : []));
const commit = spawnSync("git", ["-C", path.join(ROOT, "research/external/PolyStrata"), "rev-parse", "--short", opt("--commit", "34a6698")], { encoding: "utf8" }).stdout.trim();
const run = opt("--run", `${build}-${commit}`);
const need = opt("--need", "gpu:20g");   // any card with 20 GB+ (L4 > A100 > H100 > G4): quality does not depend on it
// --fallback-need N: when --need is refused (69), ask N at once before waiting (the pool keeps the cheapest card that says
// yes, so `--need vram=40 --fallback-need gpu:20g` takes an L4 only when no big card is on offer)
const fallbackNeed = opt("--fallback-need", "");
let curNeed = need;
const shard = opt("--shard", "");
// --launch FILE pins the engine's args/env for the whole exam (default: colab/frontier_eval_launch.json, frozen 2026-12-09 on
// 34a6698 when latest began moving hourly); --launch latest stages latest's live launch instead
const launchOpt = opt("--launch", "colab/frontier_eval_launch.json");
const launch = launchOpt === "latest" ? "" : launchOpt;
if (shard && !/^\d+\/\d+$/.test(shard)) { console.error(`--shard ${shard}: expected i/n`); process.exit(2); }
const maxAttempts = Number(opt("--max-attempts", "200"));
const runDir = path.join(ROOT, "bench/logs/frontier_eval", run);
const tag = shard ? shard.replace("/", "-of-") : "";
const outDir = shard ? path.join(runDir, "shards", tag) : runDir;
const jobsDir = path.join(outDir, "jobs");
const stage = path.join(process.env.USERPROFILE ?? process.env.HOME ?? ".", ".cache/qwen4-frontier-stage", shard ? `${run}-${tag}` : run);
mkdirSync(jobsDir, { recursive: true });

const t0 = Date.now();
const log = (m: string) => console.log(`[${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })} +${((Date.now() - t0) / 60000).toFixed(1)}m] ${run}${shard ? ` ${shard}` : ""}: ${m}`);
const rows = () => existsSync(outDir) ? readdirSync(outDir).filter((f) => f.endsWith(".jsonl"))
  .reduce((n, f) => n + readFileSync(path.join(outDir, f), "utf8").split("\n").filter(Boolean).length, 0) : 0;
const py = (a: string[]) => {
  const r = spawnSync("python", a, { cwd: ROOT, encoding: "utf8" });
  if (r.status !== 0) throw new Error(`python ${a.join(" ")} failed (${r.status}):\n${r.stdout}${r.stderr}`);
  return r.stdout;
};

function attempt(n: number): Promise<number> {
  const prior = path.relative(path.join(ROOT, "bench/logs/frontier_eval"), outDir).replaceAll("\\", "/");
  // the redo pass adds --redo-errors to the run's own EVAL_EXTRA (e.g. a --temperature arm keeps its settings)
  const own = envs.find((e) => e.startsWith("EVAL_EXTRA="));
  const jobEnv = [...envs.filter((e) => e !== own), ...(shard ? [`SHARD=${shard}`] : []),
    ...(own || redo ? [`EVAL_EXTRA=${[own?.slice("EVAL_EXTRA=".length), redo ? "--redo-errors" : ""].filter(Boolean).join(" ")}`] : [])];
  py(["colab/frontier_eval_prep.py", build, "--run", prior, "--stage", stage, "--commit", commit, ...(args.includes("--candidate") ? ["--candidate"] : []),
    ...(launch ? ["--launch", launch] : []),
    ...jobEnv.flatMap((e) => ["--env", e])]);
  const file = path.join(jobsDir, `attempt-${String(n).padStart(3, "0")}.log`);
  const out = createWriteStream(file);
  return new Promise((resolve) => {
    const child = spawn("compute", ["run", "--need", curNeed, "--no-paid", "--cwd", stage, "--out", "out/**", "--", "bash", "run.sh"],
      { cwd: stage, shell: true });
    // pass placement, stage and per-answer lines through; the full stream (answers included) stays in the attempt log
    const show = /compute:|FATAL|Traceback|built for|yardstick shard|server healthy|\] (gpqa|aime2[56]|lcb)-|"bench"|FAIL-FAST/;
    let buf = "";
    const onData = (c: Buffer) => {
      out.write(c);
      buf += c.toString();
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const l of lines) if (!l.includes("@@REC ") && show.test(l)) console.log(`  ${l.slice(0, 260)}`);
    };
    child.stdout.on("data", onData);
    child.stderr.on("data", onData);
    child.on("close", (code) => { out.end(); resolve(code ?? 1); });
  });
}

// merge this shard into <run>/ under a lock (other shards may end at the same moment)
function mergeShard() {
  const lock = path.join(runDir, ".merge.lock");
  for (;;) { try { mkdirSync(lock); break; } catch { Bun.sleepSync(500); } }
  try {
    const files = readdirSync(outDir).filter((f) => f.endsWith(".jsonl")).map((f) => path.join(outDir, f));
    if (files.length) log(py(["bench/frontier_eval.py", "recover", ...files, "--out", runDir]).trim().replaceAll("\n", "; "));
  } finally { rmSync(lock, { recursive: true }); }
}

let fails = 0;
let redo = args.includes("--redo-errors");   // also usable alone: rerun a finished run's server errors
const serverErrors = () => {
  const out = py(["bench/frontier_eval.py", "report", outDir]);
  return out.split("\n").filter(Boolean).reduce((n, l) => n + (JSON.parse(l).server_errors ?? 0), 0);
};
// a relaunched runner continues the numbering: an earlier attempt's log holds answers and must never be overwritten
const firstAttempt = 1 + Math.max(0, ...readdirSync(jobsDir).map((f) => Number(/^attempt-(\d+)\.log$/.exec(f)?.[1] ?? 0)));
for (let n = firstAttempt; n < firstAttempt + maxAttempts; n++) {
  const before = rows();
  log(`attempt ${n} on ${curNeed} (${before} answers so far)`);
  const code = await attempt(n);
  const file = path.join(jobsDir, `attempt-${String(n).padStart(3, "0")}.log`);
  py(["bench/frontier_eval.py", "recover", file, "--out", outDir]);
  const got = rows() - before;
  if (code === 0 && !redo && serverErrors() > 0) {
    // a server error is a finding, never a wrong answer: rerun exactly those items once (frontier_eval --redo-errors)
    redo = true;
    log(`exit 0 with ${serverErrors()} server errors; rerunning those items once`);
    continue;
  }
  if (code === 0) {
    log(`done: exit 0, ${rows()} answers, ${serverErrors()} server errors left`);
    console.log(py(["bench/frontier_eval.py", "report", outDir]));
    if (shard) mergeShard();
    process.exit(0);
  }
  if (code === 69 && fallbackNeed && curNeed === need) { log(`no ${need} (exit 69); asking ${fallbackNeed} now`); curNeed = fallbackNeed; continue; }
  if (code === 69) { curNeed = need; log("no capacity (exit 69); asking again in 4 min"); await Bun.sleep(240_000); continue; }
  curNeed = need;
  fails = got > 0 ? 0 : fails + 1;
  log(`attempt ${n} exit ${code}, ${got} new answers; ${fails ? `failure ${fails}/3 without progress, see ${file}` : "resuming"}`);
  if (fails >= 3) process.exit(code);
}
log(`gave up after ${maxAttempts} attempts`);
process.exit(1);
