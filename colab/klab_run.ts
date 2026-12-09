// Int8 kernel lab on the first cloud GPU that frees up: stage PolyStrata trees, run colab/job_poly_branch_check.sh
// PHASE=klab through the compute pool (Colab units only), retry while no card is free, bring the results home.
//
//   bun colab/klab_run.ts --run NAME --tree occ=feat/i8m-occupancy [--tree ...] [--base 4e14403]
//       [--arm "name|tree|K=V"]... [--ncu] [--need gpu:20g] [--max-attempts 300] [--detach --log FILE]
//
// Each tree is `git diff --binary <base> <rev> -- engine` in research/external/PolyStrata (base: `git archive`), so a
// tree is any branch or commit. --arm adds a tree run with an environment switch (KLAB_ENV_ARMS). --ncu adds Nsight
// Compute's full set for every int8 product kernel (logs/ncu_<arm>.ncu-rep + .txt). The small launch inputs
// (latest_launch.json, eprof, prompts) come from --inputs (default bench/logs/trackk/stage, colab/poly_branch_check_prep.py's
// output). Results: bench/logs/klab/<run>/ (kbench.txt = per-product ms and hashes; equal hash = same bits as base).
// Exit 69 from compute (no card free) waits 4 min and asks again: nothing announces capacity, and Colab frees sessions
// in bursts when other jobs end. --detach: the agent's shell tool stops a background command at 2 h; the detached
// runner lives on inside the session's job (it ends with the session).
import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, cpSync, existsSync, mkdirSync, openSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
const POLY = path.join(ROOT, "research/external/PolyStrata");
let args = process.argv.slice(2);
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
const opt = (f: string, d: string) => { const i = args.indexOf(f); return i >= 0 && args[i + 1] ? args[i + 1] : d; };
const many = (f: string) => args.flatMap((a, i) => (a === f ? [args[i + 1]] : []));
const run = opt("--run", "");
const trees = many("--tree").map((t) => t.split("=", 2) as [string, string]);
if (!run || !trees.length || trees.some(([n, r]) => !n || !r || n === "base")) {
  console.error("usage: bun colab/klab_run.ts --run NAME --tree name=rev [--tree ...] [--base REV] [--arm 'n|tree|K=V'] [--ncu] [--detach --log FILE]");
  process.exit(2);
}
const base = opt("--base", "4e14403");
const need = opt("--need", "gpu:20g");   // L4 > A100 > H100 > G4; the L4 (sm_89) is nearest the 3070's sm_86
const maxAttempts = Number(opt("--max-attempts", "300"));
const inputs = path.resolve(ROOT, opt("--inputs", "bench/logs/trackk/stage"));
const outDir = path.join(ROOT, "bench/logs/klab", run);
const stage = path.join(process.env.USERPROFILE ?? process.env.HOME ?? ".", ".cache/qwen4-klab", run);
const src = path.join(stage + "-src");
const t0 = Date.now();
const log = (m: string) => console.log(`[${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })} +${((Date.now() - t0) / 60000).toFixed(1)}m] klab ${run}: ${m}`);
const git = (a: string[]) => {
  const r = spawnSync("git", ["-C", POLY, "-c", "core.autocrlf=false", ...a], { maxBuffer: 1 << 30 });
  if (r.status !== 0) { log(`git ${a.join(" ")} failed: ${r.stderr}`); process.exit(1); }
  return r.stdout as Buffer;
};
const short = (rev: string) => git(["rev-parse", "--short", rev]).toString().trim();

// --- stage: base archive, one diff a tree, the small inputs; then compute_stage.py's run.sh around the job
rmSync(src, { recursive: true, force: true });
mkdirSync(path.join(src, "d/diffs"), { recursive: true });
const tgz = spawnSync("bash", ["-c", `git -C '${POLY}' -c core.autocrlf=false archive ${base} engine | gzip -6 > '${path.join(src, "base.tar.gz")}'`]);
if (tgz.status !== 0) { log(`archive failed: ${tgz.stderr}`); process.exit(1); }
const lines = [`base ${short(base)}`];
for (const [n, rev] of trees) {
  writeFileSync(path.join(src, "d/diffs", `${n}.diff`), git(["diff", "--binary", base, rev, "--", "engine"]));
  lines.push(`${n} ${short(rev)}`);
}
writeFileSync(path.join(src, "d/diffs/trees.txt"), lines.join("\n") + "\n");
if (spawnSync("tar", ["-cf", "../diffs.tar", "diffs"], { cwd: path.join(src, "d") }).status !== 0) { log("tar failed"); process.exit(1); }
rmSync(path.join(src, "d"), { recursive: true, force: true });
for (const f of ["latest_launch.json", "obl-iq4.eprof", "prompt_short.txt", "prompt_long.txt", "prompt_check_batch.txt", "prompts_3chat.txt"]) {
  if (!existsSync(path.join(inputs, f))) { log(`missing input ${path.join(inputs, f)} (run colab/poly_branch_check_prep.py)`); process.exit(1); }
  copyFileSync(path.join(inputs, f), path.join(src, f));
}
const env = ["PHASE=klab", ...(args.includes("--ncu") ? ["NCU=1"] : [])];
const arms = many("--arm");
if (arms.length) env.push(`KLAB_ENV_ARMS=${arms.join(",")}`);
rmSync(stage, { recursive: true, force: true });
const st = spawnSync("python", ["colab/compute_stage.py", stage, "colab/job_poly_branch_check.sh", src, "colab/i8m_bench_inputs.py",
  "tools/latest_engine.py", "colab/poly_branch_check.py", ...env.map((e) => `--env=${e}`)], { cwd: ROOT, encoding: "utf8" });
if (st.status !== 0) { log(`compute_stage failed: ${st.stderr}`); process.exit(1); }
log(`staged ${lines.join(", ")} (${env.join(" ")}) in ${stage}`);

// --- run until a card takes it
mkdirSync(outDir, { recursive: true });
let child: ReturnType<typeof spawn> | null = null;
for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"] as const) process.on(sig, () => { log(`${sig}: stopping`); child?.kill(); process.exit(130); });
for (let a = 1; a <= maxAttempts; a++) {
  const attemptLog = path.join(outDir, `attempt-${a}.log`);
  const fd = openSync(attemptLog, "a");
  child = spawn("compute", ["run", "--need", need, "--no-paid", "--cwd", stage, "--out", "out/**", "--", "bash", "run.sh"],
    { cwd: stage, stdio: ["ignore", fd, fd], shell: process.platform === "win32" });
  const rc: number = await new Promise((r) => child!.on("exit", (c) => r(c ?? 1)));
  child = null;
  if (rc === 69) {
    rmSync(attemptLog, { force: true });   // a refusal says nothing new; keep the runner's own line
    if (a % 15 === 1) log(`attempt ${a}: no ${need} card free (69); asking every 4 min`);
    await Bun.sleep(240_000);
    continue;
  }
  const out = path.join(stage, "out");
  if (existsSync(out)) cpSync(out, outDir, { recursive: true });
  log(`attempt ${a}: exit ${rc}; results in ${outDir} (${existsSync(out) ? readdirSync(out).join(", ") : "none"}), log ${attemptLog}`);
  process.exit(rc);
}
log(`no card in ${maxAttempts} attempts`);
process.exit(69);
