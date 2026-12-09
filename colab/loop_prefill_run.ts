// Run the Looped-Qwen4 prefill-only (E7) verdict suite on the compute pool (Colab L4, zero GCP spend).
// Retries on Colab capacity refusal (wait 3 min, matching colab/frontier_eval_run.ts) until a warm L4 slot frees up.
// Copies returned artifacts into bench/logs/loop_verdict/.
import { spawnSync, spawn } from "node:child_process";
import { cpSync, createWriteStream, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
const args = process.argv.slice(2);
const opt = (f: string, d: string) => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : d; };
const need = opt("--need", "gpu:20g");
const maxAttempts = Number(opt("--max-attempts", "160"));
const waitMs = Number(opt("--wait-s", "45")) * 1000;
const stage = path.join(process.env.USERPROFILE ?? process.env.HOME ?? ".", ".cache/qwen4-loop-verdict-stage");
const outDir = path.join(ROOT, "bench/logs/loop_verdict");
mkdirSync(outDir, { recursive: true });

const t0 = Date.now();
const log = (m: string) => console.log(`[${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })} +${((Date.now() - t0) / 60000).toFixed(1)}m] loop-verdict: ${m}`);

const py = spawnSync(path.join(ROOT, "tools/venv/Scripts/python.exe"), ["colab/loop_prefill_prep.py", "--stage", stage], { cwd: ROOT, encoding: "utf8" });
if (py.status !== 0) {
  console.error(py.stdout, py.stderr);
  process.exit(py.status ?? 1);
}
log(py.stdout.trim().split("\n")[0] ?? "staged");

function attempt(n: number): Promise<{ code: number; degraded: boolean; logFile: string }> {
  const logFile = path.join(outDir, `attempt-${String(n).padStart(2, "0")}.log`);
  const ws = createWriteStream(logFile);
  return new Promise((resolve) => {
    const child = spawn("compute", ["run", "--need", need, "--no-paid", "--cwd", stage, "--out", "out/**", "--", "bash", "run.sh"],
      { cwd: stage, shell: true });
    let degraded = false;
    let buf = "";
    const show = /compute:|FATAL|Traceback|built strata-poly|Applied reads_by_layer|dumped |=== STAGE|\[diag |\[repro |\[32x512 |\[16K |\[daily8 |ALL STAGES COMPLETE/;
    const onData = (c: Buffer) => {
      ws.write(c);
      const s = c.toString();
      if (s.includes("compute: degraded:")) degraded = true;
      buf += s;
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const l of lines) if (show.test(l)) console.log(`  ${l.slice(0, 260)}`);
    };
    child.stdout.on("data", onData);
    child.stderr.on("data", onData);
    child.on("close", (code) => { ws.end(); resolve({ code: code ?? 1, degraded, logFile }); });
  });
}

for (let n = 1; n <= maxAttempts; n++) {
  log(`attempt ${n}/${maxAttempts} on ${need} (--no-paid)`);
  const r = await attempt(n);
  if (r.code === 0) {
    const stageOut = path.join(stage, "out");
    if (existsSync(stageOut)) cpSync(stageOut, path.join(outDir, "vm_out"), { recursive: true });
    log(`DONE exit 0 -> ${path.join(outDir, "vm_out")}`);
    process.exit(0);
  }
  if (r.code === 69 || r.degraded) {
    log(`no Colab capacity (exit ${r.code}); waiting ${waitMs / 1000}s before retry...`);
    await Bun.sleep(waitMs);
    continue;
  }
  const tail = readFileSync(r.logFile, "utf8").split("\n").slice(-30).join("\n");
  log(`FAILED exit ${r.code} (see ${r.logFile}):\n${tail}`);
  process.exit(r.code);
}
log(`gave up after ${maxAttempts} attempts`);
process.exit(1);
