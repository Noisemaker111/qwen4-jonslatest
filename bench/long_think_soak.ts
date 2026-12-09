// Long thinking in many chats at once on the RTX 3070, latest as served: does the engine exit, spill or slow down?
//
//   compute run --need rtx3070 -- bun bench/long_think_soak.ts --tag <t> [--chats 4] [--bench aime26]
//       [--ids aime26-29,aime26-18,aime26-28,aime26-15 (each thought ~29.5K tokens in latest-b47f66c)]
//       [--minutes 45] [--port 8096] [--exe <strata-poly.exe>]
//
// Starts PolyStrata's server from latest's own config file (tools/qwen4-gateway/<checkpoint config>), as the gateway
// does, with two changes: a scratch copy of the expert profile (the engine writes it back on exit) and its own log;
// env = the checkpoint's + STRATA_VRAM_TRACE=1. Then bench/frontier_eval.py runs the --ids problems, <chats> at once, at
// full length (xhigh, 262,144 tokens of room), while tools/pc_bounds.py --json is sampled every 15 s.
// Ends at the first of: every answer back (result "clean"), a PC bound broken (result "bound": 80 C, free RAM, true
// WDDM spill; everything is stopped at once), the server or engine gone (result "exit": its code and the log tail),
// --minutes (result "time"). Writes bench/logs/long_think_soak/<tag>/{summary.json,bounds.jsonl,engine.log,evals/}.
// The gateway parks for the lease and reloads its model by itself when the lease ends.
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { appendFileSync, copyFileSync, existsSync, mkdirSync, openSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const arg = (n: string, d: string) => { const i = process.argv.indexOf(`--${n}`); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const tag = arg("tag", ""), chats = arg("chats", "4"), bench = arg("bench", "aime26");
const ids = arg("ids", "aime26-29,aime26-18,aime26-28,aime26-15");
const minutes = Number(arg("minutes", "45")), port = arg("port", "8096");
if (!tag) { console.error("long_think_soak: --tag <name> is required"); process.exit(2); }
const OUT = join(ROOT, "bench", "logs", "long_think_soak", tag);
mkdirSync(join(OUT, "evals"), { recursive: true });
const t0 = performance.now();
const at = () => `${((performance.now() - t0) / 60000).toFixed(1)} min`;
const say = (m: string) => console.log(`[long_think_soak ${at()}] ${m}`);

// latest's checkpoint, its server config and env, as tools/qwen4-gateway/gateway.py starts them
const cps = JSON.parse(readFileSync(join(ROOT, "tools/qwen4-gateway/checkpoints.json"), "utf-8")).checkpoints;
const cp = cps.find((c: any) => c.latest);
const cfg = JSON.parse(readFileSync(join(ROOT, cp.config), "utf-8"));
const args: string[] = [...cfg.args];
const ep = args.indexOf("--expert-profile");
if (ep >= 0) { const scratch = join(OUT, "run.eprof"); copyFileSync(args[ep + 1], scratch); args[ep + 1] = scratch; }
const engineLog = join(OUT, "engine.log");
const runCfg = { ...cfg, args, log: engineLog, warm_start: false, ...(arg("exe", "") ? { exe: resolve(arg("exe", "")) } : {}) };
const cfgPath = join(OUT, "serve_config.json");
writeFileSync(cfgPath, JSON.stringify(runCfg, null, 1));
const env: Record<string, string> = { ...process.env as Record<string, string>, ...cp.env, STRATA_VRAM_TRACE: "1" };
env.PATH = join(ROOT, "tools/polystrata-v0.2.20-poly.10/deps/nvidia/cu13/bin/x86_64") + ";" + (env.PATH ?? "");
env.PYTHONPATH = [join(ROOT, "research/external/PolyStrata/terminal"), join(ROOT, "tools/venv/Lib/site-packages"), env.PYTHONPATH ?? ""].filter(Boolean).join(";");
say(`latest ${cp.id} engine ${cp.engine_commit}, ${chats} chats at once of ${ids}, env ${JSON.stringify(cp.env)}`);

const summary: Record<string, any> = { tag, checkpoint: cp.id, engine_commit: cp.engine_commit, chats, ids, bench, args: runCfg.args };
let result = "", detail = "";
const kids: ChildProcess[] = [];
const stopAll = () => { for (const k of kids) if (k.exitCode === null) { try { spawnSync("taskkill", ["/PID", String(k.pid), "/T", "/F"]); } catch {} } };
function finish(r: string, d: string): never {
  result ||= r; detail ||= d;
  stopAll();
  const log = existsSync(engineLog) ? readFileSync(engineLog, "utf-8") : "";
  const lines = log.split("\n");
  const rows = readdirSync(join(OUT, "evals")).filter((f) => f.endsWith(".jsonl"))
    .flatMap((f) => readFileSync(join(OUT, "evals", f), "utf-8").split("\n").filter(Boolean).map((l) => JSON.parse(l)));
  Object.assign(summary, {
    result, detail, minutes: +((performance.now() - t0) / 60000).toFixed(1),
    answers: rows.map((r: any) => ({ id: r.id, ok: r.correct ?? r.ok, error: r.error ?? null, tokens: r.completion_tokens ?? r.tokens ?? null,
      reasoning_tokens: r.reasoning_tokens ?? null, finish: r.finish_reason ?? r.finish ?? null, tok_s: r.tok_s ?? null })),
    guard_lines: lines.filter((l) => l.includes("VRAM pressure guard")).length,
    basinkv_lines: lines.filter((l) => /BasinKV/.test(l) && /(out of memory|batch slot|growth)/.test(l)).slice(-20),
    errors: lines.filter((l) => /(ERR |error|out of memory|exited|Segmentation|terminate)/i.test(l)).slice(-20),
    serve_lines: lines.filter((l) => l.startsWith("strata serve: prompt")).slice(-20),
    engine_log_tail: lines.slice(-40),
  });
  writeFileSync(join(OUT, "summary.json"), JSON.stringify(summary, null, 1));
  say(`RESULT ${result}: ${detail} (summary ${join(OUT, "summary.json")})`);
  process.exit(result === "clean" || result === "time" ? 0 : 1);
}

const srvLog = join(OUT, "server.log");
const srv = spawn("python", [join(ROOT, "research/external/PolyStrata/terminal/serve/server.py"), "--engine", "strata", "--config", cfgPath,
  "--port", port, "--offline", "--no-api-key"], { cwd: ROOT, env, stdio: ["ignore", openSync(srvLog, "a"), openSync(srvLog, "a")], windowsHide: true });
kids.push(srv);   // to a file, not a pipe: the health wait below blocks this loop and a full pipe would stall the server
srv.on("exit", (code) => finish("exit", `server exited with code ${code} (${srvLog})`));
const health = spawnSync("watch-run", ["wait", "--http", `http://127.0.0.1:${port}/health`, "--pid", String(srv.pid), "--stall", "0"], { encoding: "utf-8" });
if (health.status !== 0) finish("exit", `server never became healthy: ${(health.stdout + health.stderr).slice(-400)}`);
say(`server healthy on :${port}`);

const ev = spawn(join(ROOT, "tools/venv/Scripts/python.exe"), [join(ROOT, "bench/frontier_eval.py"),   // the venv has pyarrow
   bench, "--url", `http://127.0.0.1:${port}`, "--model", cfg.model_name ?? "qwen4-jonslatest",
  "--parallel", chats, "--ids", ids, "--out", join(OUT, "evals"), "--data", join(ROOT, "bench/logs/long_think_soak/data"), "--tag", `soak-${tag}`], { cwd: ROOT, env, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
kids.push(ev);
for (const s of [ev.stdout!, ev.stderr!]) s.on("data", (b) => { appendFileSync(join(OUT, "eval.log"), b); process.stdout.write(b); });
ev.on("exit", (code) => finish(code === 0 ? "clean" : "exit", `frontier_eval exited with code ${code}`));

// PC bounds, sampled while the chats think; any violation stops everything and is the result
const bounds = setInterval(() => {
  const r = spawnSync("python", ["tools/pc_bounds.py", "--json"], { cwd: ROOT, encoding: "utf-8" });
  let j: any = null;
  try { j = JSON.parse(r.stdout); } catch { return; }
  const row = { min: +((performance.now() - t0) / 60000).toFixed(2), ok: j.ok, violations: j.violations, temp_c: j.gpu?.temp_c,
    vram_used_mib: j.gpu?.vram_used_mib, engine_dedicated_mib: j.wddm?.engine_dedicated_mib, engine_pinned_mib: j.wddm?.engine_pinned_mib,
    spill_mib: j.wddm?.spill_mib, free_ram_gib: j.ram_free_gib ?? j.free_ram_gib };
  appendFileSync(join(OUT, "bounds.jsonl"), JSON.stringify(row) + "\n");
  if (!j.ok) { clearInterval(bounds); finish("bound", `PC bound broken at ${row.min} min: ${JSON.stringify(j.violations)}`); }
}, 15000);
setTimeout(() => finish("time", `${minutes} min passed with the chats still going`), minutes * 60000);
